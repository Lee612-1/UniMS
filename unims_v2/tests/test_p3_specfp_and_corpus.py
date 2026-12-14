"""CPU checks for isolated FP supervision, paired synthetic training, and corpus audits."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from dataclasses import asdict

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from unims_v2.chem import canonical_smiles, exact_mol_weight, inchikey14, mol_formula
from unims_v2.constants import CE_UNK_ID, N_ELEMENTS, PROTON_MASS, SODIUM_ION_MASS
from unims_v2.models.spec_encoder import ExactMassPeakTransformer
from unims_v2.models.unims import UniMS2, UniMS2Config, load_unims2_checkpoint
from unims_v2.scripts import build_mass_matched_corpus as corpus
from unims_v2.scripts import train_spec_fp_lora as train
from unims_v2.spectra import PEAK_FEAT_DIM, SUBFORMULA_FEAT_DIM


def _model(deep=False, separate=False, layers=3, lora=True):
    return UniMS2(UniMS2Config(
        dim=32, spec_dim=24, spec_heads=4, spec_layers=layers, trunk_layers=1, trunk_heads=4,
        frag_dim=32, frag_heads=4, frag_layers=1, retrieval_proj_dim=16, use_mdlm_head=False,
        use_subform=True, use_spec_fp_lora=lora, spec_fp_lora_rank=4, spec_fp_lora_alpha=7.,
        use_deep_fp_sup=deep, separate_fp_bridge=separate, dropout=0.,
    ))


def _inputs():
    return dict(
        peak_feats=torch.randn(2, 5, PEAK_FEAT_DIM), peak_mz=torch.rand(2, 5) * 200,
        peak_mask=torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool),
        adduct_id=torch.tensor([0, 1]), inst_id=torch.tensor([0, 1]), ce_bin=torch.tensor([7, CE_UNK_ID]),
        formula_vec=torch.ones(2, N_ELEMENTS), has_formula=torch.tensor([True, False]),
        subform_feats=torch.randn(2, 5, SUBFORMULA_FEAT_DIM),
    )


def _checkpoint(model):
    return {"cfg": asdict(model.cfg), "model": model.state_dict()}


def _identical(left, right):
    assert left.keys() == right.keys()
    for k in left:
        assert torch.equal(left[k], right[k]), k


@torch.no_grad()
def test_deep_taps_masking_initial_parity_and_inactive_paths():
    with pytest.raises(ValueError, match="use_spec_fp_lora"):
        ExactMassPeakTransformer(use_deep_fp_sup=True)
    with pytest.raises(ValueError, match="two blocks"):
        _model(deep=True, layers=1)
    base = _model(layers=12).eval()
    for name, p in base.named_parameters():
        if "lora_b" in name:
            p.normal_(std=0.1)
    ck = _checkpoint(base)
    del ck["cfg"]["use_deep_fp_sup"], ck["cfg"]["separate_fp_bridge"]
    model = _model(True, True, layers=12).eval()
    train.load_spec_fp_weights(model, ck, strict_warm_start=True)
    enc = model.spec_encoder
    assert isinstance(enc, ExactMassPeakTransformer)
    assert enc.fp_tap_layers == (3, 7)
    assert all(torch.count_nonzero(p) == 0 for p in enc.deep_fp_skip.parameters())
    calls = []
    for mod in [enc.deep_fp_skip, *enc.aux_fp_heads]:
        mod.register_forward_hook(lambda m, x, y: calls.append(m))
    data = _inputs()
    _identical(base.encode_spectrum(**data), model.encode_spectrum(**data))
    assert not calls
    _identical(base.encode_spectrum(**data, for_fp=True), model.encode_spectrum(**data, for_fp=True))
    assert calls == [enc.deep_fp_skip]
    calls.clear()
    enc.deep_fp_skip.weight.normal_()
    enc.fp_bridge.fp_head.bias.add_(1)
    model.train()
    _identical(base.encode_spectrum(**data), model.encode_spectrum(**data))
    assert not calls
    taps = []
    for i in enc.fp_tap_layers:
        enc.blocks[i].register_forward_hook(lambda m, x, y: taps.append(y))
    out = model.encode_spectrum(**data, for_fp=True)
    assert calls == [enc.deep_fp_skip, *enc.aux_fp_heads]
    assert len(out["aux_fp_logits"]) == 2
    assert not torch.equal(out["fp_logits"], base.encode_spectrum(**data, for_fp=True)["fp_logits"])
    mask = data["peak_mask"].unsqueeze(-1)
    for head, h, logits in zip(enc.aux_fp_heads, taps, out["aux_fp_logits"]):
        assert torch.equal(logits, head((h * mask).sum(1) / mask.sum(1)))


def test_strict_warm_start():
    model = _model(True, True)
    ck = _checkpoint(_model(lora=False))
    train.load_spec_fp_weights(model, ck, strict_warm_start=True)
    for name in ("spec_encoder.blocks.0.qkv.lora_a", "spec_encoder.fp_head.weight",
                 "spec_encoder.to_out.weight", "spec_encoder.subform_dag_bias.mlp.0.bias"):
        ck = _checkpoint(_model())
        ck["model"][name] = ck["model"][name][:1]
        with pytest.raises(RuntimeError, match="checkpoint"):
            train.load_spec_fp_weights(model, ck, strict_warm_start=True)
    ck = _checkpoint(model)
    del ck["model"]["spec_encoder.aux_fp_heads.0.1.bias"]
    with pytest.raises(RuntimeError, match="checkpoint"):
        train.load_spec_fp_weights(model, ck, strict_warm_start=True)


def test_paired_and_aux_loss_math():
    model = _model(True).train()
    data = _inputs()
    y = torch.randint(0, 2, (1, 4096)).float().repeat(2, 1)
    out = model.encode_spectrum(**data, for_fp=True)
    def expected(z):
        p = z.sigmoid()
        tani = ((p*y).sum(-1) / (p+y-p*y).sum(-1)).mean()
        return 40*F.binary_cross_entropy_with_logits(z, y) + 4*(1-tani) + 2*(1-F.cosine_similarity(p, y).mean())

    p1, p2 = out["fp_logits"].sigmoid()
    aux = sum(map(expected, out["aux_fp_logits"]))
    cons = F.mse_loss(p1, p2)
    loss, stats = model(mode="fp_only", **data, fp_targets=y, num_pairs=1, consistency_weight=.5)
    assert stats["cons_loss"] == pytest.approx(cons.item())
    assert stats["aux_loss"] == pytest.approx(aux.item())
    torch.testing.assert_close(loss, expected(out["fp_logits"]) + .30*aux + .5*cons)


@pytest.fixture
def shards(tmp_path):
    paths = []
    for j, smiles in enumerate((["CCCO", "CCCCO", "CC", "CO"], ["OCCCC", "OCCC", "CC", "CCC"])):
        path = tmp_path / f"shard{j}.pt"
        ads = np.array([0, j, 0, 0], dtype=np.int16)
        prec = [exact_mol_weight(s) + (SODIUM_ION_MASS if a else PROTON_MASS) for s, a in zip(smiles, ads)]
        torch.save(dict(
            smiles=smiles, inchikey14=list(map(inchikey14, smiles)), formulas=list(map(mol_formula, smiles)),
            mol_idx=np.arange(4), adduct_id=ads, inst_id=np.zeros(4, dtype=np.int16),
            ce_bin=np.array([CE_UNK_ID if j else 7, 7, 7, 7], dtype=np.int16),
            precursor_mz=np.array(prec), peak_offsets=np.arange(0, 9, 2),
            peak_mzs=np.tile([15., 27.], 4), peak_ints=np.tile([.8, 1.], 4),
        ), path)
        paths.append(str(path))
    return paths


def test_cross_shard_pairs(shards):
    assert not hasattr(train.SynthFPBank(shards, set()), "mol_to_spec_idxs")
    bank = train.SynthFPBank(shards, set(), build_pairs=True)
    assert len(bank.mol_to_spec_idxs) == 2  # repeated identical CE/adduct/inst excluded
    sampler = train.PairedBatchSampler(bank, 4, .5, seed=1)
    for rows in sampler:
        assert len(set(rows)) == 4
        assert {frozenset(rows[:2]), frozenset(rows[2:])} == {frozenset((0, 5)), frozenset((1, 4))}
    mixed = train.PairedBatchSampler(bank, 4, .25, seed=1)
    assert mixed.num_pairs == 1 and len(next(iter(mixed))) == 4
    with pytest.raises(ValueError, match="distinct"):
        train.SynthFPBank(shards[:1], set(), build_pairs=True)


@pytest.mark.parametrize("deep,paired", [(True, True), (False, True), (True, False), (False, False)])
def test_cpu_training_and_ema_retrieval_invariance(tmp_path, shards, monkeypatch, capsys, deep, paired):
    torch.manual_seed(37)
    base = _model().eval()
    ckpt = tmp_path / "base.pt"
    torch.save(_checkpoint(base), ckpt)
    cache = tmp_path / "data_cache"
    cache.mkdir()
    (cache / "holdout_inchikey14.txt").write_text(inchikey14("c1ccccc1"))
    (cache / "val_panels.json").write_text(json.dumps({"val_debug_500": ["v"], "val_confirm_3k": ["v"]}))
    (tmp_path / "msgym").mkdir()
    (tmp_path / "msgym/MassSpecGym1.5.tsv").write_text(
        "identifier\tfold\tsmiles\tprecursor_mz\tmzs\tintensities\n"
        + "".join(f"{i}\ttrain\tCCO\t47.049\t15,27\t0.5,1\n" for i in range(4))
        + "v\tval\tc1ccccc1\t79.054\t25,49\t0.6,1\n")
    monkeypatch.setattr(train, "_init_dist", lambda: (0, 1, 0, torch.device("cpu")))
    flags = ["--use-deep-fp-sup"] if deep else []
    if paired:
        flags += ["--consistency-weight", "0.5"]
    if not (deep or paired):
        flags += ["--lora-rank", "4", "--lora-alpha", "7"]
    monkeypatch.setattr(sys, "argv", [
        "train", "--workspace", str(tmp_path), "--data-root", str(tmp_path), "--base-ckpt", str(ckpt),
        "--run-name", "cpu", "--batch-size", "4", "--workers", "0", "--bootstrapped-pt", *shards,
        "--total-steps", "2", "--eval-every-steps", "1", "--synth-batches-per-real", "1",
        *flags,
    ])
    steps = []
    original = torch.optim.AdamW.step
    def check_step(opt, *args, **kwargs):
        groups = opt.param_groups
        assert len(groups[0]["params"]) == 3*4*2 + 4
        assert len(groups[1]["params"]) == 12 + (8 if deep else 0)
        for g in groups:
            for p in g["params"]:
                assert p.grad is not None and torch.isfinite(p.grad).all()
        steps.append(1)
        return original(opt, *args, **kwargs)
    monkeypatch.setattr(torch.optim.AdamW, "step", check_step)
    train.main()
    log = capsys.readouterr().out
    assert len(steps) == 2
    assert ("aux_loss=" in log) == deep
    assert ("cons_loss=" in log) == paired
    trained, ck = load_unims2_checkpoint(tmp_path / "runs/cpu/latest_ema.pt", torch.device("cpu"))
    assert trained.cfg.spec_fp_lora_alpha == 7. and trained.cfg.spec_fp_lora_rank == 4
    assert hasattr(trained.spec_encoder, "deep_fp_skip") == deep
    assert hasattr(trained.spec_encoder, "fp_bridge") == (deep or paired)
    if deep:
        assert trained.spec_encoder.deep_fp_skip.weight.count_nonzero()
    if not (deep or paired):
        # Legacy training updates the shared FP head, leaving retrieval embeddings unchanged.
        assert not torch.equal(base.spec_encoder.fp_head.weight, trained.spec_encoder.fp_head.weight)
        data = _inputs()
        assert torch.equal(base.encode_spectrum(**data)["peak_emb"], trained.encode_spectrum(**data)["peak_emb"])
        return
    for name, before in base.state_dict().items():
        if ".lora_" not in name and "subform_dag_bias" not in name:
            assert torch.equal(before, ck["model"][name]), name
    data = _inputs()
    _identical(base.encode_spectrum(**data), trained.encode_spectrum(**data))
    assert not torch.equal(base.encode_spectrum(**data, for_fp=True)["fp_logits"],
                           trained.encode_spectrum(**data, for_fp=True)["fp_logits"])


def _args(tmp_path, count):
    return ["--input-tsv", str(tmp_path / "input.tsv"), "--out", str(tmp_path / "matched.tsv"),
            "--holdout-iks", str(tmp_path / "holdout_inchikey14.txt"), "--target-mols", str(count),
            "--workers", "2", "--chunk-size", "2"]


@pytest.mark.parametrize("plain", [False, True])
def test_mass_match_train_only_zero_leakage(tmp_path, plain):
    hold = "C"*8
    (tmp_path / "holdout_inchikey14.txt").write_text(inchikey14(hold) + "\n")
    ref = tmp_path / "msg.tsv"
    ref.write_text("fold\tprecursor_mz\nval\tnot-a-number\ntest\tbad\ntrain\t115\ntrain\t120\n"
                   "train\t155\ntrain\t965\ntrain\t99\ntrain\t1000\n")
    excluded = tmp_path / "excluded.tsv"
    excluded.write_text("smiles\tinchikey14\n" + "C"*11 + "\t" + inchikey14("CC") + "\n")
    shard = tmp_path / "other.pt"
    torch.save({"inchikey14": [inchikey14("C"*12)]}, shard)
    good = ["O" + "C"*7, "C"*9, "C"*13, "C"*69]
    source = [hold, "invalid!", "CC", "C"*70, "C"*11, "C"*12, good[0], good[0][::-1], *good[1:]]
    bogus = inchikey14("CO") + "-ABCDEFGHIJ-N"
    (tmp_path / "input.tsv").write_text("\n".join(source) if plain else
        "inchikey\tsmiles\texact_mass\n" + "".join(f"{bogus}\t{s}\t400\n" for s in source))
    corpus.main(_args(tmp_path, 4) + ["--massspecgym-tsv", str(ref), "--exclude-tsv", str(excluded),
                                      "--exclude-shards", str(shard)])
    out = tmp_path / "matched.tsv"
    with out.open() as f:
        rows = csv.DictReader(f, delimiter="\t")
        assert rows.fieldnames == ["smiles", "inchikey14", "formula", "exact_mass"]
        rows = list(rows)
    assert [r["smiles"] for r in rows] == list(map(canonical_smiles, good))
    assert {r["inchikey14"] for r in rows} == set(map(inchikey14, good))
    masses = []
    for row in rows:
        s = row["smiles"]
        assert row["formula"] == mol_formula(s)
        mass = float(row["exact_mass"])
        assert mass == pytest.approx(exact_mol_weight(s))
        assert mass + PROTON_MASS < 975 and mass + SODIUM_ION_MASS < 1000
        masses.append(mass)
    audit = json.loads(out.with_suffix(".audit.json").read_text())
    assert audit["total_unique_ik14"] == 4 and audit["overlap_with_holdout"] == 0
    assert audit["bin_quotas"] == audit["mass_histogram"] == audit["train_histogram"]
    assert {k:v for k,v in audit["mass_histogram"].items() if v} == {"100": 2, "150": 1, "950": 1}
    assert audit["mean_mass"] == pytest.approx(np.mean(masses))
    assert audit["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert audit["holdout_sha256"] == hashlib.sha256((tmp_path / "holdout_inchikey14.txt").read_bytes()).hexdigest()
    assert audit["rows_processed"] == len(source)
    assert audit["rejected"] == dict(invalid=1, mass=2, holdout=1, duplicate=1, excluded=2)


def test_explicit_boost_and_fail_closed_publication(tmp_path):
    args = _args(tmp_path, 3) + ["--target-min-mass", "450", "--target-max-mass", "550", "--heavy-boost", "2"]
    hold = tmp_path / "holdout_inchikey14.txt"
    source = tmp_path / "input.tsv"
    out = tmp_path / "matched.tsv"
    audit_path = out.with_suffix(".audit.json")
    source.write_text("smiles\n" + "\n".join("C"*n for n in (30, 33, 34, 40, 36, 37)))
    with pytest.raises(FileNotFoundError):
        corpus.main(args)
    for bad in ("", "WRONG\n", inchikey14("CC") + "\nWRONG"):
        hold.write_text(bad)
        with pytest.raises(ValueError, match="holdout"):
            corpus.main(args)
    assert not out.exists() and not audit_path.exists()
    hold.write_text(inchikey14("CO"))
    corpus.main(args)
    audit = json.loads(audit_path.read_text())
    assert audit["train_histogram"] is None
    assert audit["mass_histogram"]["450"] == 1 and audit["mass_histogram"]["500"] == 2
    assert 450 <= audit["min_mass"] <= audit["max_mass"] < 550
    before = out.read_bytes(), audit_path.read_bytes()
    source.write_text("C"*33)
    with pytest.raises(RuntimeError, match="shortfall"):
        corpus.main(args)
    bad = tmp_path / "bad.tsv"
    bad.write_text("smiles\nnot-a-molecule\n")
    with pytest.raises(ValueError, match="exclusion"):
        corpus.main(args + ["--exclude-tsv", str(bad)])
    assert before == (out.read_bytes(), audit_path.read_bytes())
