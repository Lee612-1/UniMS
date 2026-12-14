"""CPU integration coverage for Pillar 4, including gzip archives and real AR decoding."""

import gzip
import json
import pickle
import sys
from dataclasses import asdict
from unittest.mock import patch

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, decoders, models

from unims_v2 import evaluator
from unims_v2.chem import formula_to_vector, inchikey14, tanimoto_ecfp4
from unims_v2.models.ar_decoder import inject_lora_into_trunk
from unims_v2.models.isomer_ranker import (
    FEATURE_DIM, FEATURE_NAMES, UnifiedIsomerRanker, build_ranker_features,
)
from unims_v2.models.unims import UniMS2, UniMS2Config, load_unims2_checkpoint
from unims_v2.scripts import eval_ar_multiband as mb
from unims_v2.scripts import train_isomer_ranker as train
from unims_v2.tokenizer import SPECIAL_TOKENS, SafeBPETokenizer


def _candidate(smi, lp, signal, **kwargs):
    return dict(smiles=smi, inchikey14=inchikey14(smi), logp=lp, norm_logp=lp / 4,
                sim_cosine=signal, ret_score=signal, fp_cos=signal, fp_tani=signal,
                view_hits=1, count=2, exact_formula=True, **kwargs)


def test_equivariant_features_attention_padding_and_schema():
    torch.manual_seed(12)
    rows = [_candidate(s, lp, .1 * i) for i, (s, lp) in enumerate(
        [("CCCO", -1), ("CCOC", -1), ("CC(C)O", -2), ("CCC", -4)])]
    head = UnifiedIsomerRanker().eval()
    x, ar, mask = build_ranker_features({}, rows)
    assert x.shape == (32, FEATURE_DIM) and x.dtype == torch.float32
    assert mask.sum() == 4 and not x[4:].any()
    assert torch.equal(head(x, ar, mask), ar)
    assert torch.equal(head(x[None], ar[None], mask[None]), ar[None])
    assert head.feature_schema_version.item() == 1
    with torch.no_grad():
        torch.nn.init.normal_(head.delta_head[-1].weight, std=.1)
        scores = head(x, ar, mask)
        assert not torch.equal(scores, ar)
        perm = [1, 3, 2, 0]
        new = build_ranker_features({}, [rows[i] for i in perm], 4)
        torch.testing.assert_close(new[0], x[perm])
        torch.testing.assert_close(head(*new), scores[perm], atol=1e-5, rtol=0)
        shuffled = torch.randperm(32)
        torch.testing.assert_close(head(x[shuffled], ar[shuffled], mask[shuffled]), scores[shuffled],
                                   atol=1e-5, rtol=0)
        assert torch.isfinite(head(*build_ranker_features({}, []))).all()
    state = head.state_dict()
    state["feature_schema_version"] = torch.tensor(2)
    with pytest.raises(RuntimeError, match="schema"):
        head.load_state_dict(state)


def test_missing_verifiers_consensus_and_label_firewall():
    class OnlyMeta(dict):
        def get(self, key, *args):
            assert key in ("adduct", "collision_energy", "precursor_mz", "known_formula", "n_total_cands")
            return super().get(key, *args)

        def __getitem__(self, key):
            raise AssertionError(key)

    meta = OnlyMeta(adduct="[M+Na]+", collision_energy="nan", precursor_mz=300., known_formula=True,
                    n_total_cands=12, true_smiles="forbidden", true_ik14="forbidden")
    rows = [_candidate("CCO", -2., .3), _candidate("COC", -3., .7),
            _candidate("C", -5., 0., in_shortlist=False),
            dict(smiles="CC", logp=-6., s_sim=None, s_ret=np.inf),
            dict(smiles="O", logp=-7., sim_cos=np.nan), dict(smiles="N", logp=-8.)]
    x, ar, mask = build_ranker_features(meta, rows)
    assert torch.isfinite(x).all() and torch.isfinite(ar).all() and mask.sum() == 6
    col = FEATURE_NAMES.index
    for signal in ("sim", "ret"):
        assert x[:, col("has_" + signal + "_score")].sum() == 2
        assert x[:6, col("s_" + signal + "_z")].tolist() == [-1., 1., 0., 0., 0., 0.]
    assert x[0, col("is_mna")] == 1 and x[0, col("has_ce")] == 0
    assert x[0, col("formula_prior_logp")] == 0
    pair = build_ranker_features(meta, rows[:2])[0]
    assert pair[0, col("tani_to_ar_top1")] == 1.
    assert pair[0, col("ar_weighted_mean_tani")].item() == pytest.approx(tanimoto_ecfp4("CCO", "COC"))
    single, ar, mask = build_ranker_features(meta, rows[:1])
    assert mask.sum() == 1 and not ar.any()
    assert single[0, col("ar_weighted_mean_tani")] == single[0, col("top1_top2_logp_margin")] == 0.


def test_listnet_missing_hit_and_padding():
    logits = torch.tensor([[1., -1., 99.], [0., 0., 0.]], requires_grad=True)
    mask = torch.tensor([[True, True, False], [False, False, False]])
    target = torch.tensor([-1, -1])
    loss = train.listwise_loss(logits, mask, target, torch.tensor([[0., 1., 1.], [0., 0., 0.]]))
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad[0, 1] < 0 and logits.grad[0, 0] > 0
    assert not logits.grad[~mask].any()


def _tiny(**options):
    return UniMS2(UniMS2Config(
        dim=32, trunk_layers=1, trunk_heads=4, spec_dim=32, spec_layers=1, spec_heads=4,
        frag_dim=32, frag_layers=1, frag_heads=4, retrieval_proj_dim=16, vocab_size=7,
        use_ar_decoder=True, use_spec_fp_lora=True, use_subform=True, **options,
    )).eval()


def _archive(path, sizes):
    queries = []
    for n in sizes:
        true, decoy = "C" * n + "O", "CO" + "C" * (n - 1)
        for _ in range(3):
            queries.append(dict(true_ik14=inchikey14(true), true_smiles=true,
                                candidates=[_candidate(decoy, -2., .05), _candidate(true, -3., .95)]))
    with gzip.open(path, "wb") as stream:
        payload = dict(schema_version=1, known_formula=True, queries=queries)
        if ".pt" in path.suffixes:
            torch.save(payload, stream)
        else:
            pickle.dump(payload, stream)
    return queries


def test_train_merge_strip_and_leakage(tmp_path):
    tr, va = tmp_path / "tr.pt.gz", tmp_path / "val.pkl"
    _archive(tr, range(2, 12))
    queries = _archive(va, range(12, 15))
    base, out = tmp_path / "base.pt", tmp_path / "unified.pt"
    model = _tiny()
    cfg = asdict(model.cfg)
    for key in ("use_isomer_ranker", "use_mdlm_head", "ranker_dim", "ranker_heads", "ranker_layers", "ranker_in_dim"):
        del cfg[key]
    original = {"module." + k: v for k, v in model.state_dict().items()}
    torch.save(dict(model=original, cfg=cfg, epoch=4), base)
    old, _ = load_unims2_checkpoint(base, torch.device("cpu"))
    assert old.isomer_ranker is None and old.mdlm_head is not None
    args = ["--train-cands", str(tr), "--val-cands", str(va), "--device", "cpu"]
    report = train.main(args + ["--merge-into-ckpt", str(base), "--out-ckpt", str(out), "--strip-mdlm-head"])
    arms = report["metrics"]
    assert set(arms) == {"AR-Only", "Linear 4-Signal Fusion", "UnifiedIsomerRanker"}
    for metric in ("top1_acc", "top1_tanimoto", "raw_hit_conversion"):
        assert arms["UnifiedIsomerRanker"][metric] > arms["AR-Only"][metric]
    merged, ck = load_unims2_checkpoint(out, torch.device("cpu"))
    assert merged.mdlm_head is None and ck["cfg"]["use_mdlm_head"] is False
    assert merged.isomer_ranker is not None and ck["cfg"]["use_isomer_ranker"] and ck["epoch"] == 4
    assert not any("mdlm_head." in k for k in ck["model"])
    for k, v in original.items():
        if not k.startswith("module.mdlm_head."):
            actual = ck["model"][k].contiguous().flatten().view(torch.uint8)
            assert torch.equal(actual, v.contiguous().flatten().view(torch.uint8))
    q = queries[0]
    ranked = mb._rank_native(q["candidates"], merged.isomer_ranker, {"known_formula": True})
    assert ranked[0]["inchikey14"] == q["true_ik14"]
    with pytest.raises(ValueError, match="LEAKAGE"):
        train.main(["--train-cands", str(tr), "--val-cands", str(tr)])
    holdout = tmp_path / "holdout.txt"
    holdout.write_text(q["true_ik14"] + "\n")
    with pytest.raises(ValueError, match="LEAKAGE"):
        train.main(args + ["--holdout-ik-file", str(holdout)])


def test_lora_merge_retains_mdlm_and_checks_nested_schema(tmp_path):
    base, out = tmp_path / "lora.pt", tmp_path / "merged.pt"
    model = _tiny()
    inject_lora_into_trunk(model.trunk, rank=4, alpha=8.)
    torch.save(dict(model=model.state_dict(), cfg=asdict(model.cfg),
                    decoder="ar_lora", lora_rank=4, lora_alpha=8.), base)
    config = dict(in_dim=FEATURE_DIM, d_model=32, n_layers=1, n_heads=4)
    state = UnifiedIsomerRanker(**config).state_dict()
    train.merge_into_checkpoint(base, out, state, config)
    merged, ck = load_unims2_checkpoint(out, torch.device("cpu"))
    assert merged.mdlm_head is not None and merged.cfg.ranker_dim == 32
    for k, v in model.state_dict().items():
        assert torch.equal(ck["model"][k], v)
    ck["model"]["isomer_ranker.feature_schema_version"] = torch.tensor(0)
    torch.save(ck, out)
    with pytest.raises(RuntimeError, match="schema"):
        load_unims2_checkpoint(out, torch.device("cpu"))


def test_grouped_cv_and_holdback(tmp_path):
    path = tmp_path / "all.pkl.gz"
    iks = [q["true_ik14"] for q in _archive(path, range(2, 12))]
    splits = list(train.grouped_splits(iks, cv_folds=5))
    assert splits == list(train.grouped_splits(iks, cv_folds=5))
    assert sorted(i for _, val in splits for i in val) == list(range(len(iks)))
    for tr, va in splits:
        assert not {iks[i] for i in tr} & {iks[i] for i in va}
    assert len(next(train.grouped_splits(iks, val_frac=.2))[1]) == 6
    report = train.main(["--cands", str(path), "--cv-folds", "5", "--epochs", "1", "--device", "cpu",
                         "--ranker-dim", "32", "--ranker-layers", "1"])
    assert len(report["folds"]) == 5 and all(f["n_val"] == 6 for f in report["folds"])


def test_ranker_preserves_priority_and_ar_tail():
    rows = [_candidate("C" * i, -float(i), .5) for i in range(1, 36)]
    rows[0]["exact_formula"] = False
    head = UnifiedIsomerRanker().eval()
    ranked = mb._rank_native(rows[::-1], head, {}, "native")
    assert ranked == rows[1:] + rows[:1]
    assert sum(x["native"] is not None for x in rows) == 32
    assert all(x["native"] is None for x in ranked[32:])
    assert mb._rank_native(rows[:1], head, {}) == rows[:1]


def test_calibration_allocation_and_prior():
    pm = np.array([61., 21., 42., 61.])
    pf = np.zeros((4, 5))
    pf[:, -2] = np.sqrt([1., .3, .7, 1.])
    sf = np.zeros((4, 24))
    sf[[0, 1, 3], -4] = 1.
    with patch.object(mb, "annotate_peaks_subformula", side_effect=[sf, 1. - sf]):
        _, lp = mb._calibrate_formulas([(None, 1.), (None, .8)], pm, pf, "[M+H]+", .5)
    assert lp[1] - lp[0] == pytest.approx(1.2)
    assert np.exp(lp).sum() == pytest.approx(1.)
    assert mb._allocate_draws(np.array([.6, .4]), 100, floor=16) == [60, 40]
    assert mb._allocate_draws(np.array([.8, .19, .01]), 100, floor=16) == [68, 16, 16]
    for budget in (3, 79, 80, 257):
        draws = mb._allocate_draws(np.array([.97, .02, .01, 0., 0.]), budget, floor=16)
        assert sum(draws) == budget and min(draws) >= (16 if budget >= 80 else 0)
    items = [_candidate("CCO", -1., 0., formula_prior_logp=lp[0]),
             _candidate("COC", -2., 0., formula_prior_logp=lp[1])]
    assert mb._rank_items(items, (0, 0, 0, 0, .5), False, False, False, formula_prior_weight=.6) == items[::-1]


def test_unknown_cli_reencodes_and_is_label_blind(tmp_path, monkeypatch):
    torch.manual_seed(8)
    model = _tiny(use_isomer_ranker=True)
    vocab = {s: i for i, s in enumerate((*SPECIAL_TOKENS, "C", "O"))}
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.decoder = decoders.Fuse()
    tok = SafeBPETokenizer(tokenizer)
    tok.save(tmp_path / "data_cache/smiles_bpe_2048.json")
    ckpt, archive, out = tmp_path / "tiny.pt", tmp_path / "unknown.pt.gz", tmp_path / "report.json"
    torch.save(dict(model=model.state_dict(), cfg=asdict(model.cfg)), ckpt)
    row = dict(identifier="a", fold="test", smiles="CC", formula="C2H6", adduct="[M+H]+",
               precursor_mz="31.054", mzs="15.023,19.0184,31.054", intensities="1,2,10", collision_energy="25")
    hyps = [(formula_to_vector(f)[0], 0.) for f in ("C2H6", "CH4O")]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(mb, "load_massspecgym_tsv", lambda path: [row])
    monkeypatch.setattr(mb, "_fit_train_active_bit_rule", lambda rows: (1., 0.))
    monkeypatch.setattr(mb, "predict_mass_constrained_formulas", lambda *args, **kw: hyps)
    # MCES is orthogonal to this test and requires a separate external CBC solver.
    monkeypatch.setattr(evaluator, "compute_mces", lambda *args: 1.)
    monkeypatch.setattr(sys, "argv", [
        "eval_ar_multiband", "--workspace", str(tmp_path), "--ckpt", str(ckpt), "--eval-fold", "test",
        "--all-spectra", "--unknown-formula", "--unknown-reencode-hypotheses", "--formula-temp", "2",
        "--draws", "40", "--shortlist-k", "2", "--frozen-weights", "0.4,0.4,0.25,0,1.5", "--canonical-logp",
        "--save-candidates", str(archive), "--out", str(out),
    ])
    mb.main()
    report = json.loads(out.read_text())
    c = report["unk_recall_cascade"]
    assert {
        "formula_in_topH", "raw_hit_in_topH", "shortlist_hit_in_topH",
        "top10_in_shortlist", "top1_in_shortlist", "raw_hit_any",
        "shortlist_hit", "top10_acc", "top1_acc", "off_formula_raw_hit",
    }.issubset(c)
    assert c["formula_in_topH"] >= c["raw_hit_in_topH"] >= c["shortlist_hit_in_topH"] >= c["top10_in_shortlist"] >= c["top1_in_shortlist"]
    assert report["unk_recall_cascade"]["formula_in_topH"] == 1.
    arms = report["confirm_3k_ablation"]
    assert arms["5_full_unified_5signal"]["formula_prior_weight"] == .6
    assert arms["1_ar_logp_only"]["formula_prior_weight"] == 0
    assert arms["6_unified_isomer_ranker"]["metrics"]["raw_hit_any"] == arms["1_ar_logp_only"]["metrics"]["raw_hit_any"]
    with gzip.open(archive, "rb") as stream:
        exported, = torch.load(stream, weights_only=True)["queries"]
    assert sorted(exported["ranker_top10_smiles"][:2]) == ["CC", "CO"]
    assert exported["ranker_top10_smiles"][2:] == [None] * 8
    items = exported["candidates"]
    assert {x["hypothesis_index"] for x in items} == {0, 1}
    assert all(x["formula_prior_logp"] < 0 and x["canon_logp"] is not None for x in items)
    assert sum(x["count"] for x in items) == 40 and min(x["count"] for x in items) >= 16
    assert sum(np.exp(x["formula_prior_logp"]) for x in items) == pytest.approx(1.)
    args = (torch.device("cpu"), torch.from_numpy(tok.compute_vocab_heavy_atom_table()),
            *map(torch.from_numpy, mb.compute_vocab_paren_tables(tok)), 1., 0.)
    opts = dict(total_draws=40, known_formula=False, unknown_reencode_hypotheses=True, formula_temp=2.,
                canonical_logp=True, base_seed=42, shortlist_k=2)
    with patch.object(model, "encode_spectrum", wraps=model.encode_spectrum) as enc, \
         patch.object(mb, "score_and_attribute_candidates", wraps=mb.score_and_attribute_candidates) as verify:
        swapped = mb.generate_and_score_panel(model, tok, [dict(row, smiles="CO", formula="CH4O")], *args, **opts)
    assert [c.kwargs["for_fp"] for c in enc.call_args_list] == [False, False, True, False, True]
    assert "formula_vec" not in enc.call_args_list[0].kwargs
    for i, call in enumerate(enc.call_args_list[1:]):
        assert call.kwargs["has_formula"].item()
        np.testing.assert_array_equal(call.kwargs["formula_vec"][0].numpy(), hyps[i // 2][0])
        assert call.kwargs["subform_feats"].shape == (1, 4, 24)
    assert verify.call_count == 2
    assert not torch.equal(verify.call_args_list[0].args[1], verify.call_args_list[1].args[1])
    assert swapped["cand_tables"][0] == [
        {k: v for k, v in x.items() if k not in ("full_score", "ranker_score")} for x in items]


def test_p4_reviewer_guards(tmp_path):
    from unims_v2.models.isomer_ranker import ranker_shortlist
    from unims_v2.scripts import train_isomer_ranker as tir
    # M1: literal K=0 forward
    rk = UnifiedIsomerRanker()
    z = rk(torch.zeros(2, 0, FEATURE_DIM), torch.zeros(2, 0), torch.zeros(2, 0, dtype=torch.bool))
    assert z.shape == (2, 0)
    # M2: boundary tie permutation equivariance in ranker_shortlist
    cands = [{"smiles": f"C{'C'*i}", "exact_formula": True, "logp": -1.0} for i in range(35)]
    p1, _ = ranker_shortlist(cands, 32)
    p2, _ = ranker_shortlist(list(reversed(cands)), 32)
    assert [x["smiles"] for x in p1] == [x["smiles"] for x in p2]
    # H2: test-fold archive hard-rejected by train_isomer_ranker.load_candidates
    bad_arc = tmp_path / "test_leak.pt.gz"
    with gzip.open(bad_arc, "wb") as f:
        torch.save({"schema_version": 1, "queries": [{"fold": "test", "true_smiles": "CCO", "true_ik14": inchikey14("CCO"), "candidates": []}]}, f)
    with pytest.raises(ValueError, match="test-fold"):
        tir.load_candidates(bad_arc)
    # M4: --strip-mdlm-head rejected when use_ar_decoder=False
    base = tmp_path / "mdlm_only.pt"
    m = UniMS2(UniMS2Config(
        dim=32, trunk_layers=1, trunk_heads=4, spec_dim=32, spec_layers=1, spec_heads=4,
        frag_dim=32, frag_layers=1, frag_heads=4, retrieval_proj_dim=16, vocab_size=7,
        use_ar_decoder=False,
    )).eval()
    torch.save({"model": m.state_dict(), "cfg": asdict(m.cfg)}, base)
    with pytest.raises(ValueError, match="use_ar_decoder=False"):
        tir.merge_into_checkpoint(base, tmp_path / "out.pt", rk.state_dict(),
                                  dict(in_dim=FEATURE_DIM, d_model=128, n_layers=2, n_heads=4), strip_mdlm_head=True)
