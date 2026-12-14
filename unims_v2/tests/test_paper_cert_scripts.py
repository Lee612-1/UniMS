"""CPU integration tests with the production checkpoint and archive serializers."""

import csv
import itertools
import json
from dataclasses import asdict

import numpy as np
import pytest
import torch
from rdkit import Chem
from tokenizers import Tokenizer, decoders, models

from unims_v2 import evaluator
from unims_v2.chem import inchikey14, mol_formula
from unims_v2.data.manifests import sha256_file
from unims_v2.fragments import extract_fragments, fragment_ion_masses
from unims_v2.models.unims import UniMS2, UniMS2Config
from unims_v2.scripts import audit_provenance_and_parity as audit
from unims_v2.scripts import bench_single_gpu_latency as bench
from unims_v2.scripts import eval_ar_multiband as mb
from unims_v2.scripts import extract_peak_atom_cases as figure
from unims_v2.tokenizer import SPECIAL_TOKENS, SafeBPETokenizer


def row(name, smi, fold="test", **values):
    result = dict(identifier=name, fold=fold, smiles=smi, inchikey=inchikey14(smi),
                  formula=mol_formula(smi), adduct="[M+H]+", precursor_mz="47.049",
                  collision_energy="25", instrument_type="Orbitrap", simulation_challenge="True",
                  mzs="31.018,19.018,47.049", intensities="100,50,25")
    return dict(result, **values)


def write_tsv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return path


def archive(path, rows, slots, ranker=None, digest="a" * 64, decoy="COC"):
    tables = []
    for r in rows:
        tables.append([dict(smiles=s, inchikey14=inchikey14(s), logp=lp, exact_formula=True)
                       for s, lp in ((decoy, -1.), (r["smiles"], -2.))])
    panel = dict(trues=[r["smiles"] for r in rows], true_iks=[inchikey14(r["smiles"]) for r in rows],
                 cand_tables=tables, raw_valid_cnts=[2] * len(rows), raw_form_cnts=[2] * len(rows),
                 full_score_top10=slots, total_draws=64)
    if ranker is not None:
        panel["ranker_score_top10"] = ranker
    mb._save_candidates(path, rows, panel, bench.WEIGHTS, digest, True)
    return path


@pytest.fixture
def tiny(tmp_path):
    torch.manual_seed(34)
    vocab = {s: i for i, s in enumerate((*SPECIAL_TOKENS, "C", "O"))}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.decoder = decoders.Fuse()
    SafeBPETokenizer(tok).save(tmp_path / "data_cache/smiles_bpe_2048.json")
    cfg = UniMS2Config(dim=32, trunk_layers=1, trunk_heads=4, spec_dim=32, spec_layers=1,
                       spec_heads=4, frag_dim=32, frag_layers=1, frag_heads=4, retrieval_proj_dim=16,
                       vocab_size=len(vocab), fp_dim=64, use_ar_decoder=True, use_mdlm_head=False,
                       shared_trunk=False, use_spec_fp_lora=True, use_sim_lora=True, use_dag_sim=True, sim_max_cuts=3,
                       sim_max_frags=64, use_isomer_ranker=True, ranker_dim=32, ranker_layers=1)
    model = UniMS2(cfg).eval()
    ckpt = tmp_path / "unified.pt"
    torch.save(dict(model=model.state_dict(), cfg=asdict(cfg)), ckpt)
    return model, ckpt


def test_latency_single_query_real_beam_and_3way(tmp_path, tiny, monkeypatch):
    model, ckpt = tiny
    rows = [row("train1", "C", "train"), row("train2", "CCCC", "train"),
            row("val1", "CCN", "val"), row("test1", "CCO")]
    tsv = write_tsv(tmp_path / "MassSpecGym1.5.tsv", rows)
    bank = ["F" + "".join(x) + "Cl" for x in itertools.product("CN", repeat=8)]
    tsv.with_name("MassSpecGym1.5_retrieval_candidates_mass.json").write_text(json.dumps({"CCO": bank}))
    out = tmp_path / "timing.json"
    original = mb._generate_and_score_queries
    calls = []

    def check_inputs(model, tok, queries, *args, **kwargs):
        assert len(queries) == 1 and "smiles" not in queries[0] and "inchikey" not in queries[0]
        assert kwargs["vocab_ring_tables"] and kwargs["dense_bands"]
        calls.append(kwargs["total_draws"])
        return original(model, tok, queries, *args, **kwargs)

    monkeypatch.setattr(mb, "_generate_and_score_queries", check_inputs)
    bench.main(["--ckpt", str(ckpt), "--workspace", str(tmp_path), "--massspecgym-tsv", str(tsv),
                "--n-queries", "1", "--device", "cpu", "--warmup", "1", "--draw-budgets", "32,64",
                "--out", str(out)])
    report = json.loads(out.read_text())
    assert calls == [32, 32, 64, 64]
    assert report["gpu_name"] is None and report["ckpt_sha256"] == sha256_file(ckpt)
    assert report["batch_size"] == 1 and report["use_isomer_ranker"] and report["use_spec_fp_lora"]
    assert report["retrieval"]["top_k"] == 32
    for name in ("simulation_raw_smiles", "simulation_cached_mol", "retrieval_3way"):
        result = report[name]
        assert result["query_ids"] == ["test1"] and result["n_queries"] == 1
        assert result["mean_ms"] == result["median_ms"] == result["p95_ms"] > 0
        assert result["peak_vram_gb"] is None
    for budget in ("32", "64"):
        result = report["denovo_known"][budget]
        assert result["mean_ms"] > 0 and 0 < result["verified_candidates"][0] <= 12
    with torch.no_grad():
        batch = bench.prepare_sim([Chem.MolFromSmiles("CCO")], rows[-1], model, torch.device("cpu"))
        cached = bench.predicted_peaks(batch.ions[0], bench.forward_sim(model, batch)[0].numpy())
        raw = bench.raw_sim(model, rows[-1], torch.device("cpu"))
        assert len(raw[0]) > 0
        np.testing.assert_allclose(raw, cached)


def test_leakage_and_incomplete_holdout_fail_closed(tmp_path):
    rows = [row("v", "CCN", "val"), row("t", "CCO")]
    tsv = write_tsv(tmp_path / "official.tsv", rows)
    holdout = tmp_path / "holdout.txt"
    holdout.write_text(inchikey14("CCN") + "\n")
    bad = write_tsv(tmp_path / "bad.tsv", [
        dict(smiles="OCC", inchikey14=inchikey14("C")), dict(smiles="bad!", inchikey14="")])
    shard = tmp_path / "bad.pt"
    torch.save(dict(smiles=["CN", "NCC"], inchikey14=[inchikey14("CCO"), inchikey14("C")]), shard)
    out = tmp_path / "failed.json"
    with pytest.raises(SystemExit) as exc:
        audit.main(["--audit-provenance", "--massspecgym-tsv", str(tsv), "--holdout-iks", str(holdout),
                    "--extra-tsv", str(bad), "--synth-pt", str(shard), "--fast-sha", "--out", str(out)])
    assert exc.value.code == 1
    report = json.loads(out.read_text())["provenance"]
    assert not report["passed"] and report["holdout"]["missing_examples"] == [inchikey14("CCO")]
    extra, synth = report["files"]
    assert extra["invalid"] == 1 and extra["overlap_rows"] == 1
    assert "sample_sha256" in extra and "sha256" not in extra
    assert synth["overlap_rows"] == synth["key_mismatches"] == 2


@pytest.mark.parametrize("suffix", [".pkl.gz", ".pt.gz"])
def test_certificate_and_paired_fixed_slots(tmp_path, suffix, monkeypatch):
    rows = [row("a", "CCO"), row("b", "CCO", precursor_mz="300", collision_energy="nan"),
            row("c", "CCC", adduct="[M+Na]+", simulation_challenge="False", precursor_mz="700")]
    tsv = write_tsv(tmp_path / "official.tsv", rows + [row("v", "N", "val")])
    holdout = tmp_path / "holdout.txt"
    holdout.write_text("\n".join(inchikey14(x) for x in ("N", "CCO", "CCC")))
    shard = tmp_path / "synth.pt"
    torch.save(dict(smiles=["CCCC", "CN"], inchikey14=[inchikey14("CCCC"), inchikey14("CN")],
                    peak_mzs=np.ones(4, np.float32)), shard)
    corpus = write_tsv(tmp_path / "corpus.tsv", [dict(smiles="C", inchikey14=inchikey14("C"))])
    extra = write_tsv(tmp_path / "extra.tsv", [dict(smiles="CO")])
    slots = [[None, "CCO"], ["!", "CCO"], ["CCC"]]
    ranker = [["CCO"], ["CCO"], [None] * 10 + ["CCC"]]
    path = archive(tmp_path / ("archive" + suffix), rows, slots, ranker)
    out = tmp_path / "audit.json"
    calls = []

    def solver(a, b, time_limit):
        calls.append(time_limit)
        return 4.

    audit.distance.cache_clear()
    monkeypatch.setattr(evaluator, "compute_mces", solver)
    audit.main(["--audit-provenance", "--verify-archive", str(path), "--holdout-iks", str(holdout),
                "--massspecgym-tsv", str(tsv), "--corpus-tsv", str(corpus), "--extra-tsv", str(extra),
                "--synth-pt", str(shard), "--compute-mces", "--ci-resamples", "100", "--out", str(out)])
    report = json.loads(out.read_text())
    assert calls and set(calls) == {5.}
    p = report["provenance"]
    assert p["passed"] and p["all_smiles_verified"]
    assert [f["sha256"] for f in p["files"]] == list(map(sha256_file, (corpus, extra, shard)))
    result = report["parity"]
    arm = result["arms"][audit.FULL]
    assert arm["all"]["top1_acc"] == arm["all"]["top1_tanimoto"] == 1 / 3
    assert arm["all"]["top10_acc"] == arm["all"]["top10_tanimoto"] == 1.
    assert arm["all"]["top1_mces"] == pytest.approx(200 / 3)
    assert arm["molecule_macro"]["top1_acc"] == arm["first_spectrum_per_molecule"]["top1_acc"] == .5
    assert result["arms"][audit.RANKER]["all"]["top10_acc"] == 2 / 3
    strata = arm["strata"]
    assert strata["replicate_count"]["2-5"]["n"] == 2 and strata["has_ce"]["no_ce"]["n"] == 1
    assert strata["precursor_mz"]["300-500"]["n"] == strata["precursor_mz"][">=700"]["n"] == 1
    assert strata["adduct"]["[M+Na]+"]["top1_acc"] == strata["simulation_challenge"]["false"]["top1_acc"] == 1
    deltas = result["paired_deltas"]
    assert len(deltas) == 3
    delta = deltas[audit.RANKER + "_minus_ar_only"]["top1_acc"]
    assert delta["mean"] == 2 / 3 and delta["p"] == 1.
    assert delta["ci_low"] == 0 and delta["ci_high"] == 1
    assert audit.exact_p([1, 1, 1, 1], ["a", "a", "b", "c"]) == .25


def test_figure_lock_dedup_alignment_and_real_projections(tmp_path, tiny):
    model, ckpt = tiny
    smi, decoy = "C" * 13 + "O", "C" * 6 + "O" + "C" * 7
    mol = bench.canonical_mol(smi)
    frags = extract_fragments(mol, max_cuts=3, max_fragments=64)
    ions, _ = fragment_ion_masses(frags)
    # These terminal alkyl fragments require a longer chain than either
    # branch of the ether decoy. Shift by 0.5 mDa to check the error sign.
    observed = ions[2:13:2, 6] + .0005
    rows = [row(str(i), smi, mzs=",".join(map(str, observed)), intensities="1,2,3,4,5,6",
                precursor_mz="201.22") for i in range(2)]
    tsv = write_tsv(tmp_path / "official.tsv", rows)
    path = tmp_path / "known.pt.gz"
    out = tmp_path / "cases.json"
    args = ["--ckpt", str(ckpt), "--candidates", str(path), "--massspecgym-tsv", str(tsv),
            "--out", str(out), "--device", "cpu"]
    archive(path, rows, [[smi], [smi]])
    with pytest.raises(ValueError, match="checkpoint"):
        figure.main(args)
    archive(path, rows, [[decoy], [decoy]], [[smi], [smi]], sha256_file(ckpt), decoy)
    figure.main(args)
    report = json.loads(out.read_text())
    assert report["n_cases"] == 1 and report["n_eligible"] == 2
    case = report["cases"][0]
    assert case["solved_by"] == [audit.RANKER] and case["isomer_rescue"]
    wrong = case["ar_decoy"]
    assert wrong["smiles"] == decoy
    assert report["n_confirmed_isomer_contrasts"] == 1
    assert case["forward_contrast"]
    assert case["forward_contrast"] == (wrong["sim_cosine"] < case["sim_cosine"]
                                        and wrong["unexplained_exp_int"] > case["unexplained_exp_int"])
    assert len(case["atom_coords"]) == 14 and len(case["bonds"]) == 13
    assert case["atom_symbols"] == [a.GetSymbol() for a in mol.GetAtoms()]
    assert case["experimental_peaks"][0][0] == min(observed)
    assert case["matched_fragments"]
    for match in case["matched_fragments"]:
        f, c = match["fragment_index"], match["ion_channel"]
        assert match["frag_atoms"] == np.flatnonzero(frags.masks[f]).tolist()
        assert match["pred_mz"] == ions[f, c] and match["subformula"]
        assert match["error_mda"] == pytest.approx(-.5, abs=.01)
    with torch.no_grad():
        device = torch.device("cpu")
        inputs, kw, _, _ = bench.spectrum_inputs(rows[0], model, device, known=True)
        peak = model.encode_spectrum(*inputs, **kw)["peak_emb"]
        graph = bench.graph_batch([mol], device)
        atoms, _ = model.encode_molecule(**graph, for_sim=False)
        head = model.retrieval_head
        expected = head.project_spec(peak, inputs[2])[0, 1:] @ head.project_mol(atoms, graph["atom_mask"])[0].T
    np.testing.assert_allclose(case["maxsim_matrix"], expected.numpy(), atol=1e-6)
    rows[0]["fold"] = "val"
    write_tsv(tsv, rows)
    with pytest.raises(ValueError, match="fold"):
        figure.main(args)


def test_sampled_shard_checks_every_stored_key_and_reports_scope(tmp_path):
    tsv = write_tsv(tmp_path / "msg.tsv", [row("v", "CCN", "val"), row("t", "CCO")])
    holdout = tmp_path / "holdout.txt"
    holdout.write_text(inchikey14("CCN") + "\n" + inchikey14("CCO"))
    shard, out = tmp_path / "synth.pt", tmp_path / "result.json"
    args = ["--audit-provenance", "--massspecgym-tsv", str(tsv), "--holdout-iks", str(holdout),
            "--synth-pt", str(shard), "--shard-sample", "1", "--out", str(out)]
    smiles = ["C", "O", "N"]
    payload = dict(smiles=smiles, inchikey14=list(map(inchikey14, smiles)), peaks=torch.ones(50))
    torch.save(payload, shard)
    with pytest.raises(SystemExit):
        audit.main(args)
    p = json.loads(out.read_text())["provenance"]
    assert not p["passed"] and not p["all_smiles_verified"]
    assert p["files"][0]["recomputed"] == 1 and p["files"][0]["rows"] == 3
    p_full = audit.main([a for a in args if a not in ("--shard-sample", "1")])["provenance"]
    assert p_full["passed"] and p_full["all_smiles_verified"]
    payload["inchikey14"][0] = inchikey14("CCO")
    torch.save(payload, shard)
    with pytest.raises(SystemExit):
        audit.main(args)
    result = json.loads(out.read_text())["provenance"]["files"][0]
    assert result["overlap_rows"] == 1 and result["key_mismatches"] == 0


def test_archive_only_without_ranker_distinguishes_three_weightings(tmp_path):
    rows = [row(str(i), "CCO", precursor_mz="500") for i in range(6)] + [row("last", "CC")]
    tsv = write_tsv(tmp_path / "msg.tsv", rows)
    slots = [["CCO"]] + [[None]] * 6
    path = archive(tmp_path / "no_ranker.pkl.gz", rows, slots)
    report = audit.main(["--verify-archive", str(path), "--massspecgym-tsv", str(tsv),
                         "--ci-resamples", "50", "--out", str(tmp_path / "out.json")])
    arms = report["parity"]["arms"]
    assert set(arms) == {audit.FULL, "ar_only"}
    full = arms[audit.FULL]
    assert full["all"]["top1_acc"] == 1 / 7
    assert full["molecule_macro"]["top1_acc"] == 1 / 12
    assert full["first_spectrum_per_molecule"]["top1_acc"] == 1 / 2
    assert full["strata"]["replicate_count"]["6+"]["n"] == 6
    assert full["strata"]["precursor_mz"]["500-700"]["n"] == 6
    expected = evaluator.bootstrap_ci([1.] + [0.] * 6, clusters=[r["inchikey"] for r in rows],
                                      confidence=.95, n_resamples=50)
    assert full["all"]["ci_95"]["top1_acc"] == expected
