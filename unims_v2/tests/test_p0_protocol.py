"""CPU regression tests for hard negatives, fixed-slot evaluation and multiband inference."""

import gzip
import hashlib
import json
import pickle
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

from unims_v2 import evaluator as ev
from unims_v2.chem import formula_to_vector, inchikey14
from unims_v2.models.unims import UniMS2, UniMS2Config
from unims_v2.scripts import eval_ar_multiband as mb
from unims_v2.scripts.eval_benchmark import _peak_intensity_features
from unims_v2.scripts.train_ar_dpo import _classify_rollouts, select_hard_isomer_loser


def test_hard_isomer_rejects_invalid_wrong_formula_and_same_ik():
    smiles = ["C(", "CC", "OCC", "COC"]
    eligible, iks = _classify_rollouts(smiles, True, "C2H6O", require_ik=True)
    assert eligible == [False, False, True, True]
    rewards = np.array([4., 3., 2., 1.])
    gt = inchikey14("CCO")
    assert select_hard_isomer_loser(rewards[:3], eligible[:3], iks[:3], gt) == (None, False)
    assert select_hard_isomer_loser(rewards, eligible, iks, gt) == (3, True)
    assert select_hard_isomer_loser(rewards, [True], [""], gt) == (None, False)


def test_precomputed_metrics_exact_and_shared_caches():
    truths = ["CCO", "COC", "CCO", "O=c1cccc[nH]1"]
    preds = [[None, "invalid", "CCCO", "OCCC", "CCO"], [], ["CCCO"], ["Oc1ccccn1"]]
    kwargs = dict(ks=(1, 2, 10), compute_mces_flag=True, mces_ks=(1, 10), mces_workers=1,
                  clusters=["a", "b", "a", "c"], ci_resamples=50, raw_draw_budget=5,
                  raw_valid_counts=[3, 0, 1, 1], raw_formula_match_counts=[1, 0, 0, 1])
    keys = [[inchikey14(s) for s in row] for row in preds]
    expected = ev.evaluate_denovo_predictions(truths, preds, **kwargs)
    assert expected["top1_acc"] == 0.25 and expected["top10_acc"] == 0.5
    mces, tani = {}, {}
    kwargs.update(ranked_pred_iks=keys, true_iks=list(map(inchikey14, truths)),
                  mces_pair_cache=mces, tanimoto_pair_cache=tani)
    with patch.object(ev, "inchikey14", side_effect=AssertionError):
        assert ev.evaluate_denovo_predictions(truths, preds, **kwargs) == expected
        assert mces["CCO", "CCCO"] == 1.0
        with patch.object(ev, "compute_mces", side_effect=AssertionError), \
             patch.object(ev, "tanimoto_ecfp4", side_effect=AssertionError):
            assert ev.evaluate_denovo_predictions(truths, preds, **kwargs) == expected

    slots = [ev.materialize_fixed_slots(row, iks) for row, iks in zip(preds, keys)]
    assert slots[0] == ["CCCO", "CCO"] + [None] * 8 and slots[1] == [None] * 10
    fixed = ev.evaluate_denovo_predictions(truths, slots, ks=(1, 2, 10))
    for k in (1, 2, 10):
        assert fixed[f"top{k}_acc"] == expected[f"top{k}_acc"]
    assert ev.materialize_fixed_slots(preds[0], keys[0], 1) == ["CCCO"]
    with pytest.raises(ValueError):
        ev.materialize_fixed_slots(["C"], [])


def test_mces_timeout_and_bad_solver_results():
    import sys, types
    fake_pkg = types.ModuleType("myopic_mces")
    fake_mod = types.ModuleType("myopic_mces.myopic_mces")
    calls = []
    ret = {"val": (0, 1.0, 0, 1), "exc": None}

    def fake_mces(*args, **kwargs):
        calls.append(kwargs)
        if ret["exc"] is not None:
            raise ret["exc"]
        return ret["val"]

    fake_mod.MCES = fake_mces
    fake_pkg.myopic_mces = fake_mod
    with patch.dict(sys.modules, {"myopic_mces": fake_pkg, "myopic_mces.myopic_mces": fake_mod}):
        assert ev.compute_mces("CCO", "CCCO") == 1.0
        assert calls[-1]["solver_options"] == {"msg": 0, "timeLimit": 5.0}
        ev.compute_mces("CCO", "CCCO", time_limit=None)
        assert calls[-1]["solver_options"] == {"msg": 0}
        for bad in (np.nan, np.inf, -1):
            ret["val"] = (0, bad, 0, 1)
            with pytest.raises(ValueError):
                ev.compute_mces("CCO", "CCCO")
        ret["exc"] = RuntimeError("no solution")
        with pytest.raises(RuntimeError):
            ev.compute_mces("CCO", "CCCO")
        assert ev.compute_mces("CCO", "") == ev.INVALID_MCES_DISTANCE


def test_normalize_formula_equivalence_audit():
    from unims_v2.chem import normalize_formula
    assert normalize_formula("C2O2H4") == "C2H4O2"
    assert normalize_formula("C2H3O2-") == "C2H3O2"
    assert normalize_formula("C4H12N+") == "C4H12N"
    rows = [
        {"identifier": "1", "smiles": "CC(=O)O", "formula": "C2O2H4"},
        {"identifier": "2", "smiles": "CC(=O)[O-]", "formula": "C2H3O2-"},
        {"identifier": "3", "smiles": "C[N+](C)(C)C", "formula": "C4H12N+"},
    ]
    mb._audit_formulas(rows)


class Tokenizer:
    pad_id = 0

    def decode(self, ids, skip_special=True):
        return {4: "CC(=O)O", 5: "CC(=O)[O-]", 6: "OC(=O)C", 7: "COC=O"}[ids[1]]

    def compute_vocab_heavy_atom_table(self):
        return np.zeros((8, 60), dtype=np.int64)


def test_acetate_evidence_never_inherited_by_acid():
    candidates = {}
    ids = torch.tensor([[2, 5, 3, 0], [2, 4, 3, 0], [2, 6, 3, 0]])
    counts = mb._collect_draws(candidates, Tokenizer(), ids, torch.tensor([-1., -9., -8.]),
                               ["bin", "soft", "soft"], {"C2H4O2"}, "C2H4O2", False)
    assert counts == (3, 2) and len(candidates) == 2
    assert len({item["inchikey14"] for item in candidates.values()}) == 1
    acid, = mb._collapse_by_ik(candidates)
    assert acid["formula"] == "C2H4O2" and acid["smiles"] == "CC(=O)O"
    assert acid["logp"] == -8 and acid["norm_logp"] == -4 and acid["count"] == 2
    assert acid["views"] == {"soft"} and not acid["is_beam"]
    mb._collect_draws(candidates, Tokenizer(), ids[:1], torch.tensor([0.]),
                      ["beam"], {"C2H4O2"}, "C2H4O2", True)
    assert mb._collapse_by_ik(candidates) == [acid] and not acid["is_beam"]


ROW = dict(identifier="Q1", fold="test", formula="C2H4O2", adduct="[M+H]+", instrument_type="Orbitrap",
           collision_energy="25", precursor_mz="61.0284", mzs="15.02,43.018,61.0284",
           intensities="0.4,0.6,1", smiles="CC(=O)O")


@pytest.fixture
def tiny_model(monkeypatch):
    model = UniMS2(UniMS2Config(
        dim=64, trunk_layers=1, trunk_heads=4, spec_dim=64, spec_layers=1, spec_heads=4,
        frag_dim=64, frag_layers=1, frag_heads=4, retrieval_proj_dim=32, vocab_size=8,
        use_subform=True, use_ar_decoder=True, use_spec_fp_lora=True,
    )).eval()

    def draws(*args, **kwargs):
        return torch.tensor([[2, 4, 3], [2, 7, 3]]), torch.tensor([-1., -2.])

    monkeypatch.setattr(model.ar_head, "generate_formula_exact", draws)
    return model


def test_known_formula_inference_is_target_blind_and_encodes_once(tiny_model):
    mb._audit_formulas([ROW])
    with pytest.raises(AssertionError):
        mb._audit_formulas([dict(ROW, formula="C2H6O")])
    query, = mb._inference_rows([ROW])
    assert "smiles" not in query and "inchikey" not in query
    with patch.object(tiny_model, "encode_spectrum", wraps=tiny_model.encode_spectrum) as enc, \
         patch.object(mb, "annotate_peaks_subformula", wraps=mb.annotate_peaks_subformula) as ann:
        panel = mb._generate_and_score_queries(
            tiny_model, Tokenizer(), [query], torch.device("cpu"), None, None, None, 1., 0.,
            total_draws=2, shortlist_k=1,
        )
    assert ann.call_count == 1
    assert [c.kwargs["for_fp"] for c in enc.call_args_list] == [False, True]
    for call in enc.call_args_list:
        np.testing.assert_array_equal(call.kwargs["formula_vec"][0].numpy(), formula_to_vector(ROW["formula"])[0])
    assert "trues" not in panel
    first, second = panel["cand_tables"][0]
    assert first["in_shortlist"] and not second["in_shortlist"]
    for key in (*mb._VERIFIER_FEATURES, "fp_cos", "fp_bce", "fp_tani", "norm_logp", "view_hits", "is_beam"):
        assert np.isfinite(first[key])


def test_nonprecursor_intensity_diagnostics():
    features = _peak_intensity_features(
        np.array([20.01, 30., 60.]), np.array([3., 1., 10.]),
        np.array([20., 24., 28., 60.]), np.array([50., 46., 4., 90.]), 60.,
    )
    assert features == pytest.approx(dict(explained_exp_int=.50, unexplained_exp_int=.46, missing_pred_int=.25))


@pytest.mark.parametrize("suffix", [".pkl", ".pt"])
def test_cli_export_roundtrip_and_ablations(tiny_model, tmp_path, monkeypatch, suffix):
    ckpt, out, archive = tmp_path / "fixture", tmp_path / "metrics.json", tmp_path / ("candidates" + suffix)
    ckpt.write_bytes(b"CPU fixture")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(mb, "_load_unified_ar_model", lambda *a: tiny_model)
    monkeypatch.setattr(mb.SafeBPETokenizer, "load", lambda *a: Tokenizer())
    monkeypatch.setattr(mb, "compute_vocab_paren_tables", lambda tok: (np.zeros(8), np.zeros(8)))
    monkeypatch.setattr(mb, "compute_vocab_ring_tables", lambda tok: {})
    monkeypatch.setattr(mb, "load_massspecgym_tsv", lambda path: [ROW])
    monkeypatch.setattr(mb, "_fit_train_active_bit_rule", lambda rows: (1., 0.))
    monkeypatch.setattr(sys, "argv", [
        "eval_ar_multiband", "--ckpt", str(ckpt), "--eval-fold", "test", "--all-spectra",
        "--max-confirm-mols", "0", "--val-tune-mols", "0", "--draws", "2", "--gpus", "1",
        "--shortlist-k", "1", "--ring-track", "--dense-bands", "--frozen-weights", "0.4,0.5,0.6,0.7,1.2",
        "--out", str(out), "--save-candidates", str(archive),
    ])
    mb.main()
    report = json.loads(out.read_text())
    digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    assert report["ckpt_sha256"] == digest and report["ckpt_sha256_16"] == digest[:16]
    assert report["gen_sec"] > 0 and report["post_eval_sec"] > 0
    arms = report["confirm_3k_ablation"]
    for i, key in enumerate(("full_minus_maxsim", "full_minus_sim", "full_minus_fp")):
        weights = arms["5_full_unified_5signal"]["weights"].copy()
        weights[i] = 0
        assert arms[key]["weights"] == weights
    with gzip.open(archive, "rb") as f:
        payload = torch.load(f, weights_only=True) if suffix == ".pt" else pickle.load(f)
    assert payload["schema_version"] == 1 and payload["ckpt_sha256"] == digest
    q, = payload["queries"]
    for k in ("identifier", "fold", "formula", "adduct", "collision_energy"):
        assert q[k] == ROW[k]
    assert q["true_smiles"] == ROW["smiles"] and q["true_ik14"] == inchikey14(ROW["smiles"])
    assert q["instrument"] == "Orbitrap" and q["precursor_mz"] == 61.0284
    assert q["top10_smiles"] == ["CC(=O)O", "COC=O"] + [None] * 8
    assert q["candidates"][0]["full_score"] == 0.0
    assert q["candidates"][1]["full_score"] is None
    assert all(key in q["candidates"][0] for key in mb._VERIFIER_FEATURES)


@pytest.mark.parametrize("use_lora", [False, True])
def test_unknown_formula_reuses_blind_encoding_across_hypotheses(tiny_model, use_lora):
    tiny_model.cfg.use_spec_fp_lora = use_lora
    hyps = [(formula_to_vector(f)[0], 1.) for f in ("C2H4O2", "C3H8O")]
    with patch.object(tiny_model, "encode_spectrum", wraps=tiny_model.encode_spectrum) as enc, \
         patch.object(mb, "predict_mass_constrained_formulas", return_value=hyps), \
         patch.object(mb, "annotate_peaks_subformula", side_effect=AssertionError):
        panel = mb.generate_and_score_panel(
            tiny_model, Tokenizer(), [ROW], torch.device("cpu"), None, None, None, 1., 0.,
            total_draws=4, known_formula=False, shortlist_k=1,
        )
    assert enc.call_count == 1 + int(use_lora)
    assert all("formula_vec" not in c.kwargs for c in enc.call_args_list)
    assert panel["trues"] == [ROW["smiles"]] and panel["raw_valid_cnts"] == [4]
    assert panel["unk_form_recall"] == 1.


def test_raw_hit_beyond_fixed_slots_and_partial_mces_cache():
    preds = [["C" * i for i in range(1, 13)]]
    truth = preds[0][-1]
    keys = [list(map(inchikey14, preds[0]))]
    cache = {(truth, "C"): 3.5}
    with patch.object(ev, "compute_mces", return_value=2.) as solver:
        result = ev.evaluate_denovo_predictions(
            [truth], preds, ranked_pred_iks=keys, true_iks=[inchikey14(truth)], ks=(1, 2, 10),
            compute_mces_flag=True, mces_ks=(1, 2), mces_pair_cache=cache,
        )
    solver.assert_called_once_with(truth, "CC")
    assert result["raw_hit_any"] == 1 and result["mean_unique_valid"] == 12
    assert result["top10_acc"] == 0 and truth not in ev.materialize_fixed_slots(preds[0], keys[0])
    assert result["top1_mces"] == 3.5 and result["top2_mces"] == 2.
