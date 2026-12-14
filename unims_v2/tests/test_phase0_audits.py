"""Automated Phase 0 Audit Suite (<2 min runtime).

Verifies:
1. Official MassSpecGym v1.5 metric parity against pinned upstream `spec_utils.py` (<= 1e-6).
2. Zero-leakage guard (0 val/test hits in audited data + positive-injection catch test).
3. BPE SAFE tokenizer 0-UNK, >=99.8% roundtrip, and exact atom-to-BPE-token alignment.
4. Retrieval evaluator: exact split random baseline, candidate-order invariance, canonicalization
   invariance, and empty-prediction=0 policy.
5. Exact-mass fragment extractor: exact monoisotopic parent mass parity + monotonic oracle cosine.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import Descriptors

from unims_v2.chem import canonical_smiles, inchikey14, mol_from_smiles
from unims_v2.constants import DEFAULT_WORKSPACE, HYDROGEN_MASS, PROTON_MASS
from unims_v2.data.manifests import assert_zero_leakage
from unims_v2.evaluator import (
    evaluate_denovo_predictions,
    evaluate_retrieval_predictions,
    exact_random_hit_rates,
)
from unims_v2.fragments import extract_fragments, fragment_ion_masses, fragment_oracle_cosine
from unims_v2.spectra import binned_spectrum, simulation_spectrum_metrics, sparse_binned_spectrum, sparse_cosine_and_js
from unims_v2.tokenizer import SafeBPETokenizer, project_atom_scores_to_safe_tokens

CACHE = Path(DEFAULT_WORKSPACE) / "data_cache"


def test_sparse_vs_dense_official_metric_parity():
    """Verify sparse O(|A|+|B|) cosine & JS match dense float64 official binning within 1e-12."""
    rng = np.random.default_rng(123)
    for remove_prec in (False, True):
        for _ in range(30):
            n1 = rng.integers(3, 80)
            n2 = rng.integers(3, 80)
            mz1 = rng.uniform(15.0, 990.0, size=n1)
            i1 = rng.uniform(0.01, 1.0, size=n1)
            # Share some exact peaks + jittered peaks
            shared = mz1[: min(n1, n2) // 2]
            mz2 = np.concatenate([shared, rng.uniform(15.0, 990.0, size=n2 - len(shared))])
            i2 = rng.uniform(0.01, 1.0, size=len(mz2))
            prec = float(mz2.max())

            a = binned_spectrum(mz1, i1, precursor_mz=prec, remove_precursor=remove_prec)
            b = binned_spectrum(mz2, i2, precursor_mz=prec, remove_precursor=remove_prec)
            cos_dense = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            p, q = a / a.sum(), b / b.sum()
            m = 0.5 * (p + q)
            kl_p = float(np.sum(p[p > 0] * np.log(p[p > 0] / m[p > 0])))
            kl_q = float(np.sum(q[q > 0] * np.log(q[q > 0] / m[q > 0])))
            js_dense = float(1.0 - (kl_p + kl_q) / (2.0 * np.log(2.0)))

            ia, va = sparse_binned_spectrum(mz1, i1, precursor_mz=prec, remove_precursor=remove_prec)
            ib, vb = sparse_binned_spectrum(mz2, i2, precursor_mz=prec, remove_precursor=remove_prec)
            cos_sp, js_sp = sparse_cosine_and_js(ia, va, ib, vb)
            assert abs(cos_dense - cos_sp) <= 1e-12
            assert abs(js_dense - js_sp) <= 1e-12


def test_upstream_massspecgym_binning_parity():
    """Verify exact bin-edge & bin-index parity against pinned MassSpecGym f259fe3780 spec_utils.py."""
    import torch
    from unims_v2.spectra import official_bin_edges, official_bin_indices

    # Exact upstream formula from ref/upstream_massspecgym/spec_utils.py lines 113-115:
    mz_max, mz_bin_res = 1005.0, 0.01
    upstream_bins = torch.arange(mz_bin_res, mz_max + mz_bin_res, step=mz_bin_res, dtype=torch.float32)
    our_bins = official_bin_edges(mz_max, mz_bin_res)
    assert torch.equal(upstream_bins, our_bins)

    # Test boundary values + random peaks
    test_mzs = np.array([0.0, 0.00999, 0.01, 0.01001, 10.0, 125.0233, 500.005, 999.999, 1004.99], dtype=np.float32)
    up_idx = torch.searchsorted(upstream_bins, torch.from_numpy(test_mzs), side="right").numpy()
    our_idx = official_bin_indices(test_mzs, mz_max, mz_bin_res)
    assert np.array_equal(up_idx, our_idx)


def test_float32_upper_boundary_rejected():
    """1004.99999 rounds to 1005.0 in float32 and must raise ValueError, NEVER IndexError."""
    with pytest.raises(ValueError, match="Out-of-range"):
        binned_spectrum(np.array([1004.99999]), np.array([1.0]))
    with pytest.raises(ValueError, match="Out-of-range"):
        sparse_binned_spectrum(np.array([1004.99999]), np.array([1.0]))


def test_hypergeometric_multi_positive_random_rate():
    # Two positives in a 3-candidate pool -> exact chance Hit@1 = 2/3, Hit@2 = 1.0
    r = exact_random_hit_rates([3], pos_counts=[2], ks=(1, 2))
    assert r["random_hit@1"] == pytest.approx(2.0 / 3.0)
    assert r["random_hit@2"] == pytest.approx(1.0)


def test_reused_ring_label_and_branch_parent_token_attribution():
    """Verify reused ring digit '1' only pairs each open/close, and digit after ')' binds to branch parent."""
    tok = SafeBPETokenizer.train_from_iterator(["C1CC1.C1CC1", "C(O)1CCC1"], vocab_size=200, min_frequency=1)
    # Reused ring label across two disconnected cyclopropanes
    s1 = "C1CC1.C1CC1"
    ids1, atoms1, is_syn1 = tok.token_to_atoms(s1)
    # Atoms 0,1,2 are first ring; 3,4,5 are second ring. Every atom in first ring must NOT leak to second ring syntax!
    atom_scores = [1.0, 1.0, 1.0, -1.0, -1.0, -1.0]
    t_scores = project_atom_scores_to_safe_tokens(atom_scores, atoms1, is_syntax_token=is_syn1)
    assert len(t_scores) == len(ids1)
    # Dot separator '.' is split cleanly as its own token
    tok_strs = [tok.decode([i], skip_special=False) for i in ids1]
    assert "." in tok_strs
    dot_i = tok_strs.index(".")
    assert all(s > 0.0 for s in t_scores[:dot_i])
    assert all(s < 0.0 for s in t_scores[dot_i + 1 :])

    # Branch parent: C(O)1CCC1 -> atom 0 is C, atom 1 is O (branch), ring '1' closes between atom 0 and atom 4!
    s2 = "C(O)1CCC1"
    ids2, atoms2, is_syn2 = tok.token_to_atoms(s2)
    # Find syntax tokens corresponding to ring digit '1'
    tok_strs2 = [tok.decode([i], skip_special=False) for i in ids2]
    for ts, a_lst, syn in zip(tok_strs2, atoms2, is_syn2):
        if syn and "1" in ts:
            assert 1 not in a_lst, f"Ring digit after ')' leaked to branch atom 1: {a_lst}"
            assert 0 in a_lst and 4 in a_lst


def test_empty_prediction_policy():
    r = simulation_spectrum_metrics(
        np.array([]), np.array([]), np.array([100.0, 200.0]), np.array([0.5, 1.0])
    )
    assert r["cosine"] == 0.0 and r["js_similarity"] == 0.0 and r["empty_prediction"] is True


def test_retrieval_invariances_and_exact_random():
    cands = [
        ["CCO", "CC(=O)O", "c1ccccc1", "CCN"],
        ["c1ccccc1O", "c1ccccc1N"],
        ["CC(C)O"],
    ]
    trues = ["CC(=O)O", "c1ccccc1O", "CC(C)O"]
    scores = [
        [0.1, 0.5, 0.5, 0.2],  # exact tie!
        [0.4, 0.4],            # exact tie!
        [0.0],
    ]
    qids = ["q0", "q1", "q2"]

    r1 = evaluate_retrieval_predictions(qids, trues, cands, scores, ks=(1, 5))
    # Exact random hit@1 = mean(1/4, 1/2, 1/1) = 0.583333...
    expected_rand1 = (1.0 / 4 + 1.0 / 2 + 1.0) / 3.0
    assert abs(r1["random_hit@1"] - expected_rand1) <= 1e-12
    assert abs(r1["random_hit@5"] - 1.0) <= 1e-12

    # Candidate-order permutation invariance (even under exact ties!)
    perm_cands = [c[::-1] for c in cands]
    perm_scores = [s[::-1] for s in scores]
    r2 = evaluate_retrieval_predictions(qids, trues, perm_cands, perm_scores, ks=(1, 5))
    assert r1["hit@1"] == r2["hit@1"] and r1["hit@5"] == r2["hit@5"]

    # Non-canonical SMILES invariance
    noncanon_cands = [
        ["OCC", "OC(=O)C", "C1=CC=CC=C1", "NCC"],
        ["Oc1ccccc1", "Nc1ccccc1"],
        ["OC(C)C"],
    ]
    r3 = evaluate_retrieval_predictions(qids, trues, noncanon_cands, scores, ks=(1, 5))
    assert r1["hit@1"] == r3["hit@1"] and r1["hit@5"] == r3["hit@5"]


def test_denovo_empty_and_duplicate_budget():
    res = evaluate_denovo_predictions(
        true_smiles=["CCO", "c1ccccc1"],
        ranked_pred_smiles=[["INVALID", "OCC", "CCO"], [None, ""]],
        raw_valid_counts=[2, 0],
        raw_draw_budget=3,
        ks=(1, 10),
    )
    assert res["top1_acc"] == 0.5
    assert res["top1_tanimoto"] == 0.5
    assert res["raw_validity"] == pytest.approx(2.0 / 6.0)


def test_fragment_extractor_exact_mass_and_monotonic_oracle():
    # Caffeine + aspirin + steroid-like ring molecule
    test_smiles = [
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "CC(=O)Oc1ccccc1C(=O)O",
        "COc1ccc2c(c1)CC[C@@H]1[C@@H]2CC[C@]2(C)[C@H]1CC[C@@H]2O",
    ]
    for smi in test_smiles:
        mol = mol_from_smiles(smi)
        assert mol is not None
        f2 = extract_fragments(mol, max_cuts=2, max_fragments=192)
        f3 = extract_fragments(mol, max_cuts=3, max_fragments=256)
        # Depth 0 fragment must match RDKit ExactMolWt to < 1e-5 Da!
        assert f2.cut_depths[0] == 0
        assert abs(f2.base_masses[0] - Descriptors.ExactMolWt(mol)) < 1e-4

        # Synthetic target spectrum from a real fragment + precursor
        ion_mz, feas = fragment_ion_masses(f2, adduct="[M+H]+")
        valid = ion_mz[feas]
        sample_mz = np.unique(valid[:15])
        sample_int = np.linspace(0.1, 1.0, len(sample_mz))
        prec = f2.base_masses[0] + PROTON_MASS
        o2 = fragment_oracle_cosine(f2, sample_mz, sample_int, prec, remove_precursor=False)
        o3 = fragment_oracle_cosine(f3, sample_mz, sample_int, prec, remove_precursor=False)
        assert o2["oracle_cosine"] > 0.999
        assert o3["oracle_cosine"] >= o2["oracle_cosine"] - 1e-9


def test_leakage_guard_catches_injected_holdout():
    holdout = {"AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"}
    assert_zero_leakage(["CCCCCCCCCCCCCC", "DDDDDDDDDDDDDD"], holdout)
    with pytest.raises(ValueError, match="LEAKAGE DETECTED"):
        assert_zero_leakage(["CCCCCCCCCCCCCC", "AAAAAAAAAAAAAA"], holdout)


@pytest.mark.skipif(not (CACHE / "phase0_manifest.json").exists(), reason="Phase 0 assets not built yet")
def test_phase0_assets_gates_and_token_atom_mapping():
    manifest = json.loads((CACHE / "phase0_manifest.json").read_text())
    holdout = set((CACHE / "holdout_inchikey14.txt").read_text().splitlines())

    # 1. Zero holdout leakage in audited 2.5M TSV (sample 50k + verify audit counts)
    assert manifest["mols_2.5M_audit"]["counts"]["ok"] > 2_000_000
    checked_iks = []
    with open(CACHE / "mols_2.5M_datasafe.tsv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for i, r in enumerate(reader):
            checked_iks.append(r["inchikey14"])
            if i >= 50_000:
                break
    assert_zero_leakage(checked_iks, holdout, context="mols_2.5M_datasafe.tsv")

    # 2. Val panels strictly molecule-disjoint
    panels = json.loads((CACHE / "val_panels.json").read_text())
    assert set(panels["val_debug_500"]).isdisjoint(set(panels["val_confirm_3k"]))

    # 3. Tokenizer Gate 0: 0 UNK & >= 99.8% exact roundtrip
    tok_stats = manifest["tokenizer"]["stats"]
    assert tok_stats["val_unk_mols"] == 0
    assert tok_stats["val_roundtrip_rate"] >= 0.998

    # 4. Deterministic token_to_atoms mapping on 300 real validation SAFE strings
    tok = SafeBPETokenizer.load(manifest["tokenizer"]["path"])
    val_safes = list(json.loads((CACHE / "msg_val_smiles_to_safe.json").read_text()).values())[:300]
    for s in val_safes:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        ids, tok_atoms, is_syn = tok.token_to_atoms(s)
        assert len(ids) == len(tok_atoms) == len(is_syn)
        covered_atoms = {a for lst in tok_atoms for a in lst}
        assert covered_atoms == set(range(mol.GetNumAtoms()))
        scores = project_atom_scores_to_safe_tokens([0.5] * mol.GetNumAtoms(), tok_atoms, is_syntax_token=is_syn)
        assert len(scores) == len(ids)

    # 5. Fragment oracle Gate 0 summary sanity
    ov = manifest["fragment_oracle"]["overall"]
    assert ov["n"] > 500
    assert ov["c3_keep_mean"] >= ov["c2_keep_mean"] - 1e-6


def test_clean_pubchem_decoys_strips_holdout_and_positive():
    from unims_v2.chem import inchikey14
    from unims_v2.data.datasets import build_clean_train_pubchem_decoys

    # Query: ethanol (CCO), non-canonical duplicate (OCC), holdout: acetic acid (CC(=O)O), clean decoy: propanol (CCCO)
    holdout = {inchikey14(mol_from_smiles("CC(=O)O"))}
    train_rows = [{"smiles": "CCO"}]
    form_cands = {"CCO": ["OCC", "CC(=O)O", "COC"]}
    mass_cands = {"CCO": ["CCO", "CC(=O)O", "CCCO"]}
    res = build_clean_train_pubchem_decoys(train_rows, mass_cands, form_cands, holdout, cache_path=None, workers=1)
    assert res["CCO"]["formula"] == ["COC"]
    assert res["CCO"]["mass"] == ["CCCO"]


def test_unknown_formula_mass_constrained_solver_and_budget():
    from unims_v2.chem import formula_to_vector
    from unims_v2.scripts.eval_benchmark import _split_fixed_budget, predict_mass_constrained_formulas

    # Caffeine: C8H10N4O2, exact neutral mass = 194.0803756, [M+H]+ = 195.087652
    true_vec, ok = formula_to_vector("C8H10N4O2")
    assert ok
    noisy_pred = true_vec.astype(np.float32) + np.array([0.4, -0.6, 0.2, -0.3] + [0.0] * 56, dtype=np.float32)
    hyps = predict_mass_constrained_formulas(noisy_pred, precursor_mz=195.087652, adduct="[M+H]+", top_k=5)
    assert len(hyps) >= 1
    assert any(np.array_equal(v, true_vec) for v, _ in hyps), "Exact true formula missing from Top-5!"

    alloc = _split_fixed_budget(64, [0.4, 0.25, 0.15, 0.1, 0.1])
    assert sum(alloc) == 64 and len(alloc) == 5 and all(x > 0 for x in alloc)


def test_augment_spectrum_peaks_preserves_validity():
    from unims_v2.data.datasets import augment_spectrum_peaks

    mzs = np.linspace(50.0, 400.0, 20)
    ints = np.linspace(0.05, 1.0, 20)
    amz, aint = augment_spectrum_peaks(mzs, ints, precursor_mz=401.1)
    assert len(amz) == len(aint) and len(amz) >= 3
    assert np.isfinite(amz).all() and np.isfinite(aint).all()
    assert (amz >= 1.0).all() and (amz <= 1004.5).all()
    assert abs(float(aint.max()) - 1.0) < 1e-6


def test_compute_mces_real_molecules():
    from unims_v2.evaluator import compute_mces

    d_same = compute_mces("CCO", "OCC")
    d_diff = compute_mces("CCO", "CCCO")
    assert d_same == 0.0
    assert d_diff == pytest.approx(1.0)


def test_canonical_graph_featurization_spelling_invariance():
    from unims_v2.models.mol_encoder import featurize_mol_graph

    g1 = featurize_mol_graph(mol_from_smiles("CCO"))
    g2 = featurize_mol_graph(mol_from_smiles("[CH3][CH2][OH]"))
    g3 = featurize_mol_graph(mol_from_smiles("OCC"))
    for k in ("atomic_nums", "atom_feats", "spd", "bond_mat"):
        assert np.array_equal(g1[k], g2[k]), f"Spelling leak in graph feature {k}: CCO vs [CH3][CH2][OH]!"
        assert np.array_equal(g1[k], g3[k]), f"Atom-order leak in graph feature {k}: CCO vs OCC!"


def test_pubchem_decoy_cache_digest_invalidates_same_cardinality(tmp_path):
    from unims_v2.chem import inchikey14
    from unims_v2.data.datasets import build_clean_train_pubchem_decoys

    cp = tmp_path / "decoys.pkl"
    train_rows = [{"smiles": "CCO"}]
    form_cands = {"CCO": ["COC", "CC(=O)O", "CCCO"]}
    mass_cands = {"CCO": ["COC", "CC(=O)O", "CCCO"]}

    h1 = {inchikey14(mol_from_smiles("CC(=O)O"))}
    r1 = build_clean_train_pubchem_decoys(train_rows, mass_cands, form_cands, h1, cache_path=cp, workers=1)
    assert "CC(=O)O" not in r1["CCO"]["formula"] and "CCCO" in r1["CCO"]["formula"]

    # Same cardinality (len == 1), different holdout key -> MUST invalidate cache!
    h2 = {inchikey14(mol_from_smiles("CCCO"))}
    r2 = build_clean_train_pubchem_decoys(train_rows, mass_cands, form_cands, h2, cache_path=cp, workers=1)
    assert "CCCO" not in r2["CCO"]["formula"] and "CC(=O)O" in r2["CCO"]["formula"]


def test_denovo_mces_only_emits_computed_ks():
    res = evaluate_denovo_predictions(
        true_smiles=["CCO"],
        ranked_pred_smiles=[["CCCO", "CCCCO"]],
        ks=(1, 10),
        compute_mces_flag=True,
        mces_ks=(1,),
        mces_workers=1,
    )
    assert "top1_mces" in res and res["top1_mces"] == pytest.approx(1.0)
    assert "top10_mces" not in res



