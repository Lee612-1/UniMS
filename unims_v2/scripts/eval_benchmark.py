"""Unified Evaluation & Closed-Loop Dual-Attributed Refinement Engine (Phase 1C -> Phase 4).

Supports:
1. Known-Formula De Novo (fixed N draws, ranked by internal MaxSim + internal Simulation Cosine).
2. Unknown-Formula De Novo (internal Top-K mass-constrained formula hypotheses, splitting a FIXED total
   draw budget across hypotheses!).
3. Controlled Mechanism Ablations for Closed-Loop Refinement (strictly matched candidate budget!):
   - `open_loop`: N independent draws ranked by dual verifier
   - `rerank_only`: same candidate pool, zero edits (separates reranking from molecular repair!)
   - `random_remask`: uniform random token remasking
   - `shuffled_atom`: shuffled atom attribution scores
   - `sim_only`: forward simulation fragment attribution only (lam=1.0)
   - `ret_only`: inverse MaxSim peak-to-atom attribution only (lam=0.0)
   - `dual`: fused normalized forward Sim + inverse MaxSim attribution (lam=0.5)
Reports BOTH raw hit@N before/after editing AND ranked Top-1/Top-10 + wall-clock timings!
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from rdkit import Chem

from unims_v2.chem import formula_to_vector, inchikey14, mol_formula, mol_from_smiles, safe_decode_to_mol
from unims_v2.constants import (
    ADDUCT_CHARGE,
    ADDUCT_MASS_SHIFT,
    ADDUCT_TO_ID,
    ADDUCT_UNK_ID,
    DEFAULT_DATA_ROOT,
    DEFAULT_WORKSPACE,
    ELEMENTS,
    ELEMENT_TO_ID,
    INSTRUMENT_TO_ID,
    INSTRUMENT_UNK_ID,
    MONOISOTOPIC_MASS,
    PROTON_MASS,
    ce_to_bin,
    normalize_instrument,
)
from unims_v2.data.manifests import load_massspecgym_tsv, save_json
from unims_v2.evaluator import evaluate_denovo_predictions
from unims_v2.fragments import N_DH, extract_fragments, fragment_ion_masses
from unims_v2.models.mdlm import extract_active_fp_tokens
from unims_v2.models.mol_encoder import collate_mol_graphs, featurize_mol_graph
from unims_v2.models.retrieval import MaxSimRetrievalHead
from unims_v2.models.simulator import compute_normalized_atom_sim_attribution
from unims_v2.models.unims import (
    UniMS2,
    UniMS2Config,
    fuse_dual_atom_attribution,
    token_scores_to_remask_probs,
)
from unims_v2.spectra import (
    official_bin_indices,
    parse_peak_csv,
    select_and_featurize_peaks,
    simulation_reference_peaks,
    sparse_cosine_and_js,
    sparse_binned_spectrum,
)
from unims_v2.tokenizer import SafeBPETokenizer, project_atom_scores_to_safe_tokens


def _peak_intensity_features(pred_mz, pred_int, exp_mz, exp_int, precursor_mz):
    """Fractions of each non-precursor TIC. Major peaks exceed 5% of that TIC."""
    def fragments(mz, intensity):
        keep = (np.abs(mz - precursor_mz) > 0.02) & (intensity > 0)
        vals = np.asarray(intensity[keep], dtype=np.float64)
        return mz[keep], vals / max(float(vals.sum()), 1e-30)

    pred, p = fragments(pred_mz, pred_int)
    exp, e = fragments(exp_mz, exp_int)
    # Mark covered intervals in sorted experimental peaks. Avoid a dense
    # fragments-by-peaks matrix and count overlapping matches only once.
    order = np.argsort(exp)
    exp, e = exp[order], e[order]
    left = np.searchsorted(exp, pred - 0.02)
    right = np.searchsorted(exp, pred + 0.02, side="right")
    delta = np.bincount(left, minlength=len(e) + 1) - np.bincount(right, minlength=len(e) + 1)
    explained = np.cumsum(delta[:-1]) > 0
    return {
        "explained_exp_int": float(e[explained].sum()),
        "unexplained_exp_int": float(e[(e > 0.05) & ~explained].sum()),
        "missing_pred_int": float(p[(p > 0.05) & (left == right)].sum()),
    }


@torch.no_grad()
def score_and_attribute_candidates(
    model: UniMS2,
    spec_proj: torch.Tensor,         # [P, D_ret] L2-normalized peak embeddings
    exp_mzs: np.ndarray,
    exp_ints: np.ndarray,
    precursor_mz: float,
    adduct: str,
    adduct_id: int,
    inst_id: int,
    ce_bin: int,
    cand_safes: Sequence[str],
    device: torch.device,
    alpha_ret: float = 0.5,
    max_cuts: Optional[int] = None,
    max_frags: Optional[int] = None,
    strict_smiles: bool = False,
    skip_attribution: bool = False,
    diagnostics: bool = False,
) -> List[Dict[str, object]]:
    """Score valid candidates with BOTH internal verifiers (MaxSim + Simulation Cosine)
    and compute per-atom normalized forward & inverse attribution scores!

    When `strict_smiles=True`, parses strictly with `Chem.MolFromSmiles` (zero SAFE repair!).
    """
    if max_cuts is None:
        max_cuts = int(getattr(model.cfg, "sim_max_cuts", 2))
    if max_frags is None:
        max_frags = int(getattr(model.cfg, "sim_max_frags", 192))
    ref_mz, ref_int = simulation_reference_peaks(exp_mzs, exp_ints)
    exp_bins, exp_vals = sparse_binned_spectrum(ref_mz, ref_int)
    if diagnostics:
        prec_bin = official_bin_indices(np.array([precursor_mz]))[0]
        exp_keep = exp_bins != prec_bin
        exp_no_prec = exp_bins[exp_keep], exp_vals[exp_keep]

    parsed = []
    for idx, s in enumerate(cand_safes):
        mol = Chem.MolFromSmiles(s) if strict_smiles else safe_decode_to_mol(s)
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        ik = inchikey14(mol)
        if ik is None:
            continue
        smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        cmol = Chem.MolFromSmiles(smi)
        if cmol is None or cmol.GetNumAtoms() == 0:
            continue
        parsed.append((idx, s, smi, ik, cmol))

    if not parsed:
        return []

    graphs = [featurize_mol_graph(x[4]) for x in parsed]
    gb = {k: v.to(device) for k, v in collate_mol_graphs(graphs).items()}
    K = len(parsed)

    # 1) Direct MaxSim Retrieval score + per-atom inverse spectral support (strictly spectrum-blind!)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        h_atom_ret, _ = model.encode_molecule(**gb)
        m_proj = model.retrieval_head.project_mol(h_atom_ret, gb["atom_mask"])  # [K, A, D]

    s_batch = spec_proj.unsqueeze(0).expand(K, -1, -1).to(device)
    s_mask = torch.ones((K, spec_proj.shape[0]), dtype=torch.bool, device=device)
    ret_scores_t, ret_atom_sup_t = MaxSimRetrievalHead.paired_maxsim_and_atom_support(
        s_batch, s_mask, m_proj, gb["atom_mask"]
    )
    ret_scores = ret_scores_t.cpu().numpy()
    ret_atom_sup = ret_atom_sup_t.cpu().numpy()

    # 2) Internal Exact-Mass Simulation score + normalized per-atom forward attribution
    # Note: if CE is unknown (CE_UNK_ID), still runs cleanly with learned <ce_unk> embedding (zero GT peeking!)
    ad_t = torch.full((K,), adduct_id, dtype=torch.long, device=device)
    in_t = torch.full((K,), inst_id, dtype=torch.long, device=device)
    ce_t = torch.full((K,), ce_bin, dtype=torch.long, device=device)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        h_atom_sim, h_glob_sim = model.encode_molecule(**gb, adduct_id=ad_t, inst_id=in_t, ce_bin=ce_t)

    frags_list = [extract_fragments(x[4], max_cuts=max_cuts, max_fragments=max_frags) for x in parsed]
    ion_list = [fragment_ion_masses(fr, adduct=adduct) for fr in frags_list]
    C_ion = 2 * N_DH if adduct == "[M+Na]+" else N_DH
    max_f = max(len(fr.cut_depths) for fr in frags_list)
    max_a = gb["atom_mask"].shape[1]

    f_masks = torch.zeros((K, max_f, max_a), dtype=torch.bool, device=device)
    f_valid = torch.zeros((K, max_f), dtype=torch.bool, device=device)
    f_depths = torch.zeros((K, max_f), dtype=torch.long, device=device)
    f_mn = torch.zeros((K, max_f), dtype=torch.float32, device=device)
    f_mf = torch.zeros((K, max_f), dtype=torch.float32, device=device)
    f_af = torch.zeros((K, max_f), dtype=torch.float32, device=device)
    f_ip = torch.zeros((K, max_f), dtype=torch.float32, device=device)
    feas_t = torch.zeros((K, max_f, C_ion), dtype=torch.bool, device=device)

    for i, (fr, (ion_mz, feas)) in enumerate(zip(frags_list, ion_list)):
        fl, al = len(fr.cut_depths), fr.n_atoms
        f_masks[i, :fl, :al] = torch.from_numpy(fr.masks).to(device)
        f_valid[i, :fl] = True
        f_depths[i, :fl] = torch.from_numpy(fr.cut_depths.astype(np.int64)).to(device)
        pm = float(fr.base_masses[0])
        f_mn[i, :fl] = torch.from_numpy((fr.base_masses / 1005.0).astype(np.float32)).to(device)
        f_mf[i, :fl] = torch.from_numpy((fr.base_masses / max(pm, 1.0)).astype(np.float32)).to(device)
        f_af[i, :fl] = torch.from_numpy((fr.atom_counts / max(al, 1)).astype(np.float32)).to(device)
        f_ip[i, 0] = 1.0
        feas_t[i, :fl, : ion_mz.shape[1]] = torch.from_numpy(feas).to(device)

    pi_chunks = []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for st_c in range(0, K, 64):
            ed_c = min(K, st_c + 64)
            pi_c = model.sim_head(
                h_atom_sim[st_c:ed_c], h_glob_sim[st_c:ed_c],
                f_masks[st_c:ed_c], f_valid[st_c:ed_c], f_depths[st_c:ed_c],
                f_mn[st_c:ed_c], f_mf[st_c:ed_c], f_af[st_c:ed_c], f_ip[st_c:ed_c],
                ad_t[st_c:ed_c], in_t[st_c:ed_c], ce_t[st_c:ed_c], feas_t[st_c:ed_c],
                atom_mask=gb["atom_mask"][st_c:ed_c],
                bond_mat=gb["bond_mat"][st_c:ed_c],
                atomic_nums=gb["atomic_nums"][st_c:ed_c],
            )
            pi_chunks.append(pi_c.cpu().numpy())
    pi_np = np.concatenate(pi_chunks, axis=0)

    results = []
    for i, (orig_idx, safe_s, smi, ik, mol) in enumerate(parsed):
        fr = frags_list[i]
        ion_mz, feas = ion_list[i]
        fl, C_cur = ion_mz.shape
        p_i = pi_np[i, :fl, :C_cur]
        keep = feas & (p_i > 1e-4)
        pred_mz, pred_int = ion_mz[keep], p_i[keep]
        bins, vals = sparse_binned_spectrum(pred_mz, pred_int)
        sim_cos, sim_js = sparse_cosine_and_js(bins, vals, exp_bins, exp_vals)
        features = {}
        if diagnostics:
            nonprec = bins != prec_bin
            cos_np, js_np = sparse_cosine_and_js(bins[nonprec], vals[nonprec], *exp_no_prec)
            features = {
                "sim_cos": sim_cos, "sim_js": sim_js,
                "sim_noprec_cos": cos_np, "sim_noprec_js": js_np,
                "maxsim_mean": float(ret_scores[i]),  # symmetric peak/atom mean
                # Fraction of real atoms supported by a peak with cosine >= 0.5.
                "maxsim_cov": float(np.mean(ret_atom_sup[i, :fr.n_atoms] >= 0.5)),
                **_peak_intensity_features(pred_mz, pred_int, ref_mz, ref_int, precursor_mz),
            }

        if skip_attribution:
            sim_attr = np.zeros(fr.n_atoms, dtype=np.float32)
            ret_attr = ret_atom_sup[i, : fr.n_atoms]
        else:
            pred_bins = np.full((fl, C_cur), -1, dtype=np.int64)
            if feas.any():
                pred_bins[feas] = official_bin_indices(ion_mz[feas]).astype(np.int64)

            sim_attr = compute_normalized_atom_sim_attribution(p_i, pred_bins, fr.masks, exp_bins, exp_vals)
            ret_attr = ret_atom_sup[i, : fr.n_atoms]
        comb = alpha_ret * float(ret_scores[i]) + (1.0 - alpha_ret) * sim_cos

        results.append(
            {
                "orig_idx": orig_idx,
                "safe": safe_s,
                "smiles": smi,
                "inchikey14": ik,
                "formula": mol_formula(mol),
                "ret_score": float(ret_scores[i]),
                "sim_cosine": sim_cos,
                **features,
                "combined_score": comb,
                "sim_atom_attr": sim_attr,
                "ret_atom_attr": ret_attr,
            }
        )
    return results


def predict_mass_constrained_formulas(
    formula_pred: np.ndarray,      # [N_ELEMENTS] soft non-negative predicted element counts
    precursor_mz: float,
    adduct: str,
    top_k: int = 5,
    ppm_tol: float = 15.0,
    min_da_tol: float = 0.01,
) -> List[Tuple[np.ndarray, float]]:
    """Exact-mass + Senior/RDBE constrained Top-K formula hypothesis solver for Unknown-Formula De Novo.

    Uses the SpectrumEncoder's soft element-count predictions to search integer counts around the
    predicted element composition matching the neutral monoisotopic mass within `max(min_da_tol, ppm_tol)`.
    Returns up to `top_k` `(formula_vec[60], score)` tuples sorted descending by score.
    """
    charge = max(abs(ADDUCT_CHARGE.get(adduct, 1)), 1)
    shift = ADDUCT_MASS_SHIFT.get(adduct, PROTON_MASS)
    target_mass = float(precursor_mz) * charge - shift
    tol = max(min_da_tol, abs(target_mass) * ppm_tol * 1e-6)

    # Organic core + top predicted heteroatoms with known exact monoisotopic masses
    core = ["C", "H", "N", "O"]
    extras = [
        e for e in ("P", "S", "F", "Cl", "Br", "I", "Si", "B")
        if e in ELEMENT_TO_ID and float(formula_pred[ELEMENT_TO_ID[e]]) >= 0.35
    ]
    # Keep at most 4 heteroatoms beyond CHNO for fast exact search
    extras.sort(key=lambda e: float(formula_pred[ELEMENT_TO_ID[e]]), reverse=True)
    extras = extras[:4]

    # Search small windows around predicted counts for extras + N + O, solve C and H directly from mass!
    # Valence table for RDBE check: RDBE = C - (H + X)/2 + N/2 + P/2 + 1 >= -0.5
    m_c = MONOISOTOPIC_MASS["C"]
    m_h = MONOISOTOPIC_MASS["H"]

    def _window(el: str, radius: int, cap: int) -> List[int]:
        mu = float(formula_pred[ELEMENT_TO_ID[el]])
        lo = max(0, int(math.floor(mu)) - radius)
        hi = min(cap, int(math.ceil(mu)) + radius)
        return list(range(lo, hi + 1))

    extra_ranges = [(e, _window(e, 1, 8)) for e in extras]
    n_range = _window("N", 2, 18)
    o_range = _window("O", 3, 24)

    # Recursive enumeration over heteroatoms (typically < 1500 combinations -> <2ms!)
    cands: List[Tuple[float, np.ndarray]] = []
    seen_keys = set()

    def _recurse(idx: int, cur_counts: Dict[str, int], cur_mass: float, cur_l1: float) -> None:
        if cur_mass > target_mass + tol:
            return
        if idx == len(extra_ranges):
            for n_n in n_range:
                m_n = cur_mass + n_n * MONOISOTOPIC_MASS["N"]
                if m_n > target_mass + tol:
                    break
                l1_n = cur_l1 + abs(n_n - float(formula_pred[ELEMENT_TO_ID["N"]]))
                for n_o in o_range:
                    m_no = m_n + n_o * MONOISOTOPIC_MASS["O"]
                    if m_no > target_mass + tol:
                        break
                    rem_mass = target_mass - m_no
                    # Solve C in small window around predicted C (or rem_mass/13.5..rem_mass/12)
                    mu_c = float(formula_pred[ELEMENT_TO_ID["C"]])
                    c_lo = max(1, int(math.floor(min(mu_c - 4, rem_mass / 14.5))))
                    c_hi = min(80, int(math.ceil(min(mu_c + 4, (rem_mass + tol) / m_c))))
                    l1_no = l1_n + abs(n_o - float(formula_pred[ELEMENT_TO_ID["O"]]))
                    for n_c in range(c_lo, c_hi + 1):
                        rem_h = rem_mass - n_c * m_c
                        if rem_h < -tol:
                            break
                        n_h = int(round(rem_h / m_h))
                        if n_h < 0 or n_h > 2 * n_c + n_n + 6:
                            continue
                        err = abs(rem_h - n_h * m_h)
                        if err > tol:
                            continue
                        n_hal = sum(cur_counts.get(h, 0) for h in ("F", "Cl", "Br", "I"))
                        n_p = cur_counts.get("P", 0)
                        rdbe = n_c - 0.5 * (n_h + n_hal) + 0.5 * (n_n + n_p) + 1.0
                        if rdbe < -0.5:
                            continue
                        # Nitrogen rule: integer RDBE (2*rdbe must be even)
                        if int(round(2.0 * rdbe)) % 2 != 0:
                            continue
                        l1_tot = l1_no + abs(n_c - mu_c) + 0.3 * abs(n_h - float(formula_pred[ELEMENT_TO_ID["H"]]))
                        score = -l1_tot - 25.0 * err
                        vec = np.zeros(len(ELEMENTS), dtype=np.int64)
                        vec[ELEMENT_TO_ID["C"]] = n_c
                        vec[ELEMENT_TO_ID["H"]] = n_h
                        vec[ELEMENT_TO_ID["N"]] = n_n
                        vec[ELEMENT_TO_ID["O"]] = n_o
                        for ek, ev in cur_counts.items():
                            if ev > 0:
                                vec[ELEMENT_TO_ID[ek]] = ev
                        key = tuple(vec.tolist())
                        if key not in seen_keys:
                            seen_keys.add(key)
                            cands.append((score, vec))
            return

        el, rng_vals = extra_ranges[idx]
        m_el = MONOISOTOPIC_MASS[el]
        mu_el = float(formula_pred[ELEMENT_TO_ID[el]])
        for v in rng_vals:
            cur_counts[el] = v
            _recurse(idx + 1, cur_counts, cur_mass + v * m_el, cur_l1 + abs(v - mu_el))
        cur_counts.pop(el, None)

    _recurse(0, {}, 0.0, 0.0)
    cands.sort(key=lambda x: x[0], reverse=True)
    return [(v, float(sc)) for sc, v in cands[:top_k]]


def _split_fixed_budget(total: int, weights: Sequence[float]) -> List[int]:
    """Deterministically split an exact integer `total` draw budget across hypotheses (sum == total)."""
    k = len(weights)
    if k == 0 or total <= 0:
        return []
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(w.sum(), 1e-12)
    raw = w * total
    counts = np.floor(raw).astype(int)
    rem = total - int(counts.sum())
    order = np.argsort(-(raw - counts))
    for i in range(rem):
        counts[order[i % k]] += 1
    return counts.tolist()


@torch.no_grad()
def run_closed_loop_denovo(
    model: UniMS2,
    tok: SafeBPETokenizer,
    val_rows: Sequence[Dict[str, str]],
    device: torch.device,
    mode: str = "dual",               # raw_unranked | open_loop | rerank_only | random_remask | shuffled_atom | sim_only | ret_only | dual
    total_draws: int = 64,
    round0_draws: int = 32,
    beam_width: int = 8,
    n_steps: Optional[int] = 32,  # None => sequential 1-token/step decoding!
    temperature: float = 0.85,
    alpha_ret: float = 0.5,
    use_live_peaks: bool = True,
    known_formula: bool = True,
    formula_priority: bool = True,
    formula_budget: bool = True,
    strict_smiles: bool = False,
    top_k_formulas: int = 5,
    fp_threshold: float = 0.25,
    compute_mces_flag: bool = False,
    max_cuts: int = 2,
    max_frags: int = 192,
    r0_cache: Optional[Dict[Tuple, Dict[str, object]]] = None,
) -> Dict[str, object]:
    """Run controlled matched-budget de novo generation + closed-loop refinement on `val_rows`.

    When `r0_cache` is shared across modes, all modes with the same `n0` reuse bit-for-bit identical
    Round-0 candidate draws & scores so refinement/reranking comparisons have zero Round-0 Monte Carlo variance.
    """
    model.eval()
    t0 = time.perf_counter()
    vocab_heavy_t = (
        torch.from_numpy(tok.compute_vocab_heavy_atom_table()).to(device)
        if formula_budget
        else None
    )

    trues: List[str] = []
    r0_ranked_all: List[List[Optional[str]]] = []
    final_ranked_all: List[List[Optional[str]]] = []
    raw_valid_cnts: List[int] = []
    raw_form_cnts: List[int] = []
    unk_form_hits = 0
    unk_form_total = 0

    def _sort_key(item: Dict[str, object], target_form: str):
        if known_formula and formula_priority and target_form:
            return (1 if item.get("formula") == target_form else 0, float(item["combined_score"]))
        return float(item["combined_score"])

    for qi, r in enumerate(val_rows):
        true_smi = r["smiles"].strip()
        true_form = (r.get("formula") or "").strip()
        trues.append(true_smi)

        mzs, ints = parse_peak_csv(r["mzs"], r["intensities"])
        prec_mz = float(r["precursor_mz"])
        adduct = (r.get("adduct") or "[M+H]+").strip()
        ad_id = ADDUCT_TO_ID.get(adduct, ADDUCT_UNK_ID)
        inorm = normalize_instrument(r.get("instrument_type"))
        in_id = INSTRUMENT_TO_ID.get(inorm, INSTRUMENT_UNK_ID) if inorm else INSTRUMENT_UNK_ID
        ce_raw = r.get("collision_energy")
        ce_v = float(ce_raw) if (ce_raw is not None and str(ce_raw).strip() not in ("", "nan", "None")) else None
        ce_id = ce_to_bin(ce_v)

        if mode in ("raw_unranked", "open_loop"):
            n0 = total_draws
            n_ref = 0
        elif mode == "rerank_only":
            n0 = round0_draws
            n_ref = 0
        else:
            n0 = round0_draws
            n_ref = max(0, total_draws - n0)

        cache_key = (bool(known_formula), bool(formula_budget), bool(strict_smiles), n0, qi)
        if r0_cache is not None and cache_key in r0_cache:
            c_ent = r0_cache[cache_key]
            sp_proj = c_ent["sp_proj"]
            peak_emb_1 = c_ent["peak_emb"]
            pmask_t = c_ent["pmask_t"]
            b_idx, b_p, b_m = c_ent["b_idx"], c_ent["b_p"], c_ent["b_m"]
            pred_len_mu = float(c_ent["pred_len_mu"])
            pred_len_sd = float(c_ent["pred_len_sd"])
            f_vec = c_ent["f_vec"]
            has_f = bool(c_ent["has_f"])
            scored0_raw = list(c_ent["scored0_raw"])
            if not known_formula:
                unk_form_total += 1
                unk_form_hits += int(c_ent["unk_form_hit"])
        else:
            pf, pmz = select_and_featurize_peaks(mzs, ints, prec_mz)
            pf_t = torch.from_numpy(pf).unsqueeze(0).to(device)
            pmz_t = torch.from_numpy(pmz).unsqueeze(0).to(device)
            pmask_t = torch.ones((1, len(pmz)), dtype=torch.bool, device=device)

            if known_formula:
                f_vec_q, ok_f_q = formula_to_vector(true_form)
                fv_enc = torch.from_numpy(f_vec_q).unsqueeze(0).to(device)
                hf_enc = torch.tensor([ok_f_q], dtype=torch.bool, device=device)
            else:
                fv_enc = None
                hf_enc = None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sp_out = model.encode_spectrum(
                    pf_t, pmz_t, pmask_t,
                    torch.tensor([ad_id], device=device),
                    torch.tensor([in_id], device=device),
                    torch.tensor([ce_id], device=device),
                    formula_vec=fv_enc,
                    has_formula=hf_enc,
                )
                sp_proj = model.retrieval_head.project_spec(sp_out["peak_emb"], pmask_t)[0]
                peak_emb_1 = sp_out["peak_emb"]
                fp_probs = torch.sigmoid(sp_out["fp_logits"].float())
                b_idx, b_p, b_m = extract_active_fp_tokens(fp_probs, threshold=fp_threshold, max_bits=192)
                pred_len_mu = float(sp_out["length_mean"].item())
                pred_len_sd = float(torch.exp(sp_out["length_log_std"]).item())

            unk_hit = 0
            if known_formula:
                f_vec, ok_f = formula_to_vector(true_form)
                has_f = ok_f
                fv0 = torch.from_numpy(f_vec).unsqueeze(0).expand(n0, -1).to(device)
                hf0 = torch.full((n0,), has_f, dtype=torch.bool, device=device)
            else:
                # Unknown-Formula De Novo: internal mass-constrained Top-K formula hypotheses,
                # strictly splitting the FIXED `n0` budget across hypotheses (sum == n0)!
                f_pred_np = sp_out["formula_pred"][0].float().cpu().numpy()
                hyps = predict_mass_constrained_formulas(f_pred_np, prec_mz, adduct, top_k=top_k_formulas)
                true_fv, ok_tf = formula_to_vector(true_form)
                unk_form_total += 1
                if ok_tf and hyps and any(np.array_equal(hv, true_fv) for hv, _ in hyps):
                    unk_hit = 1
                    unk_form_hits += 1
                if hyps:
                    hyp_w = [math.exp(0.5 * (sc - hyps[0][1])) for _, sc in hyps]
                    alloc = _split_fixed_budget(n0, hyp_w)
                    fv_list = []
                    for (hv, _), cnt in zip(hyps, alloc):
                        for _ in range(cnt):
                            fv_list.append(hv)
                    fv0 = torch.from_numpy(np.stack(fv_list, axis=0)).to(device)
                    hf0 = torch.ones((n0,), dtype=torch.bool, device=device)
                    f_vec = hyps[0][0]
                    has_f = True
                else:
                    f_vec = np.zeros(len(ELEMENTS), dtype=np.int64)
                    has_f = False
                    fv0 = torch.zeros((n0, len(ELEMENTS)), dtype=torch.long, device=device)
                    hf0 = torch.zeros((n0,), dtype=torch.bool, device=device)

            # Sample diverse lengths from predicted length distribution N(mu, sd)
            lens0 = np.clip(
                np.round(np.random.normal(pred_len_mu, max(pred_len_sd, 3.0), size=n0)),
                6, 150,
            ).astype(np.int64)
            lens0_t = torch.from_numpy(lens0).to(device)

            peak_ctx0 = peak_emb_1.expand(n0, -1, -1) if use_live_peaks else None
            peak_mask0 = pmask_t.expand(n0, -1) if use_live_peaks else None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                c_ctx0, c_mask0 = model.mdlm_head.build_condition(
                    fv0, hf0, b_idx.expand(n0, -1), b_p.expand(n0, -1), b_m.expand(n0, -1)
                )
                ids0 = model.mdlm_head.sample_confidence(
                    model.trunk, lens0_t, c_ctx0, c_mask0,
                    peak_ctx=peak_ctx0, peak_mask=peak_mask0, n_steps=n_steps, temperature=temperature,
                    formula_vec=fv0, has_formula=hf0, vocab_heavy_atoms=vocab_heavy_t,
                )

            safes0 = [tok.decode(ids0[d].tolist(), skip_special=True) for d in range(n0)]
            scored0_raw = score_and_attribute_candidates(
                model, sp_proj, mzs, ints, prec_mz, adduct, ad_id, in_id, ce_id, safes0, device,
                alpha_ret=alpha_ret, max_cuts=max_cuts, max_frags=max_frags, strict_smiles=strict_smiles,
            )
            # Preserve each draw's producing hypothesis formula vector for Unknown-Formula refinement!
            if not known_formula and len(fv0) == n0:
                fv0_np = fv0.cpu().numpy()
                hf0_np = hf0.cpu().numpy()
                for item in scored0_raw:
                    oi = int(item["orig_idx"])
                    item["hyp_fvec"] = fv0_np[oi]
                    item["hyp_has_f"] = bool(hf0_np[oi])

            if r0_cache is not None:
                r0_cache[cache_key] = {
                    "sp_proj": sp_proj,
                    "peak_emb": peak_emb_1,
                    "pmask_t": pmask_t,
                    "b_idx": b_idx,
                    "b_p": b_p,
                    "b_m": b_m,
                    "pred_len_mu": pred_len_mu,
                    "pred_len_sd": pred_len_sd,
                    "f_vec": f_vec,
                    "has_f": has_f,
                    "scored0_raw": list(scored0_raw),
                    "unk_form_hit": unk_hit,
                }

        scored0 = list(scored0_raw)
        if mode == "raw_unranked":
            # Strictly unranked generator order (isolates dual-verifier reranking gain!)
            r0_ranked_all.append([x["smiles"] for x in scored0])
            pool_scored = list(scored0)
        else:
            scored0.sort(key=lambda x: _sort_key(x, true_form), reverse=True)
            r0_ranked_all.append([x["smiles"] for x in scored0])
            pool_scored = list(scored0)

        # Round 1 targeted refinement (strictly matched total budget: if Round 0 had 0 valid, spend n_ref on fresh draws!)
        if n_ref > 0 and len(scored0) == 0:
            lens_fb = np.clip(np.round(np.random.normal(pred_len_mu, max(pred_len_sd, 3.0), size=n_ref)), 6, 150).astype(np.int64)
            fv_fb = torch.from_numpy(f_vec).unsqueeze(0).expand(n_ref, -1).to(device)
            hf_fb = torch.full((n_ref,), has_f, dtype=torch.bool, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                c_ctx_fb, c_mask_fb = model.mdlm_head.build_condition(
                    fv_fb, hf_fb, b_idx.expand(n_ref, -1), b_p.expand(n_ref, -1), b_m.expand(n_ref, -1)
                )
                ids_fb = model.mdlm_head.sample_confidence(
                    model.trunk, torch.from_numpy(lens_fb).to(device), c_ctx_fb, c_mask_fb,
                    peak_ctx=(peak_emb_1.expand(n_ref, -1, -1) if use_live_peaks else None),
                    peak_mask=(pmask_t.expand(n_ref, -1) if use_live_peaks else None),
                    n_steps=n_steps, temperature=temperature,
                    formula_vec=fv_fb, has_formula=hf_fb, vocab_heavy_atoms=vocab_heavy_t,
                )
            safes_fb = [tok.decode(ids_fb[d].tolist(), skip_special=True) for d in range(n_ref)]
            pool_scored.extend(
                score_and_attribute_candidates(
                    model, sp_proj, mzs, ints, prec_mz, adduct, ad_id, in_id, ce_id, safes_fb, device,
                    alpha_ret=alpha_ret, max_cuts=max_cuts, max_frags=max_frags, strict_smiles=strict_smiles,
                )
            )
        elif n_ref > 0 and len(scored0) > 0:
            # Deduplicate beams by inchikey14
            beams = []
            seen_ik = set()
            for item in scored0:
                if item["inchikey14"] not in seen_ik:
                    beams.append(item)
                    seen_ik.add(item["inchikey14"])
                if len(beams) >= beam_width:
                    break

            per_beam = [n_ref // len(beams) + (1 if bi < (n_ref % len(beams)) else 0) for bi in range(len(beams))]
            init_seqs = []
            remasks = []
            beam_fvecs = []
            beam_has_f = []
            for beam, count in zip(beams, per_beam):
                if count <= 0:
                    continue
                if known_formula:
                    b_fv, b_hf = f_vec, has_f
                elif "hyp_fvec" in beam:
                    b_fv, b_hf = beam["hyp_fvec"], bool(beam["hyp_has_f"])
                else:
                    b_fv, b_ok = formula_to_vector(beam.get("formula"))
                    b_hf = bool(b_ok)
                # CRITICAL ATOM-INDEX ALIGNMENT FIX:
                # `sim_atom_attr` and `ret_atom_attr` are indexed by canonical `cmol` (`beam["smiles"]`)!
                # When editing Canonical 2D SMILES (`strict_smiles=True`), tokenize `beam["smiles"]` directly
                # so every BPE token maps 1-to-1 to the EXACT canonical atom indices!
                edit_str = beam["smiles"] if strict_smiles else beam["safe"]
                c_ids, tok_atoms, is_syntax = tok.token_to_atoms(edit_str)
                n_toks = len(c_ids)
                if n_toks == 0:
                    continue
                # Exact matched per-beam edit count across ALL refinement controls (eliminates edit-count confounder!)
                k_edit = max(1, min(n_toks, int(round(0.28 * n_toks))))

                if mode == "random_remask":
                    w_probs = np.ones(n_toks, dtype=np.float64) / float(n_toks)
                else:
                    if mode == "sim_only":
                        a_sc = beam["sim_atom_attr"]
                    elif mode == "ret_only":
                        a_sc = fuse_dual_atom_attribution(beam["sim_atom_attr"], beam["ret_atom_attr"], lam=0.0)
                    elif mode == "shuffled_atom":
                        a_sc = fuse_dual_atom_attribution(beam["sim_atom_attr"], beam["ret_atom_attr"], lam=0.5).copy()
                        np.random.shuffle(a_sc)
                    elif mode == "dual":
                        a_sc = fuse_dual_atom_attribution(beam["sim_atom_attr"], beam["ret_atom_attr"], lam=0.5)
                    else:
                        raise ValueError(f"Unknown refinement mode: {mode!r}")
                    t_sc = np.array(
                        project_atom_scores_to_safe_tokens(a_sc, tok_atoms, is_syntax_token=is_syntax),
                        dtype=np.float32,
                    )
                    raw_w = token_scores_to_remask_probs(t_sc, base_rate=0.28).astype(np.float64)
                    w_sum = float(raw_w.sum())
                    w_probs = (raw_w / w_sum) if w_sum > 1e-12 else (np.ones(n_toks, dtype=np.float64) / float(n_toks))

                full_seq = [tok.bos_id] + c_ids + [tok.eos_id]
                for _ in range(count):
                    chosen_idx = np.random.choice(n_toks, size=k_edit, replace=False, p=w_probs)
                    rm = [False] * (n_toks + 2)
                    for ci in chosen_idx.tolist():
                        rm[1 + ci] = True
                    init_seqs.append(full_seq)
                    remasks.append(rm)
                    beam_fvecs.append(b_fv)
                    beam_has_f.append(b_hf)

            if init_seqs:
                nr = len(init_seqs)
                max_l = max(len(s) for s in init_seqs)
                init_t = torch.full((nr, max_l), tok.pad_id, dtype=torch.long, device=device)
                rm_t = torch.zeros((nr, max_l), dtype=torch.bool, device=device)
                lens_r = torch.zeros(nr, dtype=torch.long, device=device)
                for i, (sq, rm) in enumerate(zip(init_seqs, remasks)):
                    init_t[i, : len(sq)] = torch.tensor(sq, dtype=torch.long, device=device)
                    rm_t[i, : len(rm)] = torch.tensor(rm, dtype=torch.bool, device=device)
                    lens_r[i] = len(sq) - 2

                fvr = torch.from_numpy(np.stack(beam_fvecs, axis=0)).to(device)
                hfr = torch.tensor(beam_has_f, dtype=torch.bool, device=device)
                peak_ctxr = peak_emb_1.expand(nr, -1, -1) if use_live_peaks else None
                peak_maskr = pmask_t.expand(nr, -1) if use_live_peaks else None

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    c_ctxr, c_maskr = model.mdlm_head.build_condition(
                        fvr, hfr, b_idx.expand(nr, -1), b_p.expand(nr, -1), b_m.expand(nr, -1)
                    )
                    edit_steps = None if n_steps is None else max(8, n_steps // 2)
                    ids_r = model.mdlm_head.sample_confidence(
                        model.trunk, lens_r, c_ctxr, c_maskr,
                        peak_ctx=peak_ctxr, peak_mask=peak_maskr,
                        n_steps=edit_steps, temperature=temperature,
                        init_tokens=init_t, remask=rm_t,
                        formula_vec=fvr, has_formula=hfr, vocab_heavy_atoms=vocab_heavy_t,
                    )
                safes_r = [tok.decode(ids_r[d].tolist(), skip_special=True) for d in range(nr)]
                scored_r = score_and_attribute_candidates(
                    model, sp_proj, mzs, ints, prec_mz, adduct, ad_id, in_id, ce_id, safes_r, device,
                    alpha_ret=alpha_ret, max_cuts=max_cuts, max_frags=max_frags, strict_smiles=strict_smiles,
                )
                pool_scored.extend(scored_r)

        if mode != "raw_unranked":
            pool_scored.sort(key=lambda x: _sort_key(x, true_form), reverse=True)
        final_ranked_all.append([x["smiles"] for x in pool_scored])
        raw_valid_cnts.append(len(pool_scored))
        raw_form_cnts.append(sum(1 for x in pool_scored if x["formula"] == true_form))

    dt = time.perf_counter() - t0
    res_r0 = evaluate_denovo_predictions(trues, r0_ranked_all, ks=(1, 10), compute_mces_flag=False)
    eff_budget = round0_draws if mode == "rerank_only" else total_draws
    res_final = evaluate_denovo_predictions(
        trues, final_ranked_all,
        raw_valid_counts=raw_valid_cnts,
        raw_formula_match_counts=raw_form_cnts,
        raw_draw_budget=eff_budget,
        ks=(1, 10),
        compute_mces_flag=compute_mces_flag,
    )
    out_d: Dict[str, object] = {
        "mode": mode,
        "total_draws": eff_budget,
        "round0_metrics": res_r0,
        "final_metrics": res_final,
        "elapsed_sec": dt,
        "sec_per_query": dt / max(len(trues), 1),
    }
    if not known_formula and unk_form_total > 0:
        out_d["unknown_formula_top_k_recall"] = float(unk_form_hits) / float(unk_form_total)
        out_d["top_k_formulas"] = int(top_k_formulas)
    return out_d


def main() -> None:
    ap = argparse.ArgumentParser(description="UniMS 2.0 Controlled De Novo & Closed-Loop Refinement Benchmark")
    ap.add_argument("--ckpt", type=str, required=True, help="Unified UniMS2 checkpoint path")
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--panel", type=str, default="val_debug_500", choices=("val_debug_500", "val_confirm_3k"))
    ap.add_argument("--max-queries", type=int, default=0, help="0 = all queries in panel")
    ap.add_argument(
        "--modes",
        nargs="+",
        default=["raw_unranked", "open_loop", "rerank_only", "random_remask", "shuffled_atom", "sim_only", "ret_only", "dual"],
    )
    ap.add_argument("--no-formula-priority", action="store_true", default=False)
    ap.add_argument("--no-formula-budget", action="store_true", default=False, help="Ablation: disable exact heavy-atom budget-constrained MDLM decoding")
    ap.add_argument("--no-stratified-mols", action="store_true", default=False, help="Disable round-robin distinct-molecule selection when --max-queries > 0")
    ap.add_argument("--total-draws", type=int, default=64)
    ap.add_argument("--round0-draws", type=int, default=32)
    ap.add_argument("--beam-width", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=32, help="0 => sequential 1-token/step decoding (n_steps=None)")
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--alpha-ret", type=float, default=0.5)
    ap.add_argument("--fp-threshold", type=float, default=0.25)
    ap.add_argument("--unknown-formula", action="store_true", default=False)
    ap.add_argument("--top-k-formulas", type=int, default=5)
    ap.add_argument("--no-live-peaks", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ws = Path(args.workspace)
    cache_dir = ws / "data_cache"

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    rep_mode = ck.get("repr", "safe")
    tok = SafeBPETokenizer.load(cache_dir / ("smiles_bpe_2048.json" if rep_mode == "smiles" else "safe_bpe_2048.json"))

    rows = load_massspecgym_tsv(Path(args.data_root) / "msgym" / "MassSpecGym1.5.tsv")
    panels = json.loads((cache_dir / "val_panels.json").read_text())
    panel_ids = set(panels[args.panel])
    val_rows = [r for r in rows if r["fold"].strip() == "val" and r["identifier"].strip() in panel_ids]
    if args.max_queries > 0:
        if not args.no_stratified_mols:
            # Deterministic round-robin across unique 14-char InChIKeys so --max-queries evaluates
            # equally weighted distinct molecules across the panel!
            from collections import defaultdict
            by_ik = defaultdict(list)
            for r in val_rows:
                ik = inchikey14(r["smiles"].strip()) or r["smiles"].strip()
                by_ik[ik].append(r)
            keys = sorted(by_ik.keys())
            picked: List[Dict[str, str]] = []
            round_i = 0
            while len(picked) < args.max_queries:
                added = False
                for k in keys:
                    if round_i < len(by_ik[k]):
                        picked.append(by_ik[k][round_i])
                        added = True
                        if len(picked) >= args.max_queries:
                            break
                if not added:
                    break
                round_i += 1
            val_rows = picked
        else:
            val_rows = val_rows[: args.max_queries]

    cfg = UniMS2Config(**ck["cfg"])
    model = UniMS2(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    use_live = (not args.no_live_peaks) and bool(cfg.use_live_peaks)

    strict_smiles = (rep_mode == "smiles")
    n_uniq_mols = len({inchikey14(r["smiles"].strip()) or r["smiles"].strip() for r in val_rows})
    print(
        f"[EvalBench] ckpt={args.ckpt} | repr={rep_mode} (strict_smiles={strict_smiles}) | panel={args.panel} (n={len(val_rows)}, unique_iks={n_uniq_mols}) | "
        f"known_formula={not args.unknown_formula} | formula_budget={not args.no_formula_budget} | live_peaks={use_live} | draws={args.total_draws}"
    )

    all_results: Dict[str, object] = {"args": vars(args), "repr": rep_mode, "strict_smiles": strict_smiles, "n_queries": len(val_rows), "n_unique_iks": n_uniq_mols, "modes": {}}
    shared_r0_cache: Dict[Tuple, Dict[str, object]] = {}
    for mode in args.modes:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        res = run_closed_loop_denovo(
            model, tok, val_rows, device,
            mode=mode,
            total_draws=args.total_draws,
            round0_draws=args.round0_draws,
            beam_width=args.beam_width,
            n_steps=(None if args.n_steps <= 0 else args.n_steps),
            temperature=args.temperature,
            alpha_ret=args.alpha_ret,
            use_live_peaks=use_live,
            known_formula=(not args.unknown_formula),
            formula_priority=(not args.no_formula_priority),
            formula_budget=(not args.no_formula_budget),
            strict_smiles=strict_smiles,
            top_k_formulas=args.top_k_formulas,
            fp_threshold=args.fp_threshold,
            compute_mces_flag=True,
            r0_cache=shared_r0_cache,
        )
        all_results["modes"][mode] = res
        fm = res["final_metrics"]
        r0 = res["round0_metrics"]
        unk_str = (
            f" Top{args.top_k_formulas}FormRec={100*res['unknown_formula_top_k_recall']:.1f}%"
            if "unknown_formula_top_k_recall" in res else ""
        )
        print(
            f"  mode={mode:14s} | R0 Top1={100*r0['top1_acc']:.2f}% RawHit={100*r0['raw_hit_any']:.2f}% | "
            f"Final Top1={100*fm['top1_acc']:.2f}% Top10={100*fm['top10_acc']:.2f}% "
            f"RawHit={100*fm['raw_hit_any']:.2f}% Form={100*fm['raw_formula_match']:.1f}% Tani={fm['top1_tanimoto']:.4f} "
            f"MCES={fm.get('top1_mces', -1.0):.2f} Valid={100*fm['raw_validity']:.1f}%{unk_str} ({res['sec_per_query']:.2f}s/q)",
            flush=True,
        )

    if args.out:
        save_json(all_results, args.out)
        print(f"[EvalBench] Saved -> {args.out}")


if __name__ == "__main__":
    main()
