"""Stage 3B (UniMS 2.5): Active-Bit Density-Calibrated Multi-Band Posterior Querying + 5-Signal Unified Reranking.

Evaluates ONE unified UniMS 2.5 checkpoint (`ar_lora` or `ar` + verifier, ZERO external tools!) on De Novo
Molecular Structure Elucidation (Known-Formula AND Unknown-Formula):
  1. Fits exact linear expected active-bit rule `k*(H) = a * n_heavy + b` strictly on MassSpecGym train.
  2. Samples `N` candidates across a calibrated active-bit density band:
       - Band 0: Continuous soft FP posterior (`fp_dense = p`, active tokens `p >= 0.22`)
       - Band 1..4: Density-calibrated binary top-K bands `K in {0.50*k*, 0.75*k*, 1.00*k*, 1.25*k*}`
     using Formula-Exact + Parenthesis-Balanced Causal Canonical 2D SMILES Decoding!
  3. Computes ALL FIVE unified internal scores per unique valid candidate (ZERO external tools!):
       - `s_ret`: Inverse Peak<->Atom MaxSim (formula-free or subformula-aware)
       - `s_sim`: Forward Exact-Mass Fragment Simulation Cosine
       - `s_fp`:  Internal Continuous Fingerprint Cosine Similarity `cos(FP(cand), p_fp)`
       - `s_freq`: Multi-Band Generation Posterior Consensus `log(1 + count)`
       - `s_logp`: Autoregressive Sequence Log-Probability `log P_AR(m | S, F)`
  4. Tunes weights on validation or accepts frozen weights. Reports progressive and leave-one-out
     ablations on the selected fold. --save-candidates writes a gzip stream with query metadata,
     candidate scores and fixed Top-10 slots. Use gzip.open with torch.load (.pt) or pickle.load (.pkl).
  5. Optionally re-encode Unknown-F hypotheses with fragment-calibrated priors.
     Checkpoints with an embedded isomer ranker also report its Round-1 ablation.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import pickle
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np
import torch
from rdkit import Chem

from unims_v2.chem import (
    formula_to_vector,
    inchikey14,
    mol_formula,
    mol_from_smiles,
    morgan_fp,
    normalize_formula,
    vector_to_formula,
)
from unims_v2.constants import (
    ADDUCT_TO_ID,
    ADDUCT_UNK_ID,
    DEFAULT_DATA_ROOT,
    DEFAULT_WORKSPACE,
    INSTRUMENT_TO_ID,
    INSTRUMENT_UNK_ID,
    ce_to_bin,
    normalize_instrument,
)
from unims_v2.data.manifests import load_massspecgym_tsv, save_json, sha256_file
from unims_v2.evaluator import evaluate_denovo_predictions, materialize_fixed_slots
from unims_v2.models.ar_decoder import compute_vocab_paren_tables, compute_vocab_ring_tables
from unims_v2.models.isomer_ranker import build_ranker_features, ranker_shortlist
from unims_v2.models.mdlm import extract_active_fp_tokens
from unims_v2.models.unims import UniMS2, fuse_dual_atom_attribution, load_unims2_checkpoint
from unims_v2.refine_isomers import generate_attribution_guided_isomers
from unims_v2.scripts.eval_benchmark import predict_mass_constrained_formulas, score_and_attribute_candidates
from unims_v2.spectra import annotate_peaks_subformula, parse_peak_csv, select_and_featurize_peaks
from unims_v2.tokenizer import SafeBPETokenizer


def _fit_train_active_bit_rule(train_rows: List[Dict[str, str]], max_mols: int = 8000) -> Tuple[float, float]:
    """Fit exact expected active 4096-bit ECFP4 count `k*(H) = a * n_heavy + b` strictly on MassSpecGym train."""
    seen, hs, ks = set(), [], []
    for r in train_rows:
        s = r["smiles"].strip()
        if s in seen:
            continue
        seen.add(s)
        m = mol_from_smiles(s)
        if m is None or m.GetNumAtoms() == 0:
            continue
        fp = morgan_fp(m, n_bits=4096, radius=2, as_numpy=True)
        hs.append(float(m.GetNumHeavyAtoms()))
        ks.append(float(fp.sum()))
        if len(hs) >= max_mols:
            break
    a, b = np.polyfit(np.array(hs), np.array(ks), 1)
    return float(a), float(b)


def _stratified_unique_rows(rows: List[Dict[str, str]], max_queries: int) -> List[Dict[str, str]]:
    by_ik: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        ik = inchikey14(r["smiles"].strip())
        if ik:
            by_ik[ik].append(r)
    keys = sorted(by_ik.keys())
    out = [by_ik[k][0] for k in keys]
    if max_queries > 0:
        out = out[:max_queries]
    return out


def _load_unified_ar_model(ckpt_path: str, device: torch.device) -> UniMS2:
    model, _ = load_unims2_checkpoint(ckpt_path, device)
    return model


@torch.no_grad()
def _score_canonical_ar_logps(
    model: UniMS2,
    tok: SafeBPETokenizer,
    smis: List[str],
    fvec_1: torch.Tensor,
    hf_1: torch.Tensor,
    fp_prob_1: torch.Tensor,
    peak_emb_1: Optional[torch.Tensor],
    peak_mask_1: Optional[torch.Tensor],
    use_lp: bool,
    device: torch.device,
) -> Dict[str, float]:
    """Compute exact canonical soft-FP + Live-Peak AR log-probability log P_AR(y | S, F) for SMILES."""
    max_len = int(getattr(model.ar_head, "max_len", 128))
    enc_seqs: List[List[int]] = []
    valid_smis: List[str] = []
    seen_s: set = set()
    for smi in smis:
        if smi in seen_s:
            continue
        seen_s.add(smi)
        ids_c = tok.encode(smi, add_special=True)
        if 2 <= len(ids_c) <= max_len + 1:
            enc_seqs.append(ids_c)
            valid_smis.append(smi)
    if not enc_seqs:
        return {}
    M_c = len(enc_seqs)
    L_c = max(len(x) for x in enc_seqs)
    seq_t = torch.full((M_c, L_c), tok.pad_id, dtype=torch.long, device=device)
    for ri, ids_c in enumerate(enc_seqs):
        seq_t[ri, : len(ids_c)] = torch.tensor(ids_c, dtype=torch.long, device=device)
    bi_c, bp_c, bm_c = extract_active_fp_tokens(fp_prob_1, threshold=0.20, max_bits=180)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        cc_c, cm_c = model.ar_head.build_condition(fvec_1, hf_1, bi_c, bp_c, bm_c, fp_dense=fp_prob_1)
        cc_c = cc_c.expand(M_c, -1, -1)
        cm_c = cm_c.expand(M_c, -1)
        pk_cc = peak_emb_1.expand(M_c, -1, -1) if (use_lp and peak_emb_1 is not None) else None
        pk_mc = peak_mask_1.expand(M_c, -1) if (use_lp and peak_mask_1 is not None) else None
        tlp, tmsk, _, _ = model.ar_head.sequence_token_logprobs(
            model.trunk, seq_t, cc_c, cm_c,
            peak_ctx=pk_cc, peak_mask=pk_mc,
            feas_mask=None, temperature=1.0, return_full_logprobs=False,
        )
    lps_np = (tlp * tmsk.float()).sum(dim=-1).float().cpu().numpy()
    return {valid_smis[ri]: float(lps_np[ri]) for ri in range(M_c)}


_QUERY_FIELDS = ("identifier", "formula", "mzs", "intensities", "precursor_mz",
                 "adduct", "instrument_type", "collision_energy")
_VERIFIER_FEATURES = (
    "sim_cos", "sim_js", "sim_noprec_cos", "sim_noprec_js",
    "explained_exp_int", "unexplained_exp_int", "missing_pred_int",
    "maxsim_mean", "maxsim_cov",
)


def _inference_rows(rows):
    """Only pass spectrum fields, the query identifier and supplied formula to inference."""
    return [{key: r[key] for key in _QUERY_FIELDS if key in r} for r in rows]


def _audit_formulas(rows):
    """Check benchmark labels before dispatch using Hill-canonical charge-stripped formulas."""
    formulas = {}
    mismatches = []
    for r in rows:
        smi = r["smiles"].strip()
        if smi not in formulas:
            formulas[smi] = normalize_formula(mol_formula(mol_from_smiles(smi)))
        raw_formula = r.get("formula")
        supplied = normalize_formula(raw_formula)
        if not supplied or supplied != formulas[smi]:
            mismatches.append((r.get("identifier"), str(raw_formula or "").strip(), formulas[smi]))
    matches = len(rows) - len(mismatches)
    print(f"[FormulaAudit] exact canonical matches {matches}/{len(rows)}", flush=True)
    if mismatches:
        raise AssertionError(f"Formula mismatch (identifier, supplied, RDKit): {mismatches[:3]}")


def _attach_targets(panel, rows):
    trues = [r["smiles"].strip() for r in rows]
    panel["trues"] = trues
    panel["true_iks"] = [inchikey14(s) for s in trues]
    return panel


def generate_and_score_panel(model, tok, rows, *args, **kwargs):
    """Compatibility adapter for labeled panels used by the other evaluation scripts."""
    panel = _generate_and_score_queries(model, tok, _inference_rows(rows), *args, **kwargs)
    return _attach_targets(panel, rows) if not rows or "smiles" in rows[0] else panel


def _collect_draws(candidates, tok, ids, logps, views, exact_formulas, target_formula, is_beam,
                   hypothesis=None):
    """Accumulate one evidence record per (canonical SMILES, formula), including beam draws."""
    valid = matches = 0
    # Transfer each batch together, avoiding one device synchronization per draw.
    for tokens, lp, view in zip(ids.tolist(), logps.tolist(), views):
        mol = mol_from_smiles(tok.decode(tokens, skip_special=True))
        if mol is None or not mol.GetNumAtoms() or not math.isfinite(lp):
            continue
        smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        formula = mol_formula(mol)
        key = (smi, formula)
        item = candidates.get(key)
        if item is None:
            ik = inchikey14(smi)
            if not ik:
                continue
            item = candidates[key] = {
                "smiles": smi, "inchikey14": ik, "formula": formula,
                "exact_formula": formula in exact_formulas,
                "count": 0, "views": set(), "is_beam": False, "logp": -math.inf,
            }
        valid += 1
        matches += int(formula == target_formula)
        item["count"] += 1
        item["views"].add(view)
        item["is_beam"] |= is_beam
        if lp > item["logp"]:
            item["logp"] = lp
            if hypothesis is not None:
                # Keep the generating context of the winning draw, even for an
                # off-formula product or a duplicate generated by several parents.
                item["hypothesis_index"], item["formula_prior_logp"] = hypothesis
            # Count the scored tokens of the winning draw, including EOS, excluding BOS/PAD.
            item["norm_logp"] = lp / max(1, len(tokens) - 1 - tokens.count(tok.pad_id))
    return valid, matches


def _collapse_by_ik(candidates):
    """Choose an entire record. Never transfer likelihood or consensus between structures."""
    best = {}
    for item in candidates.values():
        ik = item["inchikey14"]
        prev = best.get(ik)
        if prev is None or (item["exact_formula"], item["logp"]) > (prev["exact_formula"], prev["logp"]):
            best[ik] = item
    return list(best.values())


def _fp_features(bits, posterior, norm, log_odds, neg_log_base):
    """Continuous FP cosine, soft Jaccard and per-bit Bernoulli cross entropy."""
    dot = float(np.dot(bits, posterior))
    return {
        "fp_cos": dot / (max(float(np.linalg.norm(bits)), 1e-8) * norm),
        "fp_tani": dot / max(float(bits.sum()) + float(posterior.sum()) - dot, 1e-8),
        "fp_bce": (neg_log_base - float(np.dot(bits, log_odds))) / len(bits),
    }


class _Encoding(NamedTuple):
    peaks: torch.Tensor
    projection: torch.Tensor
    fp: torch.Tensor
    fp_stats: tuple


def _encode_context(model, inputs, kwargs, main=None):
    """Compute the two encoder branches and reusable Bernoulli FP statistics."""
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=inputs[0].is_cuda):
        if main is None:
            main = model.encode_spectrum(*inputs, **kwargs, for_fp=False)
        projection = model.retrieval_head.project_spec(main["peak_emb"], inputs[2])[0]
        fp_out = (model.encode_spectrum(*inputs, **kwargs, for_fp=True)
                  if getattr(model.cfg, "use_spec_fp_lora", False) else main)
        fp = torch.sigmoid(fp_out["fp_logits"].float())
    pred = fp[0].cpu().numpy()
    prob = np.clip(pred.astype(np.float64), 1e-8, 1 - 1e-8)
    log_neg = np.log1p(-prob)
    stats = (pred, max(float(np.linalg.norm(pred)), 1e-8), np.log(prob) - log_neg, -float(log_neg.sum()))
    return _Encoding(main["peak_emb"], projection, fp, stats)


def _calibrate_formulas(hyps, pm_np, pf_np, ad_str, formula_temp):
    if not math.isfinite(formula_temp) or formula_temp <= 0:
        raise ValueError("formula_temp must be finite and positive")
    # Peak feature -2 is sqrt(relative intensity). Exclude both the synthetic
    # precursor token and measured precursor peaks, as in _peak_intensity_features.
    intensity = np.square(pf_np[:, -2].astype(np.float64))
    intensity[np.abs(pm_np - pm_np[0]) <= 0.02] = 0.
    intensity /= max(float(intensity.sum()), 1e-30)
    annotations, scores = [], []
    for hv_np, raw in hyps:
        sf = annotate_peaks_subformula(pm_np, hv_np, adduct=ad_str)
        annotations.append(sf)
        explained_frag_frac = float(intensity @ sf[:, -4])
        scores.append(float(raw) + 2. * explained_frag_frac)
    logits = torch.tensor(scores, dtype=torch.float64) / formula_temp
    return annotations, logits.log_softmax(dim=0).numpy()


def _allocate_draws(probs, total_draws, floor=0):
    """Largest remainders, keeping unconstrained draws proportional to the posterior."""
    exact = total_draws * probs
    if floor and total_draws >= floor * len(probs):
        # Fix undersized allocations at the floor, then rescale only the rest.
        free = np.ones(len(probs), dtype=bool)
        while (free & (exact < floor)).any():
            free &= exact >= floor
            exact[~free] = floor
            remaining = total_draws - floor * int((~free).sum())
            if not free.any():
                break
            exact[free] = remaining * probs[free] / probs[free].sum()
    draws = np.floor(exact).astype(int)
    rem = total_draws - int(draws.sum())
    draws[np.argsort(-(exact - draws))[:rem]] += 1
    return draws.tolist()


@torch.no_grad()
def _generate_and_score_queries(
    model: UniMS2,
    tok: SafeBPETokenizer,
    rows: List[Dict[str, str]],
    device: torch.device,
    v_atoms: torch.Tensor,
    p_delta: torch.Tensor,
    p_min: torch.Tensor,
    bit_a: float,
    bit_b: float,
    total_draws: int = 256,
    known_formula: bool = True,
    temperature: float = 0.85,
    top_p: float = 0.95,
    base_seed: Optional[int] = None,
    vocab_ring_tables: Optional[Dict[str, torch.Tensor]] = None,
    shortlist_k: int = 0,
    dense_bands: bool = False,
    canonical_logp: bool = False,
    refine_top_k: int = 0,
    refine_max_cands: int = 24,
    unknown_reencode_hypotheses: bool = False,
    formula_temp: float = 1.0,
) -> Dict[str, object]:
    """Generate calibrated multi-band Formula-Exact AR candidates and compute ALL 5 internal scores."""
    t0 = time.perf_counter()
    reencode = not known_formula and unknown_reencode_hypotheses
    use_sf = bool(model.cfg.use_subform)
    use_lp = bool(model.cfg.use_live_peaks)
    if dense_bands:
        # 16 views (512 = 16 * 32 exact grouped Tensor-Core cross-attention!): Band 0 = soft FP; Bands 1..15 = [0.45, 1.35]
        band_mults = (None,) + tuple(float(x) for x in np.linspace(0.45, 1.35, 15))
    else:
        band_mults = (None, 0.50, 0.75, 1.00, 1.25)  # Band 0 = continuous soft FP; Bands 1..4 = calibrated binary top-K
    n_bands = len(band_mults)

    cand_tables: List[List[Dict[str, object]]] = []
    raw_valid_cnts: List[int] = []
    raw_form_cnts: List[int] = []
    unk_form_hits = 0
    unk_form_hit_flags: List[bool] = []

    for qi, r in enumerate(rows):
        if base_seed is not None:
            q_key = f"{base_seed}|{'known' if known_formula else 'unk'}|{r.get('identifier', qi)}"
            q_seed = int.from_bytes(hashlib.blake2b(q_key.encode("utf-8"), digest_size=4).digest(), "big")
            torch.manual_seed(q_seed)
            np.random.seed(q_seed)
        tf = normalize_formula(r.get("formula", "")) or ""

        mz, it = parse_peak_csv(r["mzs"], r["intensities"])
        prec = float(r["precursor_mz"])
        pf_np, pm_np = select_and_featurize_peaks(mz, it, prec)
        pf = torch.from_numpy(pf_np).unsqueeze(0).to(device)
        pm = torch.from_numpy(pm_np).unsqueeze(0).to(device)
        pk_m = torch.ones((1, len(pm_np)), dtype=torch.bool, device=device)

        ad_str = (r.get("adduct") or "[M+H]+").strip()
        ad_id = ADDUCT_TO_ID.get(ad_str, ADDUCT_UNK_ID)
        inorm = normalize_instrument(r.get("instrument_type"))
        in_id = INSTRUMENT_TO_ID.get(inorm, INSTRUMENT_UNK_ID) if inorm else INSTRUMENT_UNK_ID
        ce_raw = r.get("collision_energy")
        ce_v = float(ce_raw) if (ce_raw is not None and str(ce_raw).strip() not in ("", "nan", "None")) else None
        ce_id = ce_to_bin(ce_v)
        ad_t = torch.tensor([ad_id], device=device)
        in_t = torch.tensor([in_id], device=device)
        ce_t = torch.tensor([ce_id], device=device)

        inputs = (pf, pm, pk_m, ad_t, in_t, ce_t)
        blind = None
        if known_formula:
            fvec_np, complete = formula_to_vector(tf)
            if not complete:
                raise ValueError(f"Missing or unsupported supplied formula for {r.get('identifier', qi)}: {tf!r}")
            hyps = [(fvec_np, 1.0)]
        else:
            # Infer hypotheses exactly once from the formula-blind spectrum.
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                blind = model.encode_spectrum(*inputs, for_fp=False)
            fpred = blind["formula_pred"][0].float().cpu().numpy()
            hyps = predict_mass_constrained_formulas(fpred, prec, ad_str, top_k=5)
            f_hit = any(vector_to_formula(fv) == tf for fv, _ in hyps)
            unk_form_hits += int(f_hit)
            unk_form_hit_flags.append(bool(f_hit))
            if not hyps:
                hyps = [(np.zeros_like(fpred, dtype=np.int64), 1.0)]

        conditions = [
            (torch.from_numpy(fv).unsqueeze(0).to(device), torch.tensor([bool(fv.sum())], device=device))
            for fv, _ in hyps
        ]
        fvec_main, hf_main = conditions[0]
        exact_formulas = {tf} if known_formula else {vector_to_formula(fv) for fv, _ in hyps}
        has_hypotheses = bool(hyps[0][0].any())
        if reencode and has_hypotheses:
            annotations, log_p_f = _calibrate_formulas(hyps, pm_np, pf_np, ad_str, formula_temp)
            h_draws = _allocate_draws(np.exp(log_p_f), total_draws, floor=16)
        else:
            log_p_f = np.zeros(len(hyps))  # neutral prior for an empty solver result
            scores = np.array([float(sc) for _, sc in hyps], dtype=np.float64)
            probs = np.exp(scores - scores.max())
            h_draws = _allocate_draws(probs / probs.sum(), total_draws)

        if known_formula or (reencode and has_hypotheses):
            contexts = []
            for i, (hv_t, hf_t) in enumerate(conditions):
                kwargs = dict(formula_vec=hv_t, has_formula=hf_t)
                if use_sf or reencode:
                    sf = annotations[i] if reencode else annotate_peaks_subformula(pm_np, hyps[i][0], adduct=ad_str)
                    kwargs["subform_feats"] = torch.from_numpy(sf).unsqueeze(0).to(device)
                contexts.append(_encode_context(model, inputs, kwargs))
        else:
            # Legacy Unknown-F and the empty-solver fallback stay formula blind.
            contexts = [_encode_context(model, inputs, {}, main=blind)] * len(hyps)

        cand_map: Dict[Tuple[str, str], Dict[str, object]] = {}
        vc = fc = 0
        for h, ((hv_np, _), hd, (hv_t, hf_t)) in enumerate(zip(hyps, h_draws, conditions)):
            if hd <= 0:
                continue
            hypothesis = (h, float(log_p_f[h])) if reencode else None
            fp_p = contexts[h].fp
            bi_soft, bp_soft, bm_soft = extract_active_fp_tokens(fp_p, threshold=0.20, max_bits=180)
            L_bits = bi_soft.shape[1]
            hv_ok = bool(hv_np.sum() > 0)
            n_heavy = max(5.0, float(hv_np.sum() - hv_np[1])) if hv_ok else 20.0
            k_star = max(10.0, min(160.0, bit_a * n_heavy + bit_b))
            b_counts = [hd // n_bands + (1 if bi_i < (hd % n_bands) else 0) for bi_i in range(n_bands)]

            # Build unique view conditions first (enables grouped Tensor-Core cross-attn when draws/view are equal!)
            u_fpd, u_bi, u_bp, u_bm, u_cnts, view_id_list = [], [], [], [], [], []

            for mult, cnt in zip(band_mults, b_counts):
                if cnt <= 0:
                    continue
                u_cnts.append(cnt)
                if mult is None:
                    view_id_list.extend([("soft", 0)] * cnt)
                    u_fpd.append(fp_p)
                    u_bi.append(bi_soft)
                    u_bp.append(bp_soft)
                    u_bm.append(bm_soft)
                else:
                    k_b = int(np.clip(round(k_star * mult), 8, min(180, L_bits)))
                    view_id_list.extend([("bin", k_b)] * cnt)
                    fp_bin = torch.zeros_like(fp_p).scatter_(1, bi_soft[:, :k_b], 1.0)
                    bi_b = torch.zeros((1, L_bits), dtype=torch.long, device=device)
                    bp_b = torch.zeros((1, L_bits), dtype=torch.float32, device=device)
                    bm_b = torch.zeros((1, L_bits), dtype=torch.bool, device=device)
                    bi_b[:, :k_b] = bi_soft[:, :k_b]
                    bp_b[:, :k_b] = 1.0
                    bm_b[:, :k_b] = True
                    u_fpd.append(fp_bin)
                    u_bi.append(bi_b)
                    u_bp.append(bp_b)
                    u_bm.append(bm_b)

            B_h = sum(u_cnts)
            uniform_groups = (len(set(u_cnts)) == 1 and len(u_cnts) > 0)
            if uniform_groups:
                # Grouped Tensor-Core path: pass ONLY [n_views, C, D] instead of [B_h, C, D] (~32x less VRAM & 11.6x faster!)
                n_uv = len(u_cnts)
                fp_d_cond = torch.cat(u_fpd, dim=0)
                bi_cond = torch.cat(u_bi, dim=0)
                bp_cond = torch.cat(u_bp, dim=0)
                bm_cond = torch.cat(u_bm, dim=0)
                fv_cond = hv_t.expand(n_uv, -1)
                hf_cond = hf_t.expand(n_uv)
            else:
                fp_d_cond = torch.cat([t.expand(c, -1) for t, c in zip(u_fpd, u_cnts)], dim=0)
                bi_cond = torch.cat([t.expand(c, -1) for t, c in zip(u_bi, u_cnts)], dim=0)
                bp_cond = torch.cat([t.expand(c, -1) for t, c in zip(u_bp, u_cnts)], dim=0)
                bm_cond = torch.cat([t.expand(c, -1) for t, c in zip(u_bm, u_cnts)], dim=0)
                fv_cond = hv_t.expand(B_h, -1)
                hf_cond = hf_t.expand(B_h)
            fv_all = hv_t.expand(B_h, -1)
            hf_all = hf_t.expand(B_h)
            pk_c_1 = contexts[h].peaks if use_lp else None
            pk_mk_1 = pk_m if use_lp else None

            # 1) Deterministic Formula-Exact Beam Search (beam=16) on soft FP & calibrated 1.0*k* binary FP!
            if hd >= 32:
                k_beam = int(np.clip(round(k_star), 8, min(180, L_bits)))
                fp_bin_1 = torch.zeros_like(fp_p).scatter_(1, bi_soft[:, :k_beam], 1.0)
                bi_1 = torch.zeros((1, L_bits), dtype=torch.long, device=device)
                bp_1 = torch.zeros((1, L_bits), dtype=torch.float32, device=device)
                bm_1 = torch.zeros((1, L_bits), dtype=torch.bool, device=device)
                bi_1[:, :k_beam] = bi_soft[:, :k_beam]; bp_1[:, :k_beam] = 1.0; bm_1[:, :k_beam] = True
                beam_conds = [(("soft", 0), fp_p, bi_soft, bp_soft, bm_soft), (("bin", k_beam), fp_bin_1, bi_1, bp_1, bm_1)]
                for beam_view_tag, fpd_b, bi_b, bp_b, bm_b in beam_conds:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        cc_1, cm_1 = model.ar_head.build_condition(hv_t, hf_t, bi_b, bp_b, bm_b, fp_dense=fpd_b)
                        b_ids, b_lps = model.ar_head.generate_formula_exact_beam(
                            model.trunk, cc_1, cm_1,
                            peak_ctx=pk_c_1,
                            peak_mask=(pk_m if use_lp else None),
                            beam_size=16, max_new_tokens=36,
                            formula_vec=hv_t, has_formula=hf_t,
                            vocab_heavy_atoms=v_atoms, vocab_paren_delta=p_delta, vocab_paren_min=p_min,
                            vocab_ring_tables=vocab_ring_tables,
                        )
                    _collect_draws(cand_map, tok, b_ids, b_lps, [beam_view_tag] * len(b_ids),
                                   exact_formulas, tf, is_beam=True, hypothesis=hypothesis)

            # 2) Single-batch full-GPU multi-temperature KV-cached generation (replaces 4x128 sequential loops!)
            mb_temps = (max(0.55, temperature - 0.20), temperature, min(1.05, temperature + 0.15))
            t_vec = torch.empty(B_h, dtype=torch.float32, device=device)
            for mb_idx, st in enumerate(range(0, B_h, 128)):
                ed = min(B_h, st + 128)
                t_cur = mb_temps[mb_idx % len(mb_temps)] if B_h > 128 else temperature
                t_vec[st:ed] = float(t_cur)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                cc, cm = model.ar_head.build_condition(
                    fv_cond, hf_cond, bi_cond, bp_cond, bm_cond, fp_dense=fp_d_cond
                )
                ids, lps = model.ar_head.generate_formula_exact(
                    model.trunk, cc, cm,
                    peak_ctx=pk_c_1,
                    peak_mask=pk_mk_1,
                    max_new_tokens=36, temperature=temperature, top_p=top_p,
                    formula_vec=fv_all, has_formula=hf_all,
                    vocab_heavy_atoms=v_atoms, vocab_paren_delta=p_delta, vocab_paren_min=p_min,
                    vocab_ring_tables=vocab_ring_tables,
                    temp_vec=t_vec,
                )
            valid, matched = _collect_draws(cand_map, tok, ids, lps, view_id_list,
                                             exact_formulas, tf, is_beam=False, hypothesis=hypothesis)
            vc += valid
            fc += matched

        uniq_items = _collapse_by_ik(cand_map)
        if uniq_items:
            # Always bind hypothesis_index & formula_prior_logp to the candidate's ACTUAL formula
            # when it matches one of the calibrated hypotheses (never let a wrong-formula draw
            # from a weaker hypothesis overwrite the true matching hypothesis context!).
            if reencode and has_hypotheses:
                hyp_by_formula = {
                    vector_to_formula(fv): (hi, float(log_p_f[hi]))
                    for hi, (fv, _) in enumerate(hyps)
                }
                for item in uniq_items:
                    matched_hyp = hyp_by_formula.get(item["formula"])
                    if matched_hyp is not None:
                        item["hypothesis_index"], item["formula_prior_logp"] = matched_hyp
            # First compute CPU-fast internal SpecFP cosine and cross-view consensus for ALL unique candidates!
            valid_uniq_items: List[Dict[str, object]] = []
            for item in uniq_items:
                ctx = contexts[item.get("hypothesis_index", 0)]
                fp_raw = morgan_fp(item["smiles"], n_bits=ctx.fp.shape[1], radius=2, as_numpy=True)
                if fp_raw is None:
                    continue
                fp_c = fp_raw.astype(np.float32)
                item.update(_fp_features(fp_c, *ctx.fp_stats))
                n_views = len(item.pop("views"))
                item["n_views"] = item["view_hits"] = n_views
                if dense_bands:
                    item["log_freq"] = math.log1p(float(n_views)) + 0.35 * math.log1p(float(item["count"]))
                else:
                    item["log_freq"] = math.log1p(float(item["count"]))
                valid_uniq_items.append(item)
            uniq_items = valid_uniq_items
            if not uniq_items:
                cand_tables.append([])
                raw_valid_cnts.append(vc)
                raw_form_cnts.append(fc)
                continue

            if shortlist_k > 0:
                ef_items = [x for x in uniq_items if x["exact_formula"]]
                cand_src = ef_items if ef_items else uniq_items
                # Stage 0 proved: strictly keep Top-K highest-logp exact-formula candidates so noisy low-logp decoys never hijack Top-1!
                score_pool = sorted(cand_src, key=lambda x: float(x["logp"]), reverse=True)[:shortlist_k]
            else:
                score_pool = uniq_items

            # Group by generating hypothesis for both MaxSim and canonical AR.
            # Legacy blind decoding uses a single verifier batch, with canonical
            # rescoring conditioned on the matched (or first) formula as before.
            by_formula = {vector_to_formula(fv): i for i, (fv, _) in enumerate(hyps)}
            groups = defaultdict(list)
            for item in uniq_items:
                item["canon_logp"] = None
                item["is_refined"] = False
            for item in score_pool:
                h = item.get("hypothesis_index", by_formula.get(item["formula"], 0))
                groups[h].append(item["smiles"])

            max_cands = max(0, int(refine_max_cands))
            do_canon_lp = bool(canonical_logp or (refine_top_k > 0 and max_cands > 0 and known_formula))
            if do_canon_lp:
                can_map = {}
                for h, smis in groups.items():
                    ctx = contexts[h]
                    can_map.update(_score_canonical_ar_logps(
                        model, tok, smis, *conditions[h], ctx.fp, ctx.peaks if use_lp else None,
                        pk_m if use_lp else None, use_lp, device,
                    ))
                for item in score_pool:
                    item["canon_logp"] = can_map.get(item["smiles"])

            if not reencode:
                groups = {0: [x["smiles"] for x in score_pool]}
            scored = []
            for h, smis in groups.items():
                scored.extend(score_and_attribute_candidates(
                    model, contexts[h].projection, mz, it, prec, ad_str, ad_id, in_id, ce_id,
                    smis, device, alpha_ret=0.5, strict_smiles=True,
                    skip_attribution=(refine_top_k <= 0), diagnostics=True,
                ))
            sc_by_ik = {x["inchikey14"]: x for x in scored}
            sl_iks = {str(x["inchikey14"]) for x in score_pool}
            for item in uniq_items:
                ikx = str(item["inchikey14"])
                sc = sc_by_ik.get(ikx)
                item["ret_score"] = float(sc["ret_score"]) if sc else 0.0
                item["sim_cosine"] = float(sc["sim_cosine"]) if sc else 0.0
                item["in_shortlist"] = (ikx in sl_iks)
                item["has_ret_score"] = item["has_sim_score"] = bool(sc)
                if sc:
                    item.update({key: sc[key] for key in _VERIFIER_FEATURES})

            # Optional Round 2: UniMS-Refine (Attribution-Guided Formula-Exact Local Isomer Refinement, 0 external tools!)
            if refine_top_k > 0 and max_cands > 0 and known_formula and score_pool:
                ctx = contexts[0]
                # Pick Top-K Round-1 exact-formula drafts by unified verification (ret + sim + fp)
                draft_pool = [x for x in score_pool if x["exact_formula"]]
                draft_pool.sort(
                    key=lambda x: float(x["ret_score"]) + float(x["sim_cosine"]) + 0.5 * float(x["fp_cos"]),
                    reverse=True,
                )
                # Only exclude EXACT-formula Round-1 IKs so wrong-formula protonation collisions never block neutral refinements!
                all_seen_iks = {str(x["inchikey14"]) for x in uniq_items if x["exact_formula"]}
                novel_smis: List[str] = []
                for dr in draft_pool[:refine_top_k]:
                    sc_dr = sc_by_ik.get(str(dr["inchikey14"]))
                    sup_arr = None
                    # Use the verifier's own canonical SMILES (`sc_dr["smiles"]`) so RDKit atom indices match attribution 1-to-1!
                    draft_smi = str(sc_dr["smiles"]) if (sc_dr is not None and sc_dr.get("smiles")) else str(dr["smiles"])
                    if sc_dr is not None:
                        ra = np.asarray(sc_dr.get("ret_atom_attr", []), dtype=np.float32)
                        sa = np.asarray(sc_dr.get("sim_atom_attr", []), dtype=np.float32)
                        if len(ra) > 0 and len(sa) == len(ra):
                            sup_arr = fuse_dual_atom_attribution(sa, ra, lam=0.5)
                        elif len(ra) > 0:
                            sup_arr = fuse_dual_atom_attribution(np.zeros_like(ra), ra, lam=0.0)
                    nbrs = generate_attribution_guided_isomers(
                        draft_smi, tf, atom_support=sup_arr, existing_iks=all_seen_iks, max_neighbors=32,
                    )
                    # Update `all_seen_iks` immediately across drafts so cross-draft IK14 duplicates never happen!
                    for ns in nbrs:
                        ik_n = inchikey14(ns)
                        if ik_n and ik_n not in all_seen_iks:
                            all_seen_iks.add(ik_n)
                            novel_smis.append(ns)
                if novel_smis:
                    # Pre-rank novel exact-formula isomers by CPU-fast internal SpecFP cosine
                    nbr_fp_scored = []
                    for nsmi in novel_smis:
                        fp_raw = morgan_fp(nsmi, n_bits=ctx.fp.shape[1], radius=2, as_numpy=True)
                        if fp_raw is None:
                            continue
                        fp_c = fp_raw.astype(np.float32)
                        features = _fp_features(fp_c, *ctx.fp_stats)
                        nbr_fp_scored.append((features, nsmi))
                    nbr_fp_scored.sort(key=lambda t: t[0]["fp_cos"], reverse=True)
                    top_nbrs = nbr_fp_scored[:max_cands]
                    nbr_smis = [s for _, s in top_nbrs]
                    # Score novel isomers with unified verifier (MaxSim + Exact-Mass SimLoRA)
                    nbr_scored = score_and_attribute_candidates(
                        model, ctx.projection, mz, it, prec, ad_str, ad_id, in_id, ce_id,
                        nbr_smis, device, alpha_ret=0.5, strict_smiles=True, skip_attribution=True, diagnostics=True,
                    )
                    nbr_sc_by_ik = {x["inchikey14"]: x for x in nbr_scored}
                    # Score novel isomers under identical canonical AR posterior log P_AR(y | S, F)
                    nbr_lps = _score_canonical_ar_logps(
                        model, tok, nbr_smis, fvec_main, hf_main, ctx.fp, ctx.peaks if use_lp else None,
                        pk_m if use_lp else None, use_lp, device,
                    )
                    for features, nsmi in top_nbrs:
                        ikn = inchikey14(nsmi)
                        if not ikn:
                            continue
                        sc_n = nbr_sc_by_ik.get(ikn)
                        if sc_n is None:
                            continue
                        c_lp = nbr_lps.get(nsmi)
                        uniq_items.append({
                            "smiles": nsmi,
                            "inchikey14": ikn,
                            "formula": tf,
                            "exact_formula": True,
                            "count": 0,
                            "n_views": 0,
                            "log_freq": 0.0,
                            **features,
                            **{key: sc_n[key] for key in _VERIFIER_FEATURES},
                            "view_hits": 0, "is_beam": False,
                            "logp": float(c_lp) if c_lp is not None else -1e9,
                            "canon_logp": float(c_lp) if c_lp is not None else None,
                            "ret_score": float(sc_n["ret_score"]),
                            "sim_cosine": float(sc_n["sim_cosine"]),
                            "in_shortlist": True,
                            "is_refined": True,
                        })

            # Apply uniform fallback ONLY for over-max_len items, derived strictly from Round-1 canon_logp
            # so enabling Round-2 refinement NEVER alters any Round-1 candidate's score!
            if do_canon_lp and score_pool:
                r1_can = [
                    float(x["canon_logp"]) for x in score_pool
                    if x.get("canon_logp") is not None
                ]
                fallback_can_lp = (min(r1_can) - 2.0) if r1_can else -30.0
                for item in uniq_items:
                    if item.get("in_shortlist", False) and item.get("canon_logp") is None:
                        item["canon_logp"] = fallback_can_lp
                        if item.get("is_refined", False):
                            item["logp"] = fallback_can_lp

            for item in uniq_items:
                if item["is_refined"]:
                    item["norm_logp"] = item["logp"] / (len(tok.encode(item["smiles"])) + 1)

        cand_tables.append(uniq_items)
        raw_valid_cnts.append(vc)
        raw_form_cnts.append(fc)
        if (qi + 1) % 500 == 0 or (qi + 1) == len(rows):
            dt_q = time.perf_counter() - t0
            rate_q = (qi + 1) / max(dt_q, 1e-6)
            eta_m = (len(rows) - (qi + 1)) / max(rate_q, 1e-6) / 60.0
            print(
                f"  [{device}] {qi + 1}/{len(rows)} queries done ({dt_q/60:.1f}m elapsed, {rate_q:.2f} q/s, ETA {eta_m:.1f}m)",
                flush=True,
            )

    return {
        "cand_tables": cand_tables,
        "raw_valid_cnts": raw_valid_cnts,
        "raw_form_cnts": raw_form_cnts,
        "total_draws": total_draws,
        "unk_form_recall": (unk_form_hits / max(len(rows), 1)) if not known_formula else 1.0,
        "unk_form_hit_flags": unk_form_hit_flags if not known_formula else [True] * len(rows),
        "elapsed_sec": time.perf_counter() - t0,
    }


@torch.no_grad()
def _rank_native(raw_items, ranker, query_meta, score_key=None, ranker_max_cands=32):
    pool, tail = ranker_shortlist(raw_items, ranker_max_cands)
    if score_key:
        for item in raw_items:
            item[score_key] = None
    if not pool:
        return tail
    meta = dict(query_meta, n_total_cands=len(pool) + len(tail))
    features = build_ranker_features(meta, pool, max_cands=len(pool))
    device = next(ranker.parameters()).device
    scores = ranker(*(t.to(device) for t in features)).tolist()
    if score_key:
        for item, score in zip(pool, scores):
            item[score_key] = score
    order = sorted(range(len(pool)), key=scores.__getitem__, reverse=True)
    return [pool[i] for i in order] + tail


def _rank_items(raw_items, weights, split_pool, include_refined, use_canon_logp, score_key=None,
                formula_prior_weight=0.):
    """Keep formula priority and deterministic ties, with optional annotation for export."""
    if include_refined:
        ref_iks = {x["inchikey14"] for x in raw_items if x.get("is_refined")}
        items = [x for x in raw_items if x.get("is_refined") or x["inchikey14"] not in ref_iks]
    else:
        items = [x for x in raw_items if not x.get("is_refined")]
    if split_pool:
        pool = [x for x in items if x.get("in_shortlist")]
        rest = sorted((x for x in items if not x.get("in_shortlist")),
                      key=lambda x: (x["exact_formula"], x["logp"]), reverse=True)
    else:
        pool, rest = items, []
    if score_key:
        for item in raw_items:
            item[score_key] = None  # outside the active pool
    if not pool:
        return rest

    lp_key = "logp"
    if (use_canon_logp or include_refined) and all(x.get("canon_logp") is not None for x in pool):
        lp_key = "canon_logp"
    comb = np.zeros(len(pool), dtype=np.float64)
    for w, key in zip(weights, ("ret_score", "sim_cosine", "fp_cos", "log_freq", lp_key)):
        if w:
            arr = np.array([x[key] for x in pool], dtype=np.float64)
            sd = float(arr.std())
            comb += w * ((arr - float(arr.mean())) / (sd if sd > 1e-6 else 1.0))
    if formula_prior_weight:
        priors = np.array([x.get("formula_prior_logp", 0.) for x in pool], dtype=np.float64)
        if priors.std() > 1e-6:
            comb += formula_prior_weight * (priors - priors.mean()) / priors.std()
    if score_key:
        for item, score in zip(pool, comb):
            item[score_key] = float(score)
    order = sorted(range(len(pool)), key=lambda i: (pool[i]["exact_formula"], comb[i]), reverse=True)
    return [pool[i] for i in order] + rest


def _rank_and_eval(
    panel_data: Dict[str, object],
    weights: Tuple[float, float, float, float, float],
    compute_mces_flag: bool = False,
    with_ci: bool = False,
    shortlist_k: int = 0,
    include_refined: bool = False,
    use_canon_logp: bool = False,
    mces_pair_cache=None,
    tanimoto_pair_cache=None,
    split_pool: Optional[bool] = None,
    export_key: Optional[str] = None,
    formula_prior_weight: float = 0.,
    ranker=None,
    query_meta=None,
) -> Dict[str, object]:
    if ranker is None and split_pool is None:
        split_pool = shortlist_k > 0 and bool(weights[0] or weights[1] or use_canon_logp or include_refined)
    ranked_preds, ranked_iks = [], []
    slots = []
    for i, raw_items in enumerate(panel_data["cand_tables"]):
        if ranker is not None:
            ranked = _rank_native(raw_items, ranker, query_meta[i], export_key)
        else:
            ranked = _rank_items(raw_items, weights, split_pool, include_refined, use_canon_logp,
                                 export_key, formula_prior_weight)
        smiles = [x["smiles"] for x in ranked]
        # Older EvoEdit tables do not carry IK14.
        iks = [x["inchikey14"] if "inchikey14" in x else inchikey14(x["smiles"]) for x in ranked]
        ranked_preds.append(smiles)
        ranked_iks.append(iks)
        if export_key:
            slots.append(materialize_fixed_slots(smiles, iks))
    if export_key:
        panel_data[export_key + "_top10"] = slots

    true_iks = panel_data.get("true_iks")
    if true_iks is None:
        true_iks = [inchikey14(s) for s in panel_data["trues"]]
    clusters = [ik or f"Q_{i}" for i, ik in enumerate(true_iks)] if with_ci else None
    return evaluate_denovo_predictions(
        panel_data["trues"], ranked_preds,
        raw_valid_counts=panel_data["raw_valid_cnts"],
        raw_formula_match_counts=panel_data["raw_form_cnts"],
        raw_draw_budget=panel_data["total_draws"],
        ks=(1, 10), compute_mces_flag=compute_mces_flag, clusters=clusters,
        ranked_pred_iks=ranked_iks, true_iks=true_iks,
        mces_pair_cache=mces_pair_cache, tanimoto_pair_cache=tanimoto_pair_cache,
    )


def _leave_one_out(weights):
    for name, index in (("full_minus_sim", 1), ("full_minus_maxsim", 0), ("full_minus_fp", 2)):
        yield name, weights[:index] + (0.0,) + weights[index + 1:]


def _save_candidates(path, rows, panel, weights, ckpt_sha256, known_formula):
    """Gzip stream containing one torch.save (.pt) or pickle (.pkl) payload.

    full_score is the z-weighted score within the active pool. Unscored tails
    have None and follow in formula/logp order. Top-10 always includes padding.
    """
    queries = []
    for i, row in enumerate(rows):
        query = {
            "identifier": row.get("identifier", ""), "fold": row.get("fold", ""),
            "formula": row.get("formula", "").strip(), "adduct": row.get("adduct", ""),
            "instrument": row.get("instrument_type") or row.get("instrument", ""),
            "collision_energy": row.get("collision_energy", ""),
            "precursor_mz": float(row["precursor_mz"]),
            "true_smiles": panel["trues"][i], "true_ik14": panel["true_iks"][i],
            "raw_valid_count": panel["raw_valid_cnts"][i],
            "raw_formula_match_count": panel["raw_form_cnts"][i],
            "candidates": panel["cand_tables"][i],
            "top10_smiles": panel["full_score_top10"][i],
        }
        if "ranker_score_top10" in panel:
            query["ranker_top10_smiles"] = panel["ranker_score_top10"][i]
        if "refined_score_top10" in panel:
            query["refined_top10_smiles"] = panel["refined_score_top10"][i]
        queries.append(query)
    payload = {
        "schema_version": 1, "ckpt_sha256": ckpt_sha256, "known_formula": known_formula,
        "weights": list(weights), "draws": panel["total_draws"], "queries": queries,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb", compresslevel=1) as f:
        if ".pt" in path.suffixes:
            torch.save(payload, f)
        else:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


def _gpu_shard_worker(
    gpu_id: int,
    ckpt_path: str,
    tok_path: str,
    shard_rows: List[Dict[str, str]],
    bit_a: float,
    bit_b: float,
    total_draws: int,
    known_formula: bool,
    temperature: float,
    seed: int,
    ring_track: bool,
    shortlist_k: int,
    dense_bands: bool,
    canonical_logp: bool,
    refine_top_k: int,
    refine_max_cands: int,
    unknown_reencode_hypotheses: bool = False,
    formula_temp: float = 1.,
) -> Dict[str, object]:
    dev = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    m = _load_unified_ar_model(ckpt_path, dev)
    tk = SafeBPETokenizer.load(Path(tok_path))
    va = torch.from_numpy(tk.compute_vocab_heavy_atom_table()).to(dev)
    pd_np, pm_np = compute_vocab_paren_tables(tk)
    rt = {k: torch.from_numpy(v).to(dev) for k, v in compute_vocab_ring_tables(tk).items()} if ring_track else None
    return _generate_and_score_queries(
        m, tk, shard_rows, dev, va, torch.from_numpy(pd_np).to(dev), torch.from_numpy(pm_np).to(dev),
        bit_a, bit_b, total_draws=total_draws, known_formula=known_formula, temperature=temperature,
        base_seed=seed, vocab_ring_tables=rt, shortlist_k=shortlist_k, dense_bands=dense_bands,
        canonical_logp=canonical_logp, refine_top_k=refine_top_k, refine_max_cands=refine_max_cands,
        unknown_reencode_hypotheses=unknown_reencode_hypotheses, formula_temp=formula_temp,
    )


def _merge_gpu_shards(shards: List[Dict[str, object]], n_total: int, total_draws: int, known_formula: bool) -> Dict[str, object]:
    cand_tables: List[List[Dict[str, object]]] = [[] for _ in range(n_total)]
    raw_v: List[int] = [0] * n_total
    raw_f: List[int] = [0] * n_total
    unk_flags: List[bool] = [True] * n_total
    n_g = len(shards)
    unk_hits = 0.0
    max_t = 0.0
    for g, sh in enumerate(shards):
        max_t = max(max_t, float(sh["elapsed_sec"]))
        unk_hits += float(sh["unk_form_recall"]) * len(sh["cand_tables"])
        sh_flags = sh.get("unk_form_hit_flags") or ([True] * len(sh["cand_tables"]))
        for j in range(len(sh["cand_tables"])):
            idx = g + j * n_g
            cand_tables[idx] = sh["cand_tables"][j]
            raw_v[idx] = sh["raw_valid_cnts"][j]
            raw_f[idx] = sh["raw_form_cnts"][j]
            unk_flags[idx] = bool(sh_flags[j])
    return {
        "cand_tables": cand_tables,
        "raw_valid_cnts": raw_v,
        "raw_form_cnts": raw_f,
        "total_draws": total_draws,
        "unk_form_recall": (unk_hits / max(n_total, 1)) if not known_formula else 1.0,
        "unk_form_hit_flags": unk_flags if not known_formula else [True] * n_total,
        "elapsed_sec": max_t,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--eval-fold", type=str, choices=["val_confirm_3k", "val", "test"], default="val_confirm_3k", help="Target fold to evaluate (weights ALWAYS frozen from val_debug_500!)")
    ap.add_argument("--draws", type=int, default=256)
    ap.add_argument("--max-confirm-mols", type=int, default=200, help="0 = evaluate ALL unique molecules in target fold (e.g. all 2,997 official test mols, or all 17,556 spectra with --all-spectra!)")
    ap.add_argument("--all-spectra", action="store_true", help="Evaluate ALL spectra in target fold (exact 17,556-spectrum FRIGID/MS-GPT protocol) instead of 1-per-IK14 deduplication")
    ap.add_argument("--max-spectra-per-mol", type=int, default=0, help="When --all-spectra is set and >0, cap retained spectra per unique IK14 (e.g. 2 for balanced OOF val ranker training)")
    ap.add_argument("--shuffle-spectrum-control", action="store_true", help="Matched-budget negative control: preserve formula/precursor/metadata while swapping fragment peaks with nearest-m/z spectrum of a DIFFERENT molecule")
    ap.add_argument("--gpus", type=int, default=1, help="Number of GPUs to shard target fold generation across (bit-identical to 1 GPU via per-query seeding)")
    ap.add_argument("--unknown-formula", action="store_true")
    ap.add_argument("--unknown-reencode-hypotheses", action="store_true")
    ap.add_argument("--formula-prior-weight", type=float, default=0.6)
    ap.add_argument("--formula-temp", type=float, default=1.0)
    ap.add_argument("--use-isomer-ranker", action="store_true",
                    help="Require an embedded ranker (automatically evaluated when present)")
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--shortlist-k", type=int, default=0, help="If >0, unified multi-signal shortlist (top-K logp U consensus U fp_cos) for fast ~7x verifier reranking")
    ap.add_argument("--ring-track", action="store_true", help="Enable O(1) SMILES ring-closure & bracket tracking mask")
    ap.add_argument("--dense-bands", action="store_true", help="Enable 16-view dense calibrated threshold sweep across [0.45*k*, 1.35*k*] + cross-view consensus")
    ap.add_argument("--canonical-logp", action="store_true", help="Rescore shortlisted candidates under identical canonical soft-FP+LivePeak posterior log P_AR(y|S,F)")
    ap.add_argument("--refine-top-k", type=int, default=0, help="If >0, run Round-2 UniMS-Refine attribution-guided formula-exact local isomer refinement on Top-K drafts")
    ap.add_argument("--refine-max-cands", type=int, default=24, help="Max novel refined isomers to verify with unified MaxSim+SimLoRA+AR-LogP")
    ap.add_argument("--val-tune-mols", type=int, default=0, help="If >0, tune fusion weights on N unique molecules from full val fold (e.g. 500) instead of 84-mol val_debug_500")
    ap.add_argument("--frozen-weights", type=str, default="", help="Optional comma-separated 5-signal weights (ret,sim,fp,freq,logp) to skip val weight search")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-candidates", default="", metavar="PATH",
                    help="Write gzip-compressed per-query tables (.pt or .pkl) and fixed Top-10 slots")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()
    if not math.isfinite(args.formula_temp) or args.formula_temp < 1e-3:
        ap.error("--formula-temp must be finite and >= 1e-3")
    if not math.isfinite(args.formula_prior_weight):
        ap.error("--formula-prior-weight must be finite")
    reencode = args.unknown_formula and args.unknown_reencode_hypotheses
    prior_weight = args.formula_prior_weight if reencode else 0.

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ws = Path(args.workspace)
    data_root = Path(args.data_root)

    tok_path = ws / "data_cache/smiles_bpe_2048.json"
    tok = SafeBPETokenizer.load(tok_path)
    v_atoms = torch.from_numpy(tok.compute_vocab_heavy_atom_table()).to(device)
    pd_np, pm_np = compute_vocab_paren_tables(tok)
    p_delta = torch.from_numpy(pd_np).to(device)
    p_min = torch.from_numpy(pm_np).to(device)
    r_tabs = {k: torch.from_numpy(v).to(device) for k, v in compute_vocab_ring_tables(tok).items()} if args.ring_track else None

    rows = load_massspecgym_tsv(data_root / "msgym/MassSpecGym1.5.tsv")
    train_rows = [r for r in rows if r["fold"].strip() == "train"]
    bit_a, bit_b = _fit_train_active_bit_rule(train_rows)
    print(f"[MultiBand-AR] Train-fitted active ECFP4 bit rule: k*(H) = {bit_a:.3f} * H + {bit_b:.2f}", flush=True)

    need_panels = (args.eval_fold == "val_confirm_3k") or (not args.frozen_weights.strip() and args.val_tune_mols <= 0)
    panels = json.loads((ws / "data_cache/val_panels.json").read_text()) if need_panels else {}
    if args.eval_fold == "test":
        fold_rows = [r for r in rows if r["fold"].strip() == "test"]
    elif args.eval_fold == "val":
        fold_rows = [r for r in rows if r["fold"].strip() == "val"]
    else:
        confirm_ids = set(panels["val_confirm_3k"])
        fold_rows = [r for r in rows if r["fold"].strip() == "val" and r["identifier"].strip() in confirm_ids]
    if args.all_spectra:
        if args.max_spectra_per_mol > 0:
            per_ik: Dict[str, int] = defaultdict(int)
            capped = []
            for r in fold_rows:
                ik = inchikey14(r["smiles"].strip())
                if not ik:
                    continue
                if per_ik[ik] < args.max_spectra_per_mol:
                    per_ik[ik] += 1
                    capped.append(r)
            fold_rows = capped
        conf_rows = fold_rows[: args.max_confirm_mols] if args.max_confirm_mols > 0 else fold_rows
    else:
        conf_rows = _stratified_unique_rows(fold_rows, args.max_confirm_mols)

    if not args.frozen_weights.strip():
        if args.val_tune_mols > 0:
            val_src = [r for r in rows if r["fold"].strip() == "val"]
            if args.eval_fold == "val_confirm_3k":
                excl_iks = {inchikey14(r["smiles"].strip()) for r in conf_rows}
                val_src = [r for r in val_src if inchikey14(r["smiles"].strip()) not in excl_iks]
            dbg_rows = _stratified_unique_rows(val_src, args.val_tune_mols)
        else:
            debug_ids = set(panels["val_debug_500"])
            dbg_rows = _stratified_unique_rows(
                [r for r in rows if r["fold"].strip() == "val" and r["identifier"].strip() in debug_ids], 0,
            )
    else:
        dbg_rows = []

    _audit_formulas(dbg_rows + conf_rows)
    ckpt_sha256 = sha256_file(args.ckpt)
    model = _load_unified_ar_model(args.ckpt, device)
    ranker = getattr(model, "isomer_ranker", None)  # Retain only the small head when sharding generation.
    if args.use_isomer_ranker and ranker is None:
        ap.error("--use-isomer-ranker requires a checkpoint with an embedded isomer_ranker")
    conf_inputs = _inference_rows(conf_rows)
    if args.shuffle_spectrum_control and len(conf_inputs) >= 2:
        # Matched shuffled-spectrum control: preserve formula, precursor_mz, adduct & metadata,
        # replace ONLY fragment peaks (mzs, intensities) with nearest-precursor_mz spectrum of a DIFFERENT IK14!
        q_iks = [inchikey14(r["smiles"].strip()) for r in conf_rows]
        by_adduct: Dict[str, List[Tuple[float, int]]] = defaultdict(list)
        for idx_q, r_in in enumerate(conf_inputs):
            by_adduct[(r_in.get("adduct") or "").strip()].append((float(r_in["precursor_mz"]), idx_q))
        for ad_k in by_adduct:
            by_adduct[ad_k].sort(key=lambda t: (t[0], t[1]))
        orig_peaks = [(r_in["mzs"], r_in["intensities"]) for r_in in conf_inputs]
        swapped = 0
        for ad_k, arr in by_adduct.items():
            mzs_a = [t[0] for t in arr]
            idxs_a = [t[1] for t in arr]
            n_a = len(arr)
            for pos, (pmz_q, qi) in enumerate(arr):
                ik_q = q_iks[qi]
                best_j, best_d = None, float("inf")
                for step_off in range(1, n_a):
                    found_any = False
                    for cand_p in (pos - step_off, pos + step_off):
                        if 0 <= cand_p < n_a:
                            found_any = True
                            cj = idxs_a[cand_p]
                            if q_iks[cj] != ik_q:
                                d = abs(mzs_a[cand_p] - pmz_q)
                                if d < best_d:
                                    best_d, best_j = d, cj
                    if best_j is not None:
                        break
                    if not found_any:
                        break
                if best_j is not None:
                    conf_inputs[qi]["mzs"], conf_inputs[qi]["intensities"] = orig_peaks[best_j]
                    swapped += 1
        print(f"[ShuffleControl] Swapped fragment spectra for {swapped}/{len(conf_inputs)} queries (nearest-m/z, same adduct, distinct IK14)", flush=True)
    generation_options = dict(
        total_draws=args.draws, known_formula=not args.unknown_formula, temperature=args.temperature,
        base_seed=args.seed, vocab_ring_tables=r_tabs, shortlist_k=args.shortlist_k,
        dense_bands=args.dense_bands, canonical_logp=args.canonical_logp,
        refine_top_k=args.refine_top_k, refine_max_cands=args.refine_max_cands,
        unknown_reencode_hypotheses=reencode, formula_temp=args.formula_temp,
    )

    # 1. Tune 5-signal reranking weights strictly on val (or use explicitly frozen weights)!
    if args.frozen_weights.strip():
        parts = [float(x.strip()) for x in args.frozen_weights.split(",")]
        assert len(parts) == 5, f"--frozen-weights must have 5 floats, got {args.frozen_weights}"
        best_w = tuple(parts)
        print(f"[FrozenWeights] Using explicitly frozen unified weights (ret, sim, fp, freq, logp) = {best_w}", flush=True)
    else:
        print(f"[MultiBand-AR] Generating & scoring {len(dbg_rows)} val unique mols (draws={args.draws}, known_f={not args.unknown_formula}, shortlist_k={args.shortlist_k}, ring_track={args.ring_track}, dense_bands={args.dense_bands})...", flush=True)
        dbg = _generate_and_score_queries(
            model, tok, _inference_rows(dbg_rows), device, v_atoms, p_delta, p_min, bit_a, bit_b, **generation_options,
        )

        _attach_targets(dbg, dbg_rows)
        tuning_tani_cache = {}
        # Search strictly unified physics+likelihood combinations (gentle physics weights preserve AR-LogP Top-1 while lifting Tani/MCES!)
        grid = [
            (0.25, 0.25, 0.15, 0.0, 1.5),
            (0.3, 0.3, 0.2, 0.0, 1.5),
            (0.4, 0.4, 0.25, 0.0, 1.5),
            (0.5, 0.5, 0.3, 0.0, 1.5),
            (0.6, 0.5, 0.4, 0.1, 1.5),
            (0.8, 0.6, 0.5, 0.1, 1.5),
            (0.8, 0.6, 1.0, 0.2, 1.5),
            (1.0, 0.8, 0.8, 0.0, 1.5),
            (1.2, 1.0, 0.8, 0.0, 1.5),
            (1.2, 1.2, 0.8, 0.0, 1.8),
            (1.5, 1.0, 0.8, 0.0, 1.5),
        ]
        best_w, best_sc = grid[0], -1.0
        for w in grid:
            ev = _rank_and_eval(
                dbg, w, compute_mces_flag=False, shortlist_k=args.shortlist_k,
                include_refined=False, use_canon_logp=args.canonical_logp,
                tanimoto_pair_cache=tuning_tani_cache, formula_prior_weight=prior_weight,
            )
            sc = ev["top1_acc"] + 0.3 * ev["top10_acc"] + 0.2 * ev["top1_tanimoto"]
            if sc > best_sc:
                best_sc, best_w = sc, w
        del dbg, tuning_tani_cache
        print(f"[ValTune n={len(dbg_rows)}] Best frozen unified weights (ret, sim, fp, freq, logp) = {best_w} (score={best_sc:.4f})", flush=True)

    # 2. Evaluate strictly FROZEN weights + progressive unified ablation on target held-out fold!
    n_gpus = min(max(int(args.gpus), 1), torch.cuda.device_count() if torch.cuda.is_available() else 1)
    unit = "spectra" if args.all_spectra else "unique mols"
    print(f"[MultiBand-AR] Generating & scoring {len(conf_rows)} {args.eval_fold} {unit} (draws={args.draws}, gpus={n_gpus})...", flush=True)
    gen_start = time.perf_counter()
    if n_gpus > 1:
        del model
        torch.cuda.empty_cache()
        import torch.multiprocessing as mp
        ctx = mp.get_context("spawn")
        shards_in = [conf_inputs[g::n_gpus] for g in range(n_gpus)]
        with ctx.Pool(processes=n_gpus) as pool:
            futs = [
                pool.apply_async(
                    _gpu_shard_worker,
                    (
                        g, args.ckpt, str(tok_path), shards_in[g], bit_a, bit_b,
                        args.draws, (not args.unknown_formula), args.temperature, args.seed,
                        args.ring_track, args.shortlist_k, args.dense_bands, args.canonical_logp,
                        args.refine_top_k, args.refine_max_cands, reencode, args.formula_temp,
                    ),
                )
                for g in range(n_gpus)
            ]
            shards_out = [f.get() for f in futs]
        conf = _merge_gpu_shards(shards_out, len(conf_rows), args.draws, (not args.unknown_formula))
    else:
        conf = _generate_and_score_queries(
            model, tok, conf_inputs, device, v_atoms, p_delta, p_min, bit_a, bit_b, **generation_options,
        )

    post_start = time.perf_counter()
    gen_sec = post_start - gen_start
    _attach_targets(conf, conf_rows)
    # Each ablation entry: (name, weights, include_refined, use_canon_logp, compute_mces)
    ablation_specs = [
        ("1_ar_logp_only", (0.0, 0.0, 0.0, 0.0, 1.0), False, False, True),
    ]
    if args.canonical_logp:
        ablation_specs.append(("1b_canonical_ar_logp", (0.0, 0.0, 0.0, 0.0, 1.0), False, True, False))
    ablation_specs.extend([
        ("2_plus_consensus", (0.0, 0.0, 0.0, 0.3, 1.0), False, args.canonical_logp, False),
        ("3_plus_fp_posterior", (0.0, 0.0, 1.0, 0.0, 1.2), False, args.canonical_logp, True),
        ("4_plus_inverse_maxsim", (1.5, 0.0, 1.0, 0.0, 1.2), False, args.canonical_logp, False),
        ("5_full_unified_5signal", best_w, False, args.canonical_logp, True),
    ])
    # Keep the full model's active pool even when the last verifier weight becomes zero.
    full_split = args.shortlist_k > 0 and bool(best_w[0] or best_w[1] or args.canonical_logp)
    for name, w in _leave_one_out(best_w):
        ablation_specs.append((name, w, False, args.canonical_logp, True))
    if args.refine_top_k > 0 and args.refine_max_cands > 0 and not args.unknown_formula:
        if not args.canonical_logp:
            # Pure apples-to-apples Round-1 canonical-logP baseline before adding Round-2 UniMS-Refine!
            ablation_specs.append(("5b_unified_canon_logp", best_w, False, True, True))
        ablation_specs.append(("6_plus_unims_refine", best_w, True, True, True))
    native_arm = "6_unified_isomer_ranker"
    if ranker is not None:
        ablation_specs.append((native_arm, (), False, False, True))
    confirm_res = {}
    mces_cache, tani_cache = {}, {}
    export_keys = {"5_full_unified_5signal": "full_score", "6_plus_unims_refine": "refined_score"}
    export_keys[native_arm] = "ranker_score"
    ranker_meta = [dict(r, known_formula=not args.unknown_formula) for r in conf_inputs] if ranker else None
    for name, w, inc_ref, use_clp, do_mces in ablation_specs:
        arm_prior = prior_weight if name == "5_full_unified_5signal" or name.startswith("full_minus_") else 0.
        ev = _rank_and_eval(
            conf, w, compute_mces_flag=do_mces, shortlist_k=args.shortlist_k,
            include_refined=inc_ref, use_canon_logp=use_clp,
            mces_pair_cache=mces_cache, tanimoto_pair_cache=tani_cache,
            split_pool=full_split if name.startswith("full_minus_") else None,
            export_key=export_keys.get(name) if (args.save_candidates or (args.unknown_formula and name == "5_full_unified_5signal")) else None,
            formula_prior_weight=arm_prior, ranker=ranker if name == native_arm else None,
            query_meta=ranker_meta,
        )
        confirm_res[name] = {
            "weights": list(w),
            "include_refined": inc_ref,
            "use_canon_logp": use_clp,
            "metrics": ev,
        }
        if reencode:
            confirm_res[name]["formula_prior_weight"] = arm_prior
        mces_s = f" MCES={ev['top1_mces']:.2f}" if "top1_mces" in ev else ""
        print(
            f"  [{args.eval_fold} | {name:24s}] Top1={100*ev['top1_acc']:.2f}% Top10={100*ev['top10_acc']:.2f}% "
            f"RawHit={100*ev['raw_hit_any']:.2f}% Tani={ev['top1_tanimoto']:.4f}{mces_s} "
            f"Valid={100*ev['raw_validity']:.1f}% Form={100*ev['raw_formula_match']:.1f}%",
            flush=True,
        )

    if args.save_candidates:
        _save_candidates(args.save_candidates, conf_rows, conf, best_w, ckpt_sha256, not args.unknown_formula)
    report = {
        "ckpt": args.ckpt,
        "ckpt_sha256": ckpt_sha256,
        "ckpt_sha256_16": ckpt_sha256[:16],
        "gen_sec": gen_sec,
        "post_eval_sec": time.perf_counter() - post_start,
        "eval_fold": args.eval_fold,
        "all_spectra": bool(args.all_spectra),
        "shuffle_spectrum_control": bool(args.shuffle_spectrum_control),
        "known_formula": not args.unknown_formula,
        "draws": args.draws,
        "n_confirm_mols": len(conf_rows),
        "train_bit_rule": {"a": bit_a, "b": bit_b},
        "frozen_weights_from_debug": list(best_w),
        "unk_form_recall_confirm": conf["unk_form_recall"],
        "confirm_3k_ablation": confirm_res,
        "elapsed_confirm_sec": conf["elapsed_sec"],
    }
    if args.unknown_formula:
        metrics = confirm_res["5_full_unified_5signal"]["metrics"]
        n_q = max(len(conf_rows), 1)
        f_flags = conf.get("unk_form_hit_flags") or [False] * len(conf_rows)
        top10_slots = conf.get("full_score_top10") or [[] for _ in conf_rows]
        n_f = n_raw_in_f = n_sl_in_f = n_t10_in_sl = n_t1_in_sl = n_sl_all = n_off_form_raw = 0
        for f_ok, ik, items, slots in zip(f_flags, conf["true_iks"], conf["cand_tables"], top10_slots):
            in_raw = any(x["inchikey14"] == ik for x in items)
            in_sl = any(x["inchikey14"] == ik and x.get("in_shortlist") for x in items)
            slot_iks = [inchikey14(s) if s else None for s in slots]
            in_t10 = bool(ik and ik in slot_iks[:10])
            in_t1 = bool(ik and slot_iks and slot_iks[0] == ik)
            n_sl_all += int(in_sl)
            if f_ok:
                n_f += 1
                if in_raw:
                    n_raw_in_f += 1
                    if in_sl:
                        n_sl_in_f += 1
                        if in_t10:
                            n_t10_in_sl += 1
                            if in_t1:
                                n_t1_in_sl += 1
            elif in_raw:
                n_off_form_raw += 1
        report.update(unknown_reencode_hypotheses=reencode, formula_prior_weight=prior_weight,
                      formula_temp=args.formula_temp)
        report["unk_recall_cascade"] = {
            # Strictly nested monotonic cascade (formula_in_topH >= raw_hit_in_topH >= shortlist_hit_in_topH >= top10_in_shortlist >= top1_in_shortlist)
            "formula_in_topH": n_f / n_q,
            "raw_hit_in_topH": n_raw_in_f / n_q,
            "shortlist_hit_in_topH": n_sl_in_f / n_q,
            "top10_in_shortlist": n_t10_in_sl / n_q,
            "top1_in_shortlist": n_t1_in_sl / n_q,
            # Overall non-nested summary metrics (including off-formula rescues)
            "raw_hit_any": metrics["raw_hit_any"],
            "shortlist_hit": n_sl_all / n_q,
            "top10_acc": metrics["top10_acc"],
            "top1_acc": metrics["top1_acc"],
            "off_formula_raw_hit": n_off_form_raw / n_q,
        }
    save_json(report, args.out)
    print(f"[MultiBand-AR] Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
