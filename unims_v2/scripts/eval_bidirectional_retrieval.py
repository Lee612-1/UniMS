"""Unified Bidirectional Retrieval Evaluation (Inverse MaxSim + Internal Forward Exact-Mass Simulation).

Evaluates UniMS 2.0's core bidirectional synergy using ONE unified checkpoint (zero external tools):
  1. Stage 1 (Inverse): Score all candidates with spectrum-blind Peak<->Atom MaxSim (`s_ret`).
  2. Stage 2 (Forward): Simulate exact-mass MS/MS spectra for the Top-K_rerank candidates (e.g. K=25 for Mass,
     all candidates for Formula) using the SAME model's internal FragmentSimulationHead (`s_sim`).
  3. Bidirectional Fusion: Combine within-query z-normalized `alpha * z(s_ret) + (1 - alpha) * z(s_sim)`
     (with `alpha` tuned strictly on `val_debug_500` and FROZEN on held-out `val_confirm_3k`!).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pickle
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

from unims_v2.chem import formula_to_vector, inchikey14, mol_formula, mol_from_smiles, morgan_fp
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
from unims_v2.data.manifests import load_massspecgym_tsv, save_json
from unims_v2.evaluator import evaluate_retrieval_predictions
from unims_v2.fragments import N_DH, extract_fragments, fragment_ion_masses
from unims_v2.models.mol_encoder import collate_mol_graphs, featurize_mol_graph
from unims_v2.models.retrieval import MaxSimRetrievalHead
from unims_v2.models.unims import UniMS2, UniMS2Config, load_unims2_checkpoint
from unims_v2.spectra import (
    SUBFORMULA_FEAT_DIM,
    annotate_peaks_subformula,
    official_bin_indices,
    parse_peak_csv,
    select_and_featurize_peaks,
    simulation_reference_peaks,
    sparse_binned_spectrum,
    sparse_cosine_and_js,
)


def _featurize_worker(args: Tuple[str, int, int]) -> Tuple[str, Optional[Dict[str, object]]]:
    from rdkit import Chem as _Chem

    smi, max_cuts, max_frags = args
    mol = mol_from_smiles(smi)
    if mol is None or mol.GetNumAtoms() == 0:
        return smi, None
    cmol = _Chem.MolFromSmiles(_Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False))
    if cmol is not None and cmol.GetNumAtoms() > 0:
        mol = cmol
    g = featurize_mol_graph(mol)
    fr = extract_fragments(mol, max_cuts=max_cuts, max_fragments=max_frags)
    ion_h, feas_h = fragment_ion_masses(fr, adduct="[M+H]+")
    bins_h = np.full(ion_h.shape, -1, dtype=np.int32)
    if feas_h.any():
        bins_h[feas_h] = official_bin_indices(ion_h[feas_h]).astype(np.int32)
    ion_na, feas_na = fragment_ion_masses(fr, adduct="[M+Na]+")
    bins_na = np.full(ion_na.shape, -1, dtype=np.int32)
    if feas_na.any():
        bins_na[feas_na] = official_bin_indices(ion_na[feas_na]).astype(np.int32)
    return smi, {
        "graph": g,
        "n_atoms": fr.n_atoms,
        "frag_masks": fr.masks,
        "frag_depths": fr.cut_depths,
        "frag_base_masses": fr.base_masses.astype(np.float32),
        "frag_atom_counts": fr.atom_counts,
        "bins_h": bins_h,
        "feas_h": feas_h,
        "bins_na": bins_na,
        "feas_na": feas_na,
    }


def _graph_only_worker(smi: str) -> Tuple[str, Optional[Dict[str, np.ndarray]]]:
    from rdkit import Chem as _Chem

    mol = mol_from_smiles(smi)
    if mol is None or mol.GetNumAtoms() == 0:
        return smi, None
    cmol = _Chem.MolFromSmiles(_Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False))
    if cmol is not None and cmol.GetNumAtoms() > 0:
        mol = cmol
    return smi, featurize_mol_graph(mol)


@torch.no_grad()
def _score_panel(
    model: UniMS2,
    val_rows: List[Dict[str, str]],
    mass_cands: Dict[str, List[str]],
    form_cands: Dict[str, List[str]],
    mol_cache: Dict[str, Dict[str, object]],
    device: torch.device,
    topk_rerank: int = 32,
    workers: int = 24,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    N = len(val_rows)
    qids = [r["identifier"].strip() for r in val_rows]
    trues = [r["smiles"].strip() for r in val_rows]
    q_mass = [mass_cands[s] for s in trues]
    q_form = [form_cands[s] for s in trues]

    # 1. Encode all spectra:
    print(f"[3Way-Ret] Step 1/5: Encoding {N:,} spectra...", flush=True)
    #    - Mass pool ALWAYS uses strictly has_formula=False (0% formula leakage!)
    #    - Formula pool uses has_formula=True + internal subformula peaks when `use_formula_for_form_pool=True`
    #      (in MassSpecGym Formula Retrieval, all candidates share the given ground-truth formula!)
    use_sf = bool(model.cfg.use_subform)
    spec_projs_mass: List[torch.Tensor] = []
    spec_projs_form: List[torch.Tensor] = []
    fp_preds_mass: List[np.ndarray] = []
    fp_preds_form: List[np.ndarray] = []
    q_conds: List[Tuple[int, int, int, str]] = []
    q_ref_sparse: List[Tuple[np.ndarray, np.ndarray]] = []
    for st in range(0, N, 128):
        ch = val_rows[st : st + 128]
        pfs, pmzs, ads, ins, ces, fvecs, sfs = [], [], [], [], [], [], []
        for r in ch:
            mz, it = parse_peak_csv(r["mzs"], r["intensities"])
            pf, pm = select_and_featurize_peaks(mz, it, float(r["precursor_mz"]))
            pfs.append(pf); pmzs.append(pm)
            ad_str = (r.get("adduct") or "[M+H]+").strip()
            ad_id = ADDUCT_TO_ID.get(ad_str, ADDUCT_UNK_ID)
            inorm = normalize_instrument(r.get("instrument_type"))
            in_id = INSTRUMENT_TO_ID.get(inorm, INSTRUMENT_UNK_ID) if inorm else INSTRUMENT_UNK_ID
            ce_raw = r.get("collision_energy")
            ce_v = float(ce_raw) if (ce_raw is not None and str(ce_raw).strip() not in ("", "nan", "None")) else None
            ce_id = ce_to_bin(ce_v)
            ads.append(ad_id); ins.append(in_id); ces.append(ce_id)
            q_conds.append((ad_id, in_id, ce_id, ad_str))
            rmz, rint = simulation_reference_peaks(mz, it)
            q_ref_sparse.append(sparse_binned_spectrum(rmz, rint))
            fm_s = (r.get("formula") or "").strip() or (mol_formula(mol_from_smiles(r["smiles"].strip())) or "")
            fv_np, _ = formula_to_vector(fm_s)
            fvecs.append(fv_np)
            sfs.append(annotate_peaks_subformula(pm, fv_np, adduct=ad_str) if use_sf else None)
        B = len(ch); mp_l = max(len(x) for x in pmzs)
        pf_t = torch.zeros((B, mp_l, pfs[0].shape[1]), device=device)
        pm_t = torch.zeros((B, mp_l), device=device)
        mk_t = torch.zeros((B, mp_l), dtype=torch.bool, device=device)
        sf_t = torch.zeros((B, mp_l, SUBFORMULA_FEAT_DIM), device=device) if use_sf else None
        for i in range(B):
            L = len(pmzs[i]); pf_t[i, :L] = torch.from_numpy(pfs[i]); pm_t[i, :L] = torch.from_numpy(pmzs[i]); mk_t[i, :L] = True
            if sf_t is not None and sfs[i] is not None:
                sf_t[i, :L] = torch.from_numpy(sfs[i])
        ad_t = torch.tensor(ads, device=device)
        in_t = torch.tensor(ins, device=device)
        ce_t = torch.tensor(ces, device=device)
        fv_t = torch.stack([torch.from_numpy(x) for x in fvecs]).to(device)
        hf_t = (fv_t.sum(dim=-1) > 0)
        use_fp_lora = bool(getattr(model.cfg, "use_spec_fp_lora", False))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            so_m = model.encode_spectrum(pf_t, pm_t, mk_t, ad_t, in_t, ce_t, for_fp=False)
            sp_m = model.retrieval_head.project_spec(so_m["peak_emb"], mk_t).cpu()
            so_m_fp = model.encode_spectrum(pf_t, pm_t, mk_t, ad_t, in_t, ce_t, for_fp=True) if use_fp_lora else so_m
            fp_m = torch.sigmoid(so_m_fp["fp_logits"].float()).cpu().numpy()
            if use_sf:
                so_f = model.encode_spectrum(pf_t, pm_t, mk_t, ad_t, in_t, ce_t, formula_vec=fv_t, has_formula=hf_t, subform_feats=sf_t, for_fp=False)
                sp_f = model.retrieval_head.project_spec(so_f["peak_emb"], mk_t).cpu()
                so_f_fp = model.encode_spectrum(pf_t, pm_t, mk_t, ad_t, in_t, ce_t, formula_vec=fv_t, has_formula=hf_t, subform_feats=sf_t, for_fp=True) if use_fp_lora else so_f
                fp_f = torch.sigmoid(so_f_fp["fp_logits"].float()).cpu().numpy()
            else:
                sp_f, fp_f = sp_m, fp_m
        for i in range(B):
            L = len(pmzs[i])
            spec_projs_mass.append(sp_m[i, :L])
            spec_projs_form.append(sp_f[i, :L])
            fp_preds_mass.append(fp_m[i])
            fp_preds_form.append(fp_f[i])

    # 2. Direct MaxSim encoding over all unique candidates (strictly canonical & spectrum-blind!)
    uniq_all = sorted({c for cl in (q_mass + q_form) for c in cl})
    need_g = [s for s in uniq_all if s not in mol_cache]
    print(f"[3Way-Ret] Step 2/5: Graph featurization & MaxSim over {len(uniq_all):,} unique candidates ({len(need_g):,} uncached)...", flush=True)
    g_map: Dict[str, Dict[str, np.ndarray]] = {s: mol_cache[s]["graph"] for s in uniq_all if s in mol_cache}
    if need_g:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers) as pool:
            for s, g in pool.imap(_graph_only_worker, need_g, chunksize=256):
                if g is not None:
                    g_map[s] = g

    cand_proj: Dict[str, torch.Tensor] = {}
    items_g = list(g_map.items())
    for st in range(0, len(items_g), 256):
        sub = items_g[st : st + 256]
        gb = {k: v.to(device) for k, v in collate_mol_graphs([g for _, g in sub]).items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ha, _ = model.encode_molecule(**gb)
            mp_t = model.retrieval_head.project_mol(ha, gb["atom_mask"]).cpu()
        for i, (cs, g) in enumerate(sub):
            cand_proj[cs] = mp_t[i, : len(g["atomic_nums"])]

    def _maxsim_pool(cands_per_q: List[List[str]], s_projs: List[torch.Tensor]) -> List[np.ndarray]:
        out_sc = []
        for i, cl in enumerate(cands_per_q):
            s = s_projs[i].to(device).unsqueeze(0)
            sm = torch.ones((1, s.shape[1]), dtype=torch.bool, device=device)
            embs = [cand_proj.get(c) for c in cl]
            K = len(cl)
            max_a = max((e.shape[0] for e in embs if e is not None), default=1)
            mt = torch.zeros((K, max_a, s.shape[-1]), device=device)
            mm = torch.zeros((K, max_a), dtype=torch.bool, device=device)
            for j, e in enumerate(embs):
                if e is not None:
                    mt[j, : e.shape[0]] = e.to(device); mm[j, : e.shape[0]] = True
            sc = MaxSimRetrievalHead.pairwise_maxsim(s, sm, mt, mm)[0].cpu().numpy()
            out_sc.append(np.array([float(sc[j]) if embs[j] is not None else -1e9 for j in range(K)], dtype=np.float64))
        return out_sc

    ret_mass_sc = _maxsim_pool(q_mass, spec_projs_mass)
    ret_form_sc = _maxsim_pool(q_form, spec_projs_form)

    # 3. Collect Top-K_rerank Mass candidates + Top-K_rerank (or ALL if <= 256) Formula candidates for Forward Simulation!
    cond_to_cands: Dict[Tuple[int, int, int, str], Set[str]] = defaultdict(set)
    mass_rerank_idx: List[np.ndarray] = []
    form_rerank_idx: List[np.ndarray] = []
    for i in range(N):
        cond = q_conds[i]
        # Top-K_rerank by Direct MaxSim for Mass pool
        k_m = min(topk_rerank, len(q_mass[i]))
        idx_m = np.argsort(-ret_mass_sc[i])[:k_m]
        mass_rerank_idx.append(idx_m)
        for j in idx_m:
            cond_to_cands[cond].add(q_mass[i][int(j)])
        # Top-K_rerank (up to 64) by Direct MaxSim for Formula pool
        k_f = min(max(topk_rerank, 64), len(q_form[i]))
        idx_f = np.argsort(-ret_form_sc[i])[:k_f]
        form_rerank_idx.append(idx_f)
        for j in idx_f:
            cond_to_cands[cond].add(q_form[i][int(j)])

    max_cuts = int(getattr(model.cfg, "sim_max_cuts", 2))
    max_frags = int(getattr(model.cfg, "sim_max_frags", 192))
    uniq_sim = sorted({c for cs in cond_to_cands.values() for c in cs})
    need_sim = [s for s in uniq_sim if s not in mol_cache]
    print(f"[3Way-Ret] Step 3/5: 3-cut DAG featurization over {len(uniq_sim):,} rerank candidates ({len(need_sim):,} uncached)...", flush=True)
    sim_feat_cache: Dict[str, Dict[str, object]] = {s: mol_cache[s] for s in uniq_sim if s in mol_cache}
    if need_sim:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers) as pool:
            for s, item in pool.imap(_featurize_worker, [(x, max_cuts, max_frags) for x in need_sim], chunksize=64):
                if item is not None:
                    sim_feat_cache[s] = item

    # 4. Run internal Forward Exact-Mass Simulator once per unique (candidate, condition)!
    print(f"[3Way-Ret] Step 4/5: Forward exact-mass simulation over {sum(len(v) for v in cond_to_cands.values()):,} (cand, cond) pairs...", flush=True)
    sim_pred_sparse: Dict[Tuple[str, Tuple[int, int, int, str]], Tuple[np.ndarray, np.ndarray]] = {}
    for cond, cset in cond_to_cands.items():
        ad_id, in_id, ce_id, ad_str = cond
        if ad_str not in ("[M+H]+", "[M+Na]+"):
            # Unsupported adduct for cached fragment ion bins: gracefully skip sim rerank (falls back to MaxSim + FP)
            continue
        is_na = (ad_str == "[M+Na]+")
        C_ion = 2 * N_DH if is_na else N_DH
        valid_items = [(c, sim_feat_cache[c]) for c in sorted(cset) if c in sim_feat_cache]
        for st in range(0, len(valid_items), 128):
            sub = valid_items[st : st + 128]
            K = len(sub)
            gb = {k: v.to(device) for k, v in collate_mol_graphs([x[1]["graph"] for x in sub]).items()}
            max_f = max(len(x[1]["frag_depths"]) for x in sub)
            max_a = gb["atom_mask"].shape[1]
            fm = torch.zeros((K, max_f, max_a), dtype=torch.bool, device=device)
            fv = torch.zeros((K, max_f), dtype=torch.bool, device=device)
            fd = torch.zeros((K, max_f), dtype=torch.long, device=device)
            fmn = torch.zeros((K, max_f), dtype=torch.float32, device=device)
            fmf = torch.zeros((K, max_f), dtype=torch.float32, device=device)
            faf = torch.zeros((K, max_f), dtype=torch.float32, device=device)
            fip = torch.zeros((K, max_f), dtype=torch.float32, device=device)
            feas_t = torch.zeros((K, max_f, C_ion), dtype=torch.bool, device=device)
            for bi, (_, mc) in enumerate(sub):
                fl, al = len(mc["frag_depths"]), mc["n_atoms"]
                fm[bi, :fl, :al] = torch.from_numpy(mc["frag_masks"])
                fv[bi, :fl] = True
                fd[bi, :fl] = torch.from_numpy(mc["frag_depths"].astype(np.int64))
                bm = mc["frag_base_masses"]
                pm = float(bm[0])
                fmn[bi, :fl] = torch.from_numpy((bm / 1005.0).astype(np.float32))
                fmf[bi, :fl] = torch.from_numpy((bm / max(pm, 1.0)).astype(np.float32))
                faf[bi, :fl] = torch.from_numpy((mc["frag_atom_counts"] / max(al, 1)).astype(np.float32))
                fip[bi, 0] = 1.0
                fe_arr = mc["feas_na"] if is_na else mc["feas_h"]
                feas_t[bi, :fl, : fe_arr.shape[1]] = torch.from_numpy(fe_arr)
            ad_t = torch.full((K,), ad_id, dtype=torch.long, device=device)
            in_t = torch.full((K,), in_id, dtype=torch.long, device=device)
            ce_t = torch.full((K,), ce_id, dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ha, hg = model.encode_molecule(**gb, adduct_id=ad_t, inst_id=in_t, ce_bin=ce_t)
                pi = model.sim_head(
                    ha, hg, fm, fv, fd, fmn, fmf, faf, fip, ad_t, in_t, ce_t, feas_t,
                    atom_mask=gb["atom_mask"], bond_mat=gb["bond_mat"], atomic_nums=gb["atomic_nums"],
                ).cpu().numpy()
            for bi, (cs, mc) in enumerate(sub):
                fl = len(mc["frag_depths"])
                fe_arr = mc["feas_na"] if is_na else mc["feas_h"]
                bn_arr = mc["bins_na"] if is_na else mc["bins_h"]
                p_i = pi[bi, :fl, : fe_arr.shape[1]]
                keep = fe_arr & (p_i > 1e-4) & (bn_arr >= 0)
                if keep.any():
                    bins_k = bn_arr[keep]
                    vals_k = p_i[keep]
                    # Aggregate max/sum per bin cleanly
                    uniq_b, inv = np.unique(bins_k, return_inverse=True)
                    agg_v = np.zeros(len(uniq_b), dtype=np.float32)
                    np.add.at(agg_v, inv, vals_k)
                    sim_pred_sparse[(cs, cond)] = (uniq_b, agg_v)
                else:
                    sim_pred_sparse[(cs, cond)] = (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32))

    # 5. Compute raw sim scores AND internal FP posterior cosine on the rerank subsets
    print(f"[3Way-Ret] Step 5/5: Computing Morgan FPs ({len(uniq_sim):,} mols) & sparse cosine scores...", flush=True)
    cand_fp_cache: Dict[str, Tuple[np.ndarray, float]] = {}
    for s in uniq_sim:
        fp_u = morgan_fp(s, n_bits=4096, radius=2, as_numpy=True)
        if fp_u is not None:
            fv = fp_u.astype(np.float32)
            cand_fp_cache[s] = (fv, max(float(np.linalg.norm(fv)), 1e-8))

    def _sim_and_fp_scores(cands_per_q: List[List[str]], rr_idx: List[np.ndarray], fp_preds: List[np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        out_s, out_f = [], []
        for i, (cl, idxs) in enumerate(zip(cands_per_q, rr_idx)):
            cond = q_conds[i]
            tb, tv = q_ref_sparse[i]
            fp_q = fp_preds[i]
            q_norm = max(float(np.linalg.norm(fp_q)), 1e-8)
            arr_s = np.full(len(cl), np.nan, dtype=np.float64)
            arr_f = np.full(len(cl), np.nan, dtype=np.float64)
            for j in idxs:
                cs = cl[int(j)]
                pb, pv = sim_pred_sparse.get((cs, cond), (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)))
                arr_s[int(j)] = float(sparse_cosine_and_js(pb, pv, tb, tv)[0])
                c_fp = cand_fp_cache.get(cs)
                arr_f[int(j)] = float(np.dot(c_fp[0], fp_q) / (c_fp[1] * q_norm)) if c_fp is not None else 0.0
            out_s.append(arr_s)
            out_f.append(arr_f)
        return out_s, out_f

    sim_mass_sc, fp_mass_sc = _sim_and_fp_scores(q_mass, mass_rerank_idx, fp_preds_mass)
    sim_form_sc, fp_form_sc = _sim_and_fp_scores(q_form, form_rerank_idx, fp_preds_form)
    return {
        "qids": qids, "trues": trues,
        "q_mass": q_mass, "q_form": q_form,
        "ret_mass": ret_mass_sc, "sim_mass": sim_mass_sc, "fp_mass": fp_mass_sc, "rr_mass": mass_rerank_idx,
        "ret_form": ret_form_sc, "sim_form": sim_form_sc, "fp_form": fp_form_sc, "rr_form": form_rerank_idx,
        "elapsed_sec": time.perf_counter() - t0,
    }


def _subset_panel(data: Dict[str, object], idxs: List[int]) -> Dict[str, object]:
    """Slice a scored panel dict to a query subset (e.g. simulation_challenge == True) with zero re-scoring."""
    out: Dict[str, object] = {"elapsed_sec": data["elapsed_sec"]}
    for k in ("qids", "trues", "q_mass", "q_form", "ret_mass", "sim_mass", "fp_mass", "rr_mass", "ret_form", "sim_form", "fp_form", "rr_form"):
        if k in data and data[k] is not None:
            out[k] = [data[k][i] for i in idxs]
    return out


def _fuse_and_eval(data: Dict[str, object], pool: str, alpha: float, beta_fp: float = 0.0, with_ci: bool = False) -> Dict[str, object]:
    cands = data[f"q_{pool}"]
    r_sc = data[f"ret_{pool}"]
    s_sc = data[f"sim_{pool}"]
    f_sc = data.get(f"fp_{pool}")
    rr = data[f"rr_{pool}"]
    fused_all = []
    for i_q, (cl, rs, ss, idxs) in enumerate(zip(cands, r_sc, s_sc, rr)):
        out = np.full(len(cl), -1e9, dtype=np.float64)
        r_sub = rs[idxs]
        s_sub = ss[idxs]
        r_z = (r_sub - r_sub.mean()) / max(float(r_sub.std()), 1e-6)
        s_z = (s_sub - s_sub.mean()) / max(float(s_sub.std()), 1e-6)
        if beta_fp > 0.0 and f_sc is not None:
            fp_sub = f_sc[i_q][idxs]
            fp_z = (fp_sub - fp_sub.mean()) / max(float(fp_sub.std()), 1e-6)
            w_rem = max(1.0 - beta_fp, 0.0)
            f_sub = w_rem * (alpha * r_z + (1.0 - alpha) * s_z) + beta_fp * fp_z
        else:
            f_sub = alpha * r_z + (1.0 - alpha) * s_z
        base = float(f_sub.min()) - 10.0
        out[:] = base + (rs - rs.max()) * 1e-3
        out[idxs] = f_sub
        fused_all.append(out.tolist())
    clusters = [inchikey14(s) or f"Q_{i}" for i, s in enumerate(data["trues"])] if with_ci else None
    return evaluate_retrieval_predictions(data["qids"], data["trues"], cands, fused_all, ks=(1, 5, 20), clusters=clusters)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--topk-rerank", type=int, default=32)
    ap.add_argument("--eval-fold", type=str, choices=["val_confirm_3k", "test"], default="val_confirm_3k", help="Target held-out fold to evaluate (fusion weights ALWAYS frozen from val_debug_500!)")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ws = Path(args.workspace); data_root = Path(args.data_root)
    model, ck = load_unims2_checkpoint(args.ckpt, device)

    rows = load_massspecgym_tsv(data_root / "msgym/MassSpecGym1.5.tsv")
    panels = json.loads((ws / "data_cache/val_panels.json").read_text())
    val_dbg = [r for r in rows if r["fold"].strip() == "val" and r["identifier"].strip() in set(panels["val_debug_500"])]
    if args.eval_fold == "test":
        eval_rows = [r for r in rows if r["fold"].strip() == "test"]
    else:
        eval_rows = [r for r in rows if r["fold"].strip() == "val" and r["identifier"].strip() in set(panels["val_confirm_3k"])]
    mass_cands = json.loads((data_root / "msgym/MassSpecGym1.5_retrieval_candidates_mass.json").read_text())
    form_cands = json.loads((data_root / "msgym/MassSpecGym1.5_retrieval_candidates_formula.json").read_text())
    mc_cuts = int(getattr(model.cfg, "sim_max_cuts", 2))
    mc_frags = int(getattr(model.cfg, "sim_max_frags", 192))
    mc_path = ws / "data_cache" / f"mol_cache_c{mc_cuts}_f{mc_frags}_canon.pkl"
    if not mc_path.exists():
        mc_path = ws / "data_cache/mol_cache_c2_f192_canon.pkl"
    with open(mc_path, "rb") as f:
        mol_cache = pickle.load(f)
    if mc_path.name != f"mol_cache_c{mc_cuts}_f{mc_frags}_canon.pkl":
        mol_cache = {}  # Force fresh extraction at (mc_cuts, mc_frags) if cache mismatch!
    if args.eval_fold == "test":
        test_mc = ws / "data_cache" / f"mol_cache_test_c{mc_cuts}_f{mc_frags}_canon.pkl"
        if test_mc.exists():
            with open(test_mc, "rb") as f:
                mol_cache.update(pickle.load(f))
            print(f"[3Way-Ret] Merged prebuilt test mol cache {test_mc.name} (total={len(mol_cache):,} mols)", flush=True)

    # 1. Tune (alpha, beta_fp) strictly on val_debug_500!
    dbg = _score_panel(model, val_dbg, mass_cands, form_cands, mol_cache, device, topk_rerank=args.topk_rerank, workers=args.workers)
    best_a, best_3 = {}, {}
    for pool in ("mass", "form"):
        best_h, ba = -1.0, 0.5
        for a in (1.0, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.0):
            ev = _fuse_and_eval(dbg, pool, a, beta_fp=0.0)
            sc = ev["hit@1"] + 0.1 * ev["hit@5"]
            if sc > best_h:
                best_h, ba = sc, a
        best_a[pool] = ba
        best_h3, ba3, bb3 = -1.0, ba, 0.0
        for a in (0.85, 0.75, 0.65, 0.55, 0.45):
            for b in (0.0, 0.15, 0.25, 0.35, 0.45):
                ev = _fuse_and_eval(dbg, pool, a, beta_fp=b)
                sc3 = ev["hit@1"] + 0.1 * ev["hit@5"]
                if sc3 > best_h3:
                    best_h3, ba3, bb3 = sc3, a, b
        best_3[pool] = {"alpha": ba3, "beta_fp": bb3}
        h2_disp = _fuse_and_eval(dbg, pool, ba, beta_fp=0.0)["hit@1"]
        h3_disp = _fuse_and_eval(dbg, pool, ba3, beta_fp=bb3)["hit@1"]
        print(f"[Debug500] pool={pool:4s} | MaxSim={100*_fuse_and_eval(dbg,pool,1.0)['hit@1']:.2f}% | SimOnly={100*_fuse_and_eval(dbg,pool,0.0)['hit@1']:.2f}% | Bidir2(a={ba:.2f})={100*h2_disp:.2f}% | Unified3(a={ba3:.2f},b={bb3:.2f})={100*h3_disp:.2f}%", flush=True)

    # 2. Evaluate strictly FROZEN weights on target held-out fold (val_confirm_3k or full official test)!
    print(f"[3Way-Ret] Evaluating {len(eval_rows):,} queries on fold={args.eval_fold} with strictly frozen val_debug_500 weights...", flush=True)
    conf = _score_panel(model, eval_rows, mass_cands, form_cands, mol_cache, device, topk_rerank=args.topk_rerank, workers=args.workers)
    sim_idxs = [i for i, r in enumerate(eval_rows) if str(r.get("simulation_challenge", "")).strip().lower() == "true"]
    conf_sim = _subset_panel(conf, sim_idxs) if sim_idxs else None
    report = {
        "ckpt": args.ckpt,
        "eval_fold": args.eval_fold,
        "n_eval_queries": len(eval_rows),
        "topk_rerank": args.topk_rerank,
        "use_subform_for_formula_pool": bool(model.cfg.use_subform),
        "frozen_alpha_from_debug": best_a,
        "frozen_3way_from_debug": best_3,
        "confirm_3k": {
            "mass_direct_maxsim": _fuse_and_eval(conf, "mass", 1.0),
            "mass_sim_only_topk": _fuse_and_eval(conf, "mass", 0.0),
            "mass_bidirectional": _fuse_and_eval(conf, "mass", best_a["mass"]),
            "mass_unified_3way": _fuse_and_eval(conf, "mass", best_3["mass"]["alpha"], beta_fp=best_3["mass"]["beta_fp"]),
            "formula_direct_maxsim": _fuse_and_eval(conf, "form", 1.0),
            "formula_sim_only_topk": _fuse_and_eval(conf, "form", 0.0),
            "formula_bidirectional": _fuse_and_eval(conf, "form", best_a["form"]),
            "formula_unified_3way": _fuse_and_eval(conf, "form", best_3["form"]["alpha"], beta_fp=best_3["form"]["beta_fp"]),
        },
        "confirm_3k_sim_challenge": (
            {
                "n_queries": len(sim_idxs),
                "mass_direct_maxsim": _fuse_and_eval(conf_sim, "mass", 1.0),
                "mass_bidirectional": _fuse_and_eval(conf_sim, "mass", best_a["mass"]),
                "mass_unified_3way": _fuse_and_eval(conf_sim, "mass", best_3["mass"]["alpha"], beta_fp=best_3["mass"]["beta_fp"]),
                "formula_direct_maxsim": _fuse_and_eval(conf_sim, "form", 1.0),
                "formula_sim_only_topk": _fuse_and_eval(conf_sim, "form", 0.0),
                "formula_bidirectional": _fuse_and_eval(conf_sim, "form", best_a["form"]),
                "formula_unified_3way": _fuse_and_eval(conf_sim, "form", best_3["form"]["alpha"], beta_fp=best_3["form"]["beta_fp"]),
            }
            if conf_sim is not None else {}
        ),
        "elapsed_confirm_sec": conf["elapsed_sec"],
    }
    print(json.dumps(report, indent=2), flush=True)
    if args.out:
        save_json(report, args.out)


if __name__ == "__main__":
    main()
