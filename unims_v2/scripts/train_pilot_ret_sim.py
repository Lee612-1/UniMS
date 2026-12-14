"""Phase 1A/1B Joint Pilot: Spectral Encoder + MaxSim Retrieval + Compositional Bridge + Exact-Mass Simulation.

Trains cleanly on MassSpecGym train ONLY (strictly 0 val/test molecules in training or hard-decoy pools),
evaluates on molecule-disjoint `val_debug_500` and `val_confirm_3k` with real wall-clock timings,
and runs automated Spectrum-Blind + Shuffled-Spectrum audits!
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from unims_v2.chem import inchikey14, mol_from_smiles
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
from unims_v2.data.datasets import (
    PairedMSDataset,
    build_clean_train_pubchem_decoys,
    build_mol_feature_cache,
    collate_paired_ms,
)
from unims_v2.data.manifests import assert_zero_leakage, load_massspecgym_tsv, save_json
from unims_v2.evaluator import evaluate_retrieval_predictions, evaluate_simulation_predictions
from unims_v2.fragments import N_DH, extract_fragments, fragment_ion_masses
from unims_v2.models.mol_encoder import collate_mol_graphs, featurize_mol_graph
from unims_v2.models.retrieval import MaxSimRetrievalHead
from unims_v2.models.simulator import FragmentSimulationHead
from unims_v2.models.unims import UniMS2, UniMS2Config
from unims_v2.spectra import (
    official_bin_indices,
    parse_peak_csv,
    select_and_featurize_peaks,
    simulation_reference_peaks,
    sparse_binned_spectrum,
    sparse_cosine_and_js,
)
from unims_v2.tokenizer import SafeBPETokenizer


def _featurize_graph_only_worker(smi: str) -> Tuple[str, Optional[Dict[str, np.ndarray]]]:
    mol = mol_from_smiles(smi)
    if mol is None or mol.GetNumAtoms() == 0:
        return smi, None
    return smi, featurize_mol_graph(mol)


def _featurize_sim_cand_worker(args: Tuple[str, int, int]) -> Tuple[str, Optional[Dict[str, object]]]:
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
    return smi, {
        "graph": g,
        "n_atoms": fr.n_atoms,
        "frag_masks": fr.masks,
        "frag_depths": fr.cut_depths,
        "frag_base_masses": fr.base_masses.astype(np.float32),
        "frag_atom_counts": fr.atom_counts,
        "bins_h": bins_h,
        "feas_h": feas_h,
    }


def precompute_val_cand_graphs(
    val_rows: Sequence[Dict[str, str]],
    mass_cands: Dict[str, List[str]],
    form_cands: Dict[str, List[str]],
    mol_cache: Dict[str, Dict[str, object]],
    workers: int = 24,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Parallel precomputation of 2D graphs for all unique retrieval candidates across `val_rows`."""
    need: Set[str] = set()
    for r in val_rows:
        smi = r["smiles"].strip()
        for cs in mass_cands.get(smi, ()):
            if cs not in mol_cache:
                need.add(cs)
        for cs in form_cands.get(smi, ()):
            if cs not in mol_cache:
                need.add(cs)
    out: Dict[str, Dict[str, np.ndarray]] = {}
    uniq = sorted(need)
    if not uniq:
        return out
    if workers > 1 and len(uniq) > 256:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers) as pool:
            for cs, g in pool.imap(_featurize_graph_only_worker, uniq, chunksize=256):
                if g is not None:
                    out[cs] = g
    else:
        for cs in uniq:
            _, g = _featurize_graph_only_worker(cs)
            if g is not None:
                out[cs] = g
    return out


def _move_dict_to(d: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in d.items()}


def _build_train_hard_decoy_pools(
    train_rows: Sequence[Dict[str, str]],
    mol_cache: Dict[str, Dict[str, object]],
    holdout_iks: Set[str],
) -> Tuple[Dict[str, List[str]], Tuple[np.ndarray, List[str]]]:
    """Build strictly train-only isomeric (formula) and isobaric (parent mass) hard decoy indices."""
    formula_to_smis: Dict[str, Set[str]] = defaultdict(set)
    smi_to_mass: Dict[str, float] = {}
    seen_iks = set()

    for r in train_rows:
        smi = r["smiles"].strip()
        mc = mol_cache.get(smi)
        if mc is None:
            continue
        ik = mc["inchikey14"]
        if ik in holdout_iks:
            raise ValueError(f"Holdout leak in train_rows: {ik}")
        seen_iks.add(ik)
        form = (r.get("formula") or "").strip()
        if form:
            formula_to_smis[form].add(smi)
        if smi not in smi_to_mass:
            smi_to_mass[smi] = float(mc["frag_base_masses"][0])

    assert_zero_leakage(seen_iks, holdout_iks, context="train_hard_decoy_pool")
    f_dict = {k: sorted(v) for k, v in formula_to_smis.items() if len(v) >= 2}
    pairs = sorted(smi_to_mass.items(), key=lambda kv: kv[1])
    masses = np.array([m for _, m in pairs], dtype=np.float64)
    smis = [s for s, _ in pairs]
    return f_dict, (masses, smis)


@torch.no_grad()
def evaluate_pilot(
    model: UniMS2,
    val_rows: Sequence[Dict[str, str]],
    mass_cands: Dict[str, List[str]],
    formula_cands: Dict[str, List[str]],
    mol_cache: Dict[str, Dict[str, object]],
    device: torch.device,
    batch_size: int = 128,
    run_audits: bool = True,
    fixed_fp_thr: Optional[float] = None,
    run_sim_retrieval: bool = False,
    max_cuts: int = 2,
    max_frags: int = 192,
    cand_graph_cache: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
    workers: int = 24,
    skip_direct_retrieval: bool = False,
    with_ci: bool = False,
) -> Dict[str, object]:
    """Timed evaluation of Direct Retrieval (mass & formula), Compositional Bridge (FP Tanimoto),
    Exact-Mass Simulation (Cosine & JS, with/without precursor), optional Formula Sim-Retrieval,
    and Spectrum-Blind + Metadata-Only + Shuffled-Spectrum audits!
    """
    model.eval()
    t_start = time.perf_counter()

    # Fail-fast alignment guard: every val molecule must be in mol_cache
    for r in val_rows:
        smi = r["smiles"].strip()
        if smi not in mol_cache:
            raise KeyError(f"Validation molecule missing from mol_cache: {smi!r}")

    # 1. Encode all val spectra once (and metadata-only spectra if auditing)
    N = len(val_rows)
    spec_proj_list: List[torch.Tensor] = []
    meta_only_proj_list: List[torch.Tensor] = []
    fp_pred_probs: List[np.ndarray] = []
    fp_true_list: List[np.ndarray] = []

    t_spec0 = time.perf_counter()
    for start in range(0, N, batch_size):
        chunk = val_rows[start : start + batch_size]
        pfs, pmzs = [], []
        ads, insts, ces = [], [], []
        for r in chunk:
            mzs, ints = parse_peak_csv(r["mzs"], r["intensities"])
            pf, pm = select_and_featurize_peaks(mzs, ints, float(r["precursor_mz"]))
            pfs.append(pf); pmzs.append(pm)
            ads.append(ADDUCT_TO_ID.get((r.get("adduct") or "").strip(), ADDUCT_UNK_ID))
            inorm = normalize_instrument(r.get("instrument_type"))
            insts.append(INSTRUMENT_TO_ID.get(inorm, INSTRUMENT_UNK_ID) if inorm else INSTRUMENT_UNK_ID)
            ce_raw = r.get("collision_energy")
            ce_v = float(ce_raw) if (ce_raw is not None and str(ce_raw).strip() not in ("", "nan", "None")) else None
            ces.append(ce_to_bin(ce_v))

        B = len(chunk)
        max_p = max(len(m) for m in pmzs)
        pf_t = torch.zeros((B, max_p, pfs[0].shape[1]), dtype=torch.float32, device=device)
        pmz_t = torch.zeros((B, max_p), dtype=torch.float32, device=device)
        pmask_t = torch.zeros((B, max_p), dtype=torch.bool, device=device)
        for i in range(B):
            p = len(pmzs[i])
            pf_t[i, :p] = torch.from_numpy(pfs[i]).to(device)
            pmz_t[i, :p] = torch.from_numpy(pmzs[i]).to(device)
            pmask_t[i, :p] = True

        ad_t = torch.tensor(ads, device=device)
        in_t = torch.tensor(insts, device=device)
        ce_t = torch.tensor(ces, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model.encode_spectrum(pf_t, pmz_t, pmask_t, ad_t, in_t, ce_t)
            s_proj = model.retrieval_head.project_spec(out["peak_emb"], pmask_t)
            if run_audits and start < 500:
                # Metadata-only control: keep ONLY token 0 (precursor + metadata), mask all fragment peaks!
                m_only_mask = torch.zeros_like(pmask_t)
                m_only_mask[:, 0] = True
                out_mo = model.encode_spectrum(pf_t[:, :1], pmz_t[:, :1], m_only_mask[:, :1], ad_t, in_t, ce_t)
                s_mo = model.retrieval_head.project_spec(out_mo["peak_emb"], m_only_mask[:, :1]).cpu()
                for i in range(B):
                    meta_only_proj_list.append(s_mo[i, :1])

        for i in range(B):
            p = len(pmzs[i])
            spec_proj_list.append(s_proj[i, :p].cpu())
        probs = torch.sigmoid(out["fp_logits"].float()).cpu().numpy()
        fp_pred_probs.append(probs)
        for r in chunk:
            fp_true_list.append(mol_cache[r["smiles"].strip()]["fp"])
    t_spec = time.perf_counter() - t_spec0

    # Compositional Bridge FP Tanimoto: freeze threshold on confirmation panel!
    fp_probs_all = np.concatenate(fp_pred_probs, axis=0)
    fp_true_all = np.stack(fp_true_list, axis=0)
    fp_metrics = {}
    if fixed_fp_thr is not None:
        pred_bin = (fp_probs_all >= fixed_fp_thr).astype(np.float32)
        inter = (pred_bin * fp_true_all).sum(axis=1)
        union = np.maximum((pred_bin + fp_true_all - pred_bin * fp_true_all).sum(axis=1), 1.0)
        tani = float((inter / union).mean())
        fp_metrics["fp_eval_thr"] = float(fixed_fp_thr)
        fp_metrics["fp_tanimoto"] = tani
        fp_metrics["fp_best_tanimoto"] = tani
        fp_metrics["fp_best_thr"] = float(fixed_fp_thr)
    else:
        best_tani, best_thr = 0.0, 0.30
        for thr in (0.18, 0.25, 0.35, 0.45, 0.50):
            pred_bin = (fp_probs_all >= thr).astype(np.float32)
            inter = (pred_bin * fp_true_all).sum(axis=1)
            union = np.maximum((pred_bin + fp_true_all - pred_bin * fp_true_all).sum(axis=1), 1.0)
            tani = float((inter / union).mean())
            fp_metrics[f"fp_tani@{thr:.2f}"] = tani
            if tani > best_tani:
                best_tani, best_thr = tani, thr
        fp_metrics["fp_best_tanimoto"] = best_tani
        fp_metrics["fp_best_thr"] = best_thr

    # 2. Direct Retrieval: collect ALL unique candidate SMILES across both mass & formula pools,
    # encode each unique candidate ONCE strictly spectrum-blind!
    t_ret0 = time.perf_counter()
    uniq_list: List[str] = []
    t_cand_enc = 0.0
    t_score = 0.0
    audits = {}
    if skip_direct_retrieval:
        ret_mass = {"hit@1": 0.0, "hit@5": 0.0, "hit@20": 0.0, "random_hit@1": 0.0}
        ret_form = {"hit@1": 0.0, "hit@5": 0.0, "hit@20": 0.0, "random_hit@1": 0.0}
    else:
        query_mass_cands: List[List[str]] = []
        query_form_cands: List[List[str]] = []
        unique_cands: Set[str] = set()
        for r in val_rows:
            smi = r["smiles"].strip()
            mc_list = mass_cands[smi]
            fc_list = formula_cands[smi]
            query_mass_cands.append(mc_list)
            query_form_cands.append(fc_list)
            unique_cands.update(mc_list)
            unique_cands.update(fc_list)

        uniq_list = sorted(unique_cands)
        cand_proj_map: Dict[str, torch.Tensor] = {}
        valid_graphs: List[Tuple[str, Dict[str, np.ndarray]]] = []
        cg = cand_graph_cache if cand_graph_cache is not None else {}
        for cs in uniq_list:
            if cs in mol_cache:
                valid_graphs.append((cs, mol_cache[cs]["graph"]))
            elif cs in cg:
                valid_graphs.append((cs, cg[cs]))
            else:
                mol = mol_from_smiles(cs)
                if mol is not None and mol.GetNumAtoms() > 0:
                    g = featurize_mol_graph(mol)
                    cg[cs] = g
                    valid_graphs.append((cs, g))

        for start in range(0, len(valid_graphs), batch_size * 2):
            sub = valid_graphs[start : start + batch_size * 2]
            gb = _move_dict_to(collate_mol_graphs([g for _, g in sub]), device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_atom, _ = model.encode_molecule(**gb)  # Strictly spectrum-blind (no adduct/inst/CE!)
                m_proj = model.retrieval_head.project_mol(h_atom, gb["atom_mask"])
            m_proj_cpu = m_proj.cpu()
            for i, (cs, g) in enumerate(sub):
                n_a = len(g["atomic_nums"])
                cand_proj_map[cs] = m_proj_cpu[i, :n_a]
        t_cand_enc = time.perf_counter() - t_ret0

        def _score_pool(cands_per_q: List[List[str]], use_constant_spec: bool = False, shuffle_spec: bool = False) -> List[List[float]]:
            scores_all: List[List[float]] = []
            const_s = spec_proj_list[0].to(device)
            for i, clist in enumerate(cands_per_q):
                if use_constant_spec:
                    s = const_s
                elif shuffle_spec:
                    s = spec_proj_list[(i + len(cands_per_q) // 2) % len(cands_per_q)].to(device)
                else:
                    s = spec_proj_list[i].to(device)
                P = s.shape[0]
                s_batch = s.unsqueeze(0)
                s_mask = torch.ones((1, P), dtype=torch.bool, device=device)

                embs = [cand_proj_map.get(c) for c in clist]
                K = len(clist)
                max_a = max((e.shape[0] for e in embs if e is not None), default=1)
                m_t = torch.zeros((K, max_a, s.shape[-1]), dtype=torch.float32, device=device)
                m_mask = torch.zeros((K, max_a), dtype=torch.bool, device=device)
                for j, e in enumerate(embs):
                    if e is not None:
                        a = e.shape[0]
                        m_t[j, :a] = e.to(device)
                        m_mask[j, :a] = True
                sc = MaxSimRetrievalHead.pairwise_maxsim(s_batch, s_mask, m_t, m_mask)[0].cpu().numpy()
                out_sc = [float(sc[j]) if embs[j] is not None else -1e9 for j in range(K)]
                scores_all.append(out_sc)
            return scores_all

        t_score0 = time.perf_counter()
        qids = [r["identifier"].strip() for r in val_rows]
        trues = [r["smiles"].strip() for r in val_rows]
        mass_scores = _score_pool(query_mass_cands)
        form_scores = _score_pool(query_form_cands)
        t_score = time.perf_counter() - t_score0

        ret_clusters = [inchikey14(s) or f"Q_{i}" for i, s in enumerate(trues)] if with_ci else None
        ret_mass = evaluate_retrieval_predictions(qids, trues, query_mass_cands, mass_scores, ks=(1, 5, 20), clusters=ret_clusters)
        ret_form = evaluate_retrieval_predictions(qids, trues, query_form_cands, form_scores, ks=(1, 5, 20), clusters=ret_clusters)

        if run_audits:
            n_aud = min(N, 500)
            ms_const = _score_pool(query_mass_cands[:n_aud], use_constant_spec=True)
            fs_const = _score_pool(query_form_cands[:n_aud], use_constant_spec=True)
            ms_shuf = _score_pool(query_mass_cands[:n_aud], shuffle_spec=True)

            ms_meta = []
            for i in range(n_aud):
                s = meta_only_proj_list[i].to(device).unsqueeze(0)
                s_mask = torch.ones((1, 1), dtype=torch.bool, device=device)
                clist = query_mass_cands[i]
                embs = [cand_proj_map.get(c) for c in clist]
                K = len(clist)
                max_a = max((e.shape[0] for e in embs if e is not None), default=1)
                m_t = torch.zeros((K, max_a, s.shape[-1]), dtype=torch.float32, device=device)
                m_mask = torch.zeros((K, max_a), dtype=torch.bool, device=device)
                for j, e in enumerate(embs):
                    if e is not None:
                        a = e.shape[0]
                        m_t[j, :a] = e.to(device); m_mask[j, :a] = True
                sc = MaxSimRetrievalHead.pairwise_maxsim(s, s_mask, m_t, m_mask)[0].cpu().numpy()
                ms_meta.append([float(sc[j]) if embs[j] is not None else -1e9 for j in range(K)])

            r_const_m = evaluate_retrieval_predictions(qids[:n_aud], trues[:n_aud], query_mass_cands[:n_aud], ms_const, ks=(1,))
            r_const_f = evaluate_retrieval_predictions(qids[:n_aud], trues[:n_aud], query_form_cands[:n_aud], fs_const, ks=(1,))
            r_shuf_m = evaluate_retrieval_predictions(qids[:n_aud], trues[:n_aud], query_mass_cands[:n_aud], ms_shuf, ks=(1,))
            r_meta_m = evaluate_retrieval_predictions(qids[:n_aud], trues[:n_aud], query_mass_cands[:n_aud], ms_meta, ks=(1,))
            audits = {
                "n_audit_queries": n_aud,
                "const_spec_mass_hit1": r_const_m["hit@1"],
                "const_spec_formula_hit1": r_const_f["hit@1"],
                "metadata_only_mass_hit1": r_meta_m["hit@1"],
                "shuffled_spec_mass_hit1": r_shuf_m["hit@1"],
                "slice_random_mass_hit1": r_const_m["random_hit@1"],
                "slice_random_formula_hit1": r_const_f["random_hit@1"],
            }

    # 3. Exact-Mass Simulation on official simulation_challenge=True subset
    t_sim0 = time.perf_counter()
    sim_rows = [r for r in val_rows if str(r.get("simulation_challenge", "")).lower() == "true"]
    pred_mzs_list, pred_ints_list, true_mzs_list, true_ints_list, prec_list = [], [], [], [], []
    if sim_rows:
        bad_adducts = {(r.get("adduct") or "").strip() for r in sim_rows if (r.get("adduct") or "").strip() != "[M+H]+"}
        if bad_adducts:
            raise ValueError(f"Unexpected non-[M+H]+ adducts in simulation_challenge=True subset: {sorted(bad_adducts)}")
        sim_ds = PairedMSDataset(sim_rows, mol_cache, n_hard_neg=0, is_train=False)
        sim_loader = DataLoader(
            sim_ds, batch_size=batch_size, shuffle=False,
            collate_fn=partial(collate_paired_ms, mol_cache=mol_cache),
        )
        for batch in sim_loader:
            mol_b = _move_dict_to(batch["mol"], device)
            ad = batch["adduct_id"].to(device)
            inst = batch["inst_id"].to(device)
            ce = batch["ce_bin"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_atom, h_glob = model.encode_molecule(**mol_b, adduct_id=ad, inst_id=inst, ce_bin=ce)
                pred_int = model.sim_head(
                    h_atom, h_glob,
                    batch["frag_masks"].to(device),
                    batch["frag_valid"].to(device),
                    batch["frag_depths"].to(device),
                    batch["frag_mass_norm"].to(device),
                    batch["frag_mass_frac"].to(device),
                    batch["frag_atom_frac"].to(device),
                    batch["frag_is_parent"].to(device),
                    ad, inst, ce,
                    batch["feasible_mask"].to(device),
                    atom_mask=mol_b["atom_mask"],
                    bond_mat=mol_b["bond_mat"],
                    atomic_nums=mol_b["atomic_nums"],
                )
            pi_np = pred_int.cpu().numpy()
            feas_np = batch["feasible_mask"].numpy()
            for i, smi in enumerate(batch["smiles"]):
                mc = mol_cache[smi]
                f_len = len(mc["frag_depths"])
                ion_arr = mc["ion_h"]  # simulation_challenge=True is 100% [M+H]+
                p_i = pi_np[i, :f_len, :N_DH]
                fe = feas_np[i, :f_len, :N_DH]
                keep = fe & (p_i > 1e-4)
                pred_mzs_list.append(ion_arr[keep])
                pred_ints_list.append(p_i[keep])

        for r in sim_rows:
            tm, ti = parse_peak_csv(r["mzs"], r["intensities"])
            true_mzs_list.append(tm)
            true_ints_list.append(ti)
            prec_list.append(float(r["precursor_mz"]))

    sim_clusters = [inchikey14(r["smiles"].strip()) or f"S_{i}" for i, r in enumerate(sim_rows)] if with_ci else None
    sim_metrics = evaluate_simulation_predictions(
        pred_mzs_list, pred_ints_list, true_mzs_list, true_ints_list, prec_list, clusters=sim_clusters
    )
    t_sim = time.perf_counter() - t_sim0

    # 4. Optional Formula-Pool Simulation-Retrieval Hit@1/5/20 on simulation_challenge=True queries (Gate 1B!)
    sim_ret_form: Optional[Dict[str, object]] = None
    t_sim_ret = 0.0
    if run_sim_retrieval and sim_rows:
        t_sr0 = time.perf_counter()
        # Collect unique formula candidates across sim_rows
        sim_q_cands = [formula_cands[r["smiles"].strip()] for r in sim_rows]
        uniq_sr: Set[str] = set()
        for cl in sim_q_cands:
            uniq_sr.update(cl)
        need_sr = sorted(s for s in uniq_sr if s not in mol_cache)
        sr_cache: Dict[str, Dict[str, object]] = {}
        if need_sr:
            tasks_sr = [(s, max_cuts, max_frags) for s in need_sr]
            if workers > 1 and len(tasks_sr) > 128:
                ctx = mp.get_context("spawn")
                with ctx.Pool(processes=workers) as pool:
                    for s, item in pool.imap(_featurize_sim_cand_worker, tasks_sr, chunksize=64):
                        if item is not None:
                            sr_cache[s] = item
            else:
                for t in tasks_sr:
                    s, item = _featurize_sim_cand_worker(t)
                    if item is not None:
                        sr_cache[s] = item

        # Group queries by acquisition condition (adduct, inst, ce) to avoid re-simulating same (cand, cond)!
        cond_to_cands: Dict[Tuple[int, int, int], Set[str]] = defaultdict(set)
        q_conds: List[Tuple[int, int, int]] = []
        q_ref_sparse: List[Tuple[np.ndarray, np.ndarray]] = []
        for r, cl in zip(sim_rows, sim_q_cands):
            ad_id = ADDUCT_TO_ID.get((r.get("adduct") or "[M+H]+").strip(), ADDUCT_UNK_ID)
            inorm = normalize_instrument(r.get("instrument_type"))
            in_id = INSTRUMENT_TO_ID.get(inorm, INSTRUMENT_UNK_ID) if inorm else INSTRUMENT_UNK_ID
            ce_raw = r.get("collision_energy")
            ce_v = float(ce_raw) if (ce_raw is not None and str(ce_raw).strip() not in ("", "nan", "None")) else None
            ce_id = ce_to_bin(ce_v)
            cond = (ad_id, in_id, ce_id)
            q_conds.append(cond)
            cond_to_cands[cond].update(cl)
            tm, ti = parse_peak_csv(r["mzs"], r["intensities"])
            rmz, rint = simulation_reference_peaks(tm, ti)
            q_ref_sparse.append(sparse_binned_spectrum(rmz, rint))

        # Simulate every unique (cand, cond) pair once in GPU batches
        sim_pred_cache: Dict[Tuple[str, Tuple[int, int, int]], Tuple[np.ndarray, np.ndarray]] = {}
        for cond, cset in cond_to_cands.items():
            ad_id, in_id, ce_id = cond
            valid_items: List[Tuple[str, Dict[str, object]]] = []
            for cs in sorted(cset):
                item = mol_cache.get(cs) or sr_cache.get(cs)
                if item is not None:
                    valid_items.append((cs, item))
            for st in range(0, len(valid_items), batch_size):
                sub = valid_items[st : st + batch_size]
                K = len(sub)
                gb = _move_dict_to(collate_mol_graphs([x[1]["graph"] for x in sub]), device)
                max_f = max(len(x[1]["frag_depths"]) for x in sub)
                max_a = gb["atom_mask"].shape[1]
                f_masks = torch.zeros((K, max_f, max_a), dtype=torch.bool, device=device)
                f_valid = torch.zeros((K, max_f), dtype=torch.bool, device=device)
                f_depths = torch.zeros((K, max_f), dtype=torch.long, device=device)
                f_mn = torch.zeros((K, max_f), dtype=torch.float32, device=device)
                f_mf = torch.zeros((K, max_f), dtype=torch.float32, device=device)
                f_af = torch.zeros((K, max_f), dtype=torch.float32, device=device)
                f_ip = torch.zeros((K, max_f), dtype=torch.float32, device=device)
                feas_t = torch.zeros((K, max_f, N_DH), dtype=torch.bool, device=device)
                for i, (_, mc) in enumerate(sub):
                    fl, al = len(mc["frag_depths"]), mc["n_atoms"]
                    f_masks[i, :fl, :al] = torch.from_numpy(mc["frag_masks"]).to(device)
                    f_valid[i, :fl] = True
                    f_depths[i, :fl] = torch.from_numpy(mc["frag_depths"].astype(np.int64)).to(device)
                    pm = float(mc["frag_base_masses"][0])
                    f_mn[i, :fl] = torch.from_numpy(mc["frag_base_masses"] / 1005.0).to(device)
                    f_mf[i, :fl] = torch.from_numpy(mc["frag_base_masses"] / max(pm, 1.0)).to(device)
                    f_af[i, :fl] = torch.from_numpy(mc["frag_atom_counts"].astype(np.float32) / max(al, 1)).to(device)
                    f_ip[i, 0] = 1.0
                    feas_t[i, :fl, :N_DH] = torch.from_numpy(mc["feas_h"]).to(device)
                ad_t = torch.full((K,), ad_id, dtype=torch.long, device=device)
                in_t = torch.full((K,), in_id, dtype=torch.long, device=device)
                ce_t = torch.full((K,), ce_id, dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h_a, h_g = model.encode_molecule(**gb, adduct_id=ad_t, inst_id=in_t, ce_bin=ce_t)
                    pred_int = model.sim_head(
                        h_a, h_g, f_masks, f_valid, f_depths, f_mn, f_mf, f_af, f_ip, ad_t, in_t, ce_t, feas_t,
                        atom_mask=gb["atom_mask"], bond_mat=gb["bond_mat"], atomic_nums=gb["atomic_nums"],
                    )
                pi_np = pred_int.cpu().numpy()
                for i, (cs, mc) in enumerate(sub):
                    fl = len(mc["frag_depths"])
                    p_i = pi_np[i, :fl, :N_DH]
                    fe = mc["feas_h"]
                    b_h = mc["bins_h"]
                    keep = fe & (b_h >= 0) & (p_i > 1e-4)
                    if keep.any():
                        kb = b_h[keep].astype(np.int64)
                        kv = p_i[keep].astype(np.float64)
                        ub, inv = np.unique(kb, return_inverse=True)
                        uv = np.zeros(len(ub), dtype=np.float64)
                        np.add.at(uv, inv, kv)
                        sim_pred_cache[(cs, cond)] = (ub, uv)
                    else:
                        sim_pred_cache[(cs, cond)] = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64))

        sr_scores_all: List[List[float]] = []
        for cond, cl, (eb, ev) in zip(q_conds, sim_q_cands, q_ref_sparse):
            q_sc = []
            for cs in cl:
                pred_sp = sim_pred_cache.get((cs, cond))
                if pred_sp is None or len(pred_sp[0]) == 0:
                    q_sc.append(-1.0)
                else:
                    cos_v, _ = sparse_cosine_and_js(pred_sp[0], pred_sp[1], eb, ev)
                    q_sc.append(float(cos_v))
            sr_scores_all.append(q_sc)

        sim_ret_form = evaluate_retrieval_predictions(
            [r["identifier"].strip() for r in sim_rows],
            [r["smiles"].strip() for r in sim_rows],
            sim_q_cands,
            sr_scores_all,
            ks=(1, 5, 20),
            clusters=sim_clusters,
        )
        t_sim_ret = time.perf_counter() - t_sr0

    return {
        "n_val_queries": N,
        "n_sim_queries": len(sim_rows),
        "n_unique_candidates": len(uniq_list),
        "fp_bridge": fp_metrics,
        "retrieval_mass": ret_mass,
        "retrieval_formula": ret_form,
        "simulation": sim_metrics,
        "sim_retrieval_formula": sim_ret_form,
        "audits": audits,
        "timings_sec": {
            "total": time.perf_counter() - t_start,
            "spec_encode": t_spec,
            "cand_encode": t_cand_enc,
            "maxsim_score": t_score,
            "simulation_eval": t_sim,
            "sim_retrieval_eval": t_sim_ret,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--run-name", type=str, default="pilot_1ab_shared")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n-hard-neg", type=int, default=8)
    ap.add_argument("--max-cuts", type=int, default=2)
    ap.add_argument("--max-frags", type=int, default=192)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--trunk-layers", type=int, default=8)
    ap.add_argument("--trunk-heads", type=int, default=8)
    ap.add_argument("--spec-layers", type=int, default=6)
    ap.add_argument("--shared-trunk", action="store_true", default=True)
    ap.add_argument("--unshared-trunk", action="store_true", default=False)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--dl-workers", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--weight-decay", type=float, default=2e-2)
    ap.add_argument("--use-pubchem-decoys", action="store_true", default=False)
    ap.add_argument("--augment-spectrum", action="store_true", default=False)
    ap.add_argument("--balanced-sampling", action="store_true", default=False)
    ap.add_argument("--sim-weight", type=float, default=2.0)
    ap.add_argument("--ret-weight", type=float, default=1.0)
    ap.add_argument("--fp-weight", type=float, default=15.0)
    ap.add_argument("--sim-only-rows", action="store_true", default=False, help="Filter train_rows to simulation_challenge=True only")
    ap.add_argument("--init-ckpt", type=str, default="", help="Optional warm-start checkpoint path")
    ap.add_argument("--run-sim-retrieval", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_root = Path(args.data_root)
    ws = Path(args.workspace)
    cache_dir = ws / "data_cache"
    run_dir = ws / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Pilot 1A/1B] Loading MassSpecGym1.5.tsv & Phase 0 manifests...")
    rows = load_massspecgym_tsv(data_root / "msgym" / "MassSpecGym1.5.tsv")
    train_rows = [r for r in rows if r["fold"].strip() == "train"]
    if args.sim_only_rows:
        train_rows = [r for r in train_rows if str(r.get("simulation_challenge", "")).lower() == "true"]
        print(f"[Pilot 1A/1B] Filtered to simulation_challenge=True train rows: {len(train_rows)}")
    val_rows = [r for r in rows if r["fold"].strip() == "val"]

    holdout_iks = set((cache_dir / "holdout_inchikey14.txt").read_text().splitlines())
    panels = json.loads((cache_dir / "val_panels.json").read_text())
    debug_set = set(panels["val_debug_500"])
    confirm_set = set(panels["val_confirm_3k"])
    val_debug_rows = [r for r in val_rows if r["identifier"].strip() in debug_set]
    val_confirm_rows = [r for r in val_rows if r["identifier"].strip() in confirm_set]

    tok = SafeBPETokenizer.load(cache_dir / "safe_bpe_2048.json")
    train_safe_map = json.loads((cache_dir / "msg_train_smiles_to_safe.json").read_text())

    # Load official candidate pools (for val evaluation ONLY!)
    print("[Pilot 1A/1B] Loading official retrieval candidate JSONs...")
    mass_cands = json.loads((data_root / "msgym" / "MassSpecGym1.5_retrieval_candidates_mass.json").read_text())
    form_cands = json.loads((data_root / "msgym" / "MassSpecGym1.5_retrieval_candidates_formula.json").read_text())

    # Precompute molecule cache for all unique train + val SMILES
    all_smiles = list({r["smiles"].strip() for r in train_rows + val_rows})
    t0 = time.perf_counter()
    print(f"[Pilot 1A/1B] Precomputing graphs/FPs/fragments for {len(all_smiles)} unique molecules ({args.workers} workers)...")
    mol_cache = build_mol_feature_cache(
        all_smiles,
        max_cuts=args.max_cuts,
        max_fragments=args.max_frags,
        workers=args.workers,
        cache_path=cache_dir / f"mol_cache_c{args.max_cuts}_f{args.max_frags}_canon.pkl",
    )
    print(f"[Pilot 1A/1B] Molecule cache built in {time.perf_counter() - t0:.1f}s ({len(mol_cache)} molecules).")

    # Precompute val_debug_500 candidate graphs ONCE so val eval takes ~8s instead of 200s!
    t_vc = time.perf_counter()
    debug_cand_graphs = precompute_val_cand_graphs(val_debug_rows, mass_cands, form_cands, mol_cache, workers=args.workers)
    print(f"[Pilot 1A/1B] Cached {len(debug_cand_graphs)} val_debug_500 candidate graphs in {time.perf_counter() - t_vc:.1f}s.")

    pubchem_decoys = None
    if args.use_pubchem_decoys:
        t_pc = time.perf_counter()
        print("[Pilot 1A/1B] Building/loading strictly leak-free train-only PubChem hard decoy pools...")
        pubchem_decoys = build_clean_train_pubchem_decoys(
            train_rows, mass_cands, form_cands, holdout_iks,
            cache_path=cache_dir / "train_pubchem_decoys_clean.pkl",
            workers=args.workers,
        )
        print(f"[Pilot 1A/1B] Clean train PubChem decoys ready in {time.perf_counter() - t_pc:.1f}s ({len(pubchem_decoys)} train SMILES).")

    f_decoys, mass_pool = _build_train_hard_decoy_pools(train_rows, mol_cache, holdout_iks)
    train_ds = PairedMSDataset(
        train_rows,
        mol_cache,
        smiles_to_safe=train_safe_map,
        tokenizer=tok,
        formula_to_decoys=f_decoys,
        mass_sorted_pool=mass_pool,
        pubchem_decoys=pubchem_decoys,
        n_hard_neg=args.n_hard_neg,
        is_train=True,
        augment_spectrum=args.augment_spectrum,
        spec_ce_drop_prob=(0.15 if args.augment_spectrum else 0.0),
        spec_inst_drop_prob=(0.10 if args.augment_spectrum else 0.0),
    )

    sampler = None
    shuffle_train = True
    if args.balanced_sampling:
        ik_counts = Counter(r["inchikey14"] for r in train_ds.records)
        weights = [1.0 / math.sqrt(ik_counts[r["inchikey14"]]) for r in train_ds.records]
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
        shuffle_train = False

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=shuffle_train,
        sampler=sampler,
        num_workers=args.dl_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.dl_workers > 0),
        collate_fn=partial(collate_paired_ms, mol_cache=mol_cache),
    )

    cfg = UniMS2Config(
        dim=args.dim,
        trunk_layers=args.trunk_layers,
        trunk_heads=args.trunk_heads,
        spec_dim=args.dim,
        spec_layers=args.spec_layers,
        spec_heads=args.trunk_heads,
        frag_dim=384,
        frag_layers=3,
        frag_heads=8,
        retrieval_proj_dim=256,
        vocab_size=tok.vocab_size,
        mask_id=tok.mask_id,
        pad_id=tok.pad_id,
        bos_id=tok.bos_id,
        eos_id=tok.eos_id,
        dropout=args.dropout,
        shared_trunk=(not args.unshared_trunk),
    )
    model = UniMS2(cfg).to(device)
    if args.init_ckpt:
        ck0 = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        cur_sd = model.state_dict()
        loadable = {k: v for k, v in ck0["model"].items() if k in cur_sd and cur_sd[k].shape == v.shape}
        missing, unexpected = model.load_state_dict(loadable, strict=False)
        print(
            f"[Pilot 1A/1B] Warm-started {len(loadable)}/{len(cur_sd)} tensors from {args.init_ckpt} "
            f"(epoch={ck0.get('epoch')}, missing={len(missing)})"
        )
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[Pilot 1A/1B] UniMS2 built: {n_params:.2f}M params (shared_trunk={cfg.shared_trunk}, dropout={args.dropout}, wd={args.weight_decay})")

    # Exclude LayerScale & 1D norms/biases from weight decay
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or "ls1" in name or "ls2" in name or "scale" in name or "gate" in name:
            no_decay.append(p)
        else:
            decay.append(p)

    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.98),
    )
    total_steps = args.epochs * len(train_loader)
    warmup_steps = min(1000, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(warmup_steps, 1)
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_score = -1.0
    best_sim_cos = -1.0
    best_ret_score = -1.0
    best_debug_thr = 0.30
    history = []
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        ep_stats: Dict[str, List[float]] = defaultdict(list)

        for step_idx, batch in enumerate(train_loader):
            opt.zero_grad(set_to_none=True)
            pf = batch["peak_feats"].to(device, non_blocking=True)
            pmz = batch["peak_mz"].to(device, non_blocking=True)
            pmask = batch["peak_mask"].to(device, non_blocking=True)
            ad = batch["adduct_id"].to(device, non_blocking=True)
            inst = batch["inst_id"].to(device, non_blocking=True)
            ce = batch["ce_bin"].to(device, non_blocking=True)
            spec_inst = batch["spec_inst_id"].to(device, non_blocking=True)
            spec_ce = batch["spec_ce_bin"].to(device, non_blocking=True)
            ik_int = batch["ik_int"].to(device, non_blocking=True)
            fp_tgt = batch["fp_targets"].to(device, non_blocking=True)
            form_tgt = batch["formula_vec"].to(device, non_blocking=True).float()
            len_tgt = batch["safe_lens"].to(device, non_blocking=True)
            mol_b = _move_dict_to(batch["mol"], device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss_ret_in = torch.tensor(0.0, device=device)
                loss_ret_hard = torch.tensor(0.0, device=device)
                loss_fp = torch.tensor(0.0, device=device)
                loss_form = torch.tensor(0.0, device=device)
                loss_len = torch.tensor(0.0, device=device)
                st_in: Dict[str, float] = {"ret_inbatch_loss": 0.0, "ret_inbatch_acc": 0.0}
                st_hard: Dict[str, float] = {}

                if args.ret_weight > 0.0 or args.fp_weight > 0.0:
                    spec_out = model.encode_spectrum(pf, pmz, pmask, ad, spec_inst, spec_ce)
                    if args.ret_weight > 0.0:
                        # 1) Retrieval: STRICTLY spectrum-blind molecule encoding (no adduct/inst/CE!)
                        h_atom_ret, _ = model.encode_molecule(**mol_b)
                        loss_ret_in, st_in = model.retrieval_head.inbatch_loss(
                            spec_out["peak_emb"], pmask, h_atom_ret, mol_b["atom_mask"], ik_int
                        )
                        if batch["hard_batch"] is not None:
                            hb = batch["hard_batch"]
                            hb_dev = _move_dict_to(
                                {k: hb[k] for k in ("atomic_nums", "atom_feats", "spd", "bond_mat", "atom_mask")},
                                device,
                            )
                            h_cand, _ = model.encode_molecule(**hb_dev)
                            B_h, K_h = hb["B"], hb["K"]
                            A_h = h_cand.shape[1]
                            loss_ret_hard, st_hard = model.retrieval_head.hard_candidate_loss(
                                spec_out["peak_emb"],
                                pmask,
                                h_cand.view(B_h, K_h, A_h, -1),
                                hb_dev["atom_mask"].view(B_h, K_h, A_h),
                                hb["cand_valid"].to(device),
                            )

                    if args.fp_weight > 0.0:
                        # 2) Compositional Bridge (4096-bit ECFP4 BCE) + Formula + Length
                        loss_fp = F.binary_cross_entropy_with_logits(spec_out["fp_logits"].float(), fp_tgt) * args.fp_weight
                        loss_form = F.smooth_l1_loss(spec_out["formula_pred"].float(), form_tgt) * 0.5
                        var = torch.exp(2.0 * spec_out["length_log_std"].float())
                        loss_len = (0.5 * ((len_tgt - spec_out["length_mean"].float()) ** 2 / var + 2.0 * spec_out["length_log_std"].float())).mean() * 0.05

                # 3) Exact-Mass Simulation (on simulation_challenge=True rows in batch)
                sim_idx = batch["sim_eligible"].nonzero(as_tuple=True)[0]
                loss_sim = torch.tensor(0.0, device=device)
                st_sim: Dict[str, float] = {}
                if args.sim_weight > 0.0 and len(sim_idx) > 0:
                    sim_mol = {k: v[sim_idx] for k, v in mol_b.items()}
                    sim_ad = ad[sim_idx]; sim_inst = inst[sim_idx]; sim_ce = ce[sim_idx]
                    h_atom_sim, h_glob_sim = model.encode_molecule(
                        **sim_mol, adduct_id=sim_ad, inst_id=sim_inst, ce_bin=sim_ce
                    )
                    pred_int = model.sim_head(
                        h_atom_sim,
                        h_glob_sim,
                        batch["frag_masks"][sim_idx].to(device),
                        batch["frag_valid"][sim_idx].to(device),
                        batch["frag_depths"][sim_idx].to(device),
                        batch["frag_mass_norm"][sim_idx].to(device),
                        batch["frag_mass_frac"][sim_idx].to(device),
                        batch["frag_atom_frac"][sim_idx].to(device),
                        batch["frag_is_parent"][sim_idx].to(device),
                        sim_ad, sim_inst, sim_ce,
                        batch["feasible_mask"][sim_idx].to(device),
                        atom_mask=sim_mol["atom_mask"],
                        bond_mat=sim_mol["bond_mat"],
                    )
                    t_bins = [batch["target_bins_list"][i] for i in sim_idx.tolist()]
                    t_vals = [batch["target_vals_list"][i] for i in sim_idx.tolist()]
                    loss_sim, st_sim = FragmentSimulationHead.sparse_spectral_loss(
                        pred_int, batch["pred_bins"][sim_idx].to(device), t_bins, t_vals, js_weight=0.25
                    )

                loss = (
                    args.ret_weight * (loss_ret_in + loss_ret_hard)
                    + loss_fp + loss_form + loss_len
                    + args.sim_weight * loss_sim
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1

            ep_stats["loss"].append(float(loss.item()))
            ep_stats["ret_in"].append(st_in["ret_inbatch_loss"])
            ep_stats["ret_acc"].append(st_in["ret_inbatch_acc"])
            if st_hard:
                ep_stats["hard_acc"].append(st_hard["ret_hard_acc"])
            ep_stats["fp"].append(float(loss_fp.item()))
            if st_sim:
                ep_stats["sim_cos"].append(st_sim["sim_cos_train"])
            if (step_idx + 1) % 500 == 0:
                print(
                    f"  ep {epoch:02d} step {step_idx+1:04d}/{len(train_loader)} ({time.perf_counter()-ep_t0:.0f}s) | "
                    f"loss={np.mean(ep_stats['loss'][-500:]):.3f} ret_acc={np.mean(ep_stats['ret_acc'][-500:]):.3f} "
                    f"hard_acc={np.mean(ep_stats.get('hard_acc', [0])[-500:]):.3f} "
                    f"sim_cos={np.mean(ep_stats.get('sim_cos', [0])[-500:]):.3f}",
                    flush=True,
                )

        ep_dt = time.perf_counter() - ep_t0
        msg = (
            f"Epoch {epoch:02d}/{args.epochs} ({ep_dt:.1f}s) | "
            f"loss={np.mean(ep_stats['loss']):.3f} ret_acc={np.mean(ep_stats['ret_acc']):.3f} "
            f"hard_acc={np.mean(ep_stats.get('hard_acc', [0])):.3f} "
            f"fp={np.mean(ep_stats['fp']):.3f} sim_cos={np.mean(ep_stats.get('sim_cos', [0])):.3f}"
        )
        print(msg, flush=True)

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            sim_only_mode = (args.ret_weight == 0.0 and args.fp_weight == 0.0)
            val_res = evaluate_pilot(
                model, val_debug_rows, mass_cands, form_cands, mol_cache, device,
                batch_size=128,
                run_audits=(epoch == args.epochs and not sim_only_mode),
                run_sim_retrieval=(args.run_sim_retrieval and epoch == args.epochs),
                max_cuts=args.max_cuts,
                max_frags=args.max_frags,
                cand_graph_cache=debug_cand_graphs,
                workers=args.workers,
                skip_direct_retrieval=sim_only_mode,
            )
            rm = val_res["retrieval_mass"]["hit@1"]
            rf = val_res["retrieval_formula"]["hit@1"]
            sc = val_res["simulation"]["cosine"]
            sj = val_res["simulation"]["js_similarity"]
            ft = val_res["fp_bridge"]["fp_best_tanimoto"]
            sr_str = ""
            if val_res.get("sim_retrieval_formula") is not None:
                sr_str = f" | SimRet Form@1={100*val_res['sim_retrieval_formula']['hit@1']:.2f}%"
            print(
                f"  [VAL debug_500 ({val_res['timings_sec']['total']:.1f}s)] "
                f"Ret Mass@1={100*rm:.2f}% Form@1={100*rf:.2f}% | "
                f"Sim Cos={sc:.4f} JS={sj:.4f} (noPrec={val_res['simulation']['cosine_no_precursor']:.4f}){sr_str} | "
                f"FP Tani={ft:.4f}",
                flush=True,
            )
            score = (sc + sj) if (args.ret_weight == 0.0 and args.fp_weight == 0.0) else (rm + rf + sc + ft)
            entry = {"epoch": epoch, "step": global_step, "val_debug": val_res}
            history.append(entry)
            if sc > best_sim_cos:
                best_sim_cos = sc
                torch.save({"cfg": cfg.__dict__, "model": model.state_dict(), "epoch": epoch, "sim_cos": sc}, run_dir / "best_sim.pt")
            if (rm + rf + ft) > best_ret_score:
                best_ret_score = rm + rf + ft
                torch.save({"cfg": cfg.__dict__, "model": model.state_dict(), "epoch": epoch, "fp_thr": float(val_res["fp_bridge"]["fp_best_thr"])}, run_dir / "best_ret.pt")
            if score > best_score:
                best_score = score
                best_debug_thr = float(val_res["fp_bridge"]["fp_best_thr"])
                torch.save({"cfg": cfg.__dict__, "model": model.state_dict(), "epoch": epoch, "fp_thr": best_debug_thr}, run_dir / "best.pt")

    # Final evaluation on held-out molecule-disjoint val_confirm_3k using best checkpoint & FROZEN debug threshold!
    print(f"\n[Pilot 1A/1B] Loading best.pt for final evaluation on val_confirm_3k (frozen fp_thr={best_debug_thr:.2f})...")
    sim_only_mode = (args.ret_weight == 0.0 and args.fp_weight == 0.0)
    confirm_cand_graphs = {} if sim_only_mode else precompute_val_cand_graphs(val_confirm_rows, mass_cands, form_cands, mol_cache, workers=args.workers)
    ck = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    confirm_res = evaluate_pilot(
        model, val_confirm_rows, mass_cands, form_cands, mol_cache, device,
        batch_size=128, run_audits=(not sim_only_mode),
        fixed_fp_thr=float(ck.get("fp_thr", best_debug_thr)),
        run_sim_retrieval=args.run_sim_retrieval,
        max_cuts=args.max_cuts,
        max_frags=args.max_frags,
        cand_graph_cache=confirm_cand_graphs,
        workers=args.workers,
        skip_direct_retrieval=sim_only_mode,
    )
    print(f"[VAL confirm_3k] {json.dumps(confirm_res, indent=2)}")
    save_json({"args": vars(args), "best_epoch": ck["epoch"], "confirm_3k": confirm_res, "history": history}, run_dir / "summary.json")


if __name__ == "__main__":
    main()
