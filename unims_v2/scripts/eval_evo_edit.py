"""Matched-Budget 5-Arm Causal Ablation for Attribution-Guided EvoEdit (val_confirm_3k).

Compares FIVE arms at IDENTICAL total generation budget (`N_total = 512` draws per molecule):
  0. `0_pure_ar`:         512 Round-0 AR draws (no editing)
  1. `1_edit_random`:     256 Round-0 AR draws + 256 EvoEdit draws with PERMUTED parent dual attribution
                          (preserves exact support distribution & keep count; deterministic blake2b seed)
  2. `2_edit_sim_only`:   256 Round-0 AR draws + 256 EvoEdit draws with forward DAG-3 attribution S_a^sim
  3. `3_edit_ret_only`:   256 Round-0 AR draws + 256 EvoEdit draws with inverse MaxSim support S_a^ret
  4. `4_edit_dual_attr`:  256 Round-0 AR draws + 256 EvoEdit draws with FUSED dual attribution (S_a^ret + S_a^sim)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from rdkit import Chem

from unims_v2.chem import formula_to_vector, mol_formula, mol_from_smiles, morgan_fp
from unims_v2.constants import (
    ADDUCT_TO_ID,
    ADDUCT_UNK_ID,
    DEFAULT_DATA_ROOT,
    DEFAULT_WORKSPACE,
    ELEMENT_TO_ID,
    INSTRUMENT_TO_ID,
    INSTRUMENT_UNK_ID,
    ce_to_bin,
    normalize_instrument,
)
from unims_v2.data.manifests import load_massspecgym_tsv, save_json
from unims_v2.models.ar_decoder import compute_vocab_paren_tables
from unims_v2.models.mdlm import extract_active_fp_tokens
from unims_v2.models.mol_encoder import collate_mol_graphs, featurize_mol_graph
from unims_v2.models.unims import UniMS2, fuse_dual_atom_attribution, load_unims2_checkpoint
from unims_v2.scripts.eval_ar_multiband import _fit_train_active_bit_rule, _rank_and_eval, _stratified_unique_rows
from unims_v2.scripts.eval_benchmark import score_and_attribute_candidates
from unims_v2.spectra import annotate_peaks_subformula, parse_peak_csv, select_and_featurize_peaks
from unims_v2.tokenizer import SafeBPETokenizer


def _rank_candidate_indices(items: List[Dict[str, object]], weights: Tuple[float, float, float, float, float]) -> List[int]:
    """Exact same within-query z-normalized lexicographic 5-signal ordering used by `_rank_and_eval`."""
    if not items:
        return []
    w_ret, w_sim, w_fp, w_freq, w_lp = weights

    def _z(arr: np.ndarray) -> np.ndarray:
        sd = float(arr.std())
        return (arr - float(arr.mean())) / (sd if sd > 1e-6 else 1.0)

    z_ret = _z(np.array([x["ret_score"] for x in items], dtype=np.float64))
    z_sim = _z(np.array([x["sim_cosine"] for x in items], dtype=np.float64))
    z_fp = _z(np.array([x["fp_cos"] for x in items], dtype=np.float64))
    z_fr = _z(np.array([x["log_freq"] for x in items], dtype=np.float64))
    z_lp = _z(np.array([x["logp"] for x in items], dtype=np.float64))
    comb = w_ret * z_ret + w_sim * z_sim + w_fp * z_fp + w_freq * z_fr + w_lp * z_lp
    return sorted(
        range(len(items)),
        key=lambda i: (1 if items[i]["exact_formula"] else 0, float(comb[i])),
        reverse=True,
    )


@torch.no_grad()
def _generate_ar_draws(
    model: UniMS2,
    tok: SafeBPETokenizer,
    fvec_t: torch.Tensor,
    hf_t: torch.Tensor,
    fp_probs: torch.Tensor,
    pk_emb: Optional[torch.Tensor],
    pk_m: Optional[torch.Tensor],
    v_atoms: torch.Tensor,
    p_delta: torch.Tensor,
    p_min: torch.Tensor,
    k_star: int,
    n_draws: int,
    device: torch.device,
    temperature: float = 0.85,
    draft_atom_emb: Optional[torch.Tensor] = None,
    draft_atom_mask: Optional[torch.Tensor] = None,
    draft_atom_support: Optional[torch.Tensor] = None,
    draft_keep_mask: Optional[torch.Tensor] = None,
) -> Tuple[List[str], List[float]]:
    smis: List[str] = []
    lps: List[float] = []
    use_amp = (device.type == "cuda")
    if n_draws <= 0:
        return smis, lps

    if draft_atom_emb is None:
        band_mults = (None, 0.50, 0.75, 1.00, 1.25)
        n_b = len(band_mults)
        per_b = [n_draws // n_b + (1 if i < (n_draws % n_b) else 0) for i in range(n_b)]
        for mult, dn in zip(band_mults, per_b):
            if dn <= 0:
                continue
            if mult is None:
                fp_in = fp_probs.unsqueeze(0)
                b_idx, b_p, b_m = extract_active_fp_tokens(fp_in, threshold=0.22, max_bits=192)
            else:
                k_use = max(10, min(192, int(round(mult * k_star))))
                top_idx = torch.topk(fp_probs, k=k_use).indices
                fp_in = torch.zeros_like(fp_probs).unsqueeze(0)
                fp_in[0, top_idx] = 1.0
                b_idx = top_idx.unsqueeze(0)
                b_p = torch.ones((1, k_use), dtype=torch.float32, device=device)
                b_m = torch.ones((1, k_use), dtype=torch.bool, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                c_ctx, c_msk = model.ar_head.build_condition(fvec_t, hf_t, b_idx, b_p, b_m, fp_dense=fp_in)
                seq, lp = model.ar_head.generate_formula_exact(
                    model.trunk,
                    c_ctx.expand(dn, -1, -1), c_msk.expand(dn, -1),
                    peak_ctx=(pk_emb.expand(dn, -1, -1) if pk_emb is not None else None),
                    peak_mask=(pk_m.expand(dn, -1) if pk_m is not None else None),
                    max_new_tokens=36, temperature=temperature, top_p=0.95,
                    formula_vec=fvec_t.expand(dn, -1), has_formula=hf_t.expand(dn),
                    vocab_heavy_atoms=v_atoms, vocab_paren_delta=p_delta, vocab_paren_min=p_min,
                )
            for j in range(dn):
                smis.append(tok.decode(seq[j].tolist()))
                lps.append(float(lp[j].item()))
    else:
        K_p = draft_atom_emb.shape[0]
        per_p = [n_draws // K_p + (1 if i < (n_draws % K_p) else 0) for i in range(K_p)]
        fp_in = fp_probs.unsqueeze(0)
        b_idx, b_p, b_m = extract_active_fp_tokens(fp_in, threshold=0.22, max_bits=192)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            c_ctx, c_msk = model.ar_head.build_condition(fvec_t, hf_t, b_idx, b_p, b_m, fp_dense=fp_in)
            d_mem_all, d_msk_all = model.ar_head.encode_draft_memory(
                draft_atom_emb, draft_atom_mask,
                draft_atom_support=draft_atom_support, draft_keep_mask=draft_keep_mask,
            )
        for pi, dn in enumerate(per_p):
            if dn <= 0:
                continue
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                seq, lp = model.ar_head.generate_formula_exact(
                    model.trunk,
                    c_ctx.expand(dn, -1, -1), c_msk.expand(dn, -1),
                    peak_ctx=(pk_emb.expand(dn, -1, -1) if pk_emb is not None else None),
                    peak_mask=(pk_m.expand(dn, -1) if pk_m is not None else None),
                    max_new_tokens=36, temperature=temperature, top_p=0.95,
                    formula_vec=fvec_t.expand(dn, -1), has_formula=hf_t.expand(dn),
                    vocab_heavy_atoms=v_atoms, vocab_paren_delta=p_delta, vocab_paren_min=p_min,
                    draft_mem=d_mem_all[pi:pi+1].expand(dn, -1, -1),
                    draft_mask=d_msk_all[pi:pi+1].expand(dn, -1),
                )
            for j in range(dn):
                smis.append(tok.decode(seq[j].tolist()))
                lps.append(float(lp[j].item()))
    assert len(smis) == n_draws
    return smis, lps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--max-confirm-mols", type=int, default=200)
    ap.add_argument("--total-draws", type=int, default=512)
    ap.add_argument("--r0-draws", type=int, default=256)
    ap.add_argument("--n-parents", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--weights", type=str, default="1.5,1.0,1.0,0.4,1.0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if not (0 < args.r0_draws <= args.total_draws):
        raise ValueError(f"Require 0 < r0_draws <= total_draws, got r0={args.r0_draws}, total={args.total_draws}")
    if args.n_parents <= 0:
        raise ValueError(f"Require n_parents > 0, got {args.n_parents}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")
    ws = Path(args.workspace)
    tok = SafeBPETokenizer.load(ws / "data_cache/smiles_bpe_2048.json")
    model, _ = load_unims2_checkpoint(args.ckpt, device)
    assert model.ar_head is not None and model.cfg.use_edit_adapter, "Requires use_edit_adapter=True checkpoint!"

    rows = load_massspecgym_tsv(Path(args.data_root) / "msgym/MassSpecGym1.5.tsv")
    train_rows = [r for r in rows if r["fold"].strip() == "train"]
    val_rows = [r for r in rows if r["fold"].strip() == "val"]
    panels = json.loads((ws / "data_cache/val_panels.json").read_text())
    confirm_rows = _stratified_unique_rows(
        [r for r in val_rows if r["identifier"].strip() in set(panels["val_confirm_3k"])],
        args.max_confirm_mols,
    )
    bit_a, bit_b = _fit_train_active_bit_rule(train_rows)

    v_atoms = torch.from_numpy(tok.compute_vocab_heavy_atom_table()).to(device)
    pd_np, pm_np = compute_vocab_paren_tables(tok)
    p_delta = torch.from_numpy(pd_np).to(device)
    p_min = torch.from_numpy(pm_np).to(device)
    w5 = tuple(float(x) for x in args.weights.split(","))

    arms = ("0_pure_ar", "1_edit_random", "2_edit_sim_only", "3_edit_ret_only", "4_edit_dual_attr")
    arm_panels: Dict[str, Dict[str, object]] = {
        a: {"trues": [], "cand_tables": [], "raw_valid_cnts": [], "raw_form_cnts": [], "total_draws": args.total_draws, "unk_form_recall": 1.0}
        for a in arms
    }

    use_sf = bool(model.cfg.use_subform)
    use_lp = bool(model.cfg.use_live_peaks)
    edit_draws = args.total_draws - args.r0_draws
    t0 = time.perf_counter()

    for qi, r in enumerate(confirm_rows):
        q_seed = int.from_bytes(hashlib.blake2b(f"{args.seed}|evo|{r['identifier']}".encode(), digest_size=4).digest(), "big")
        torch.manual_seed(q_seed)
        np.random.seed(q_seed)

        tsmi = r["smiles"].strip()
        tmol = mol_from_smiles(tsmi)
        tf = mol_formula(tmol)
        fvec_np, _ = formula_to_vector(tf)
        fvec_t = torch.from_numpy(fvec_np).unsqueeze(0).to(device)
        hf_t = torch.ones((1,), dtype=torch.bool, device=device)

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

        sf_t = torch.from_numpy(annotate_peaks_subformula(pm_np, fvec_np, adduct=ad_str)).unsqueeze(0).to(device) if use_sf else None
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            so = model.encode_spectrum(pf, pm, pk_m, ad_t, in_t, ce_t, formula_vec=fvec_t, has_formula=hf_t, subform_feats=sf_t)
            z_spec_ret = model.retrieval_head.project_spec(so["peak_emb"], pk_m)[0]
            fp_probs = torch.sigmoid(so["fp_logits"][0].float())
        fp_probs_np = fp_probs.cpu().numpy()
        fp_norm = max(float(np.linalg.norm(fp_probs_np)), 1e-6)
        pk_emb = so["peak_emb"] if use_lp else None
        pk_mask_use = pk_m if use_lp else None
        n_heavy = max(4, int(fvec_np.sum() - fvec_np[ELEMENT_TO_ID["H"]]))
        k_star = max(12, min(192, int(round(bit_a * n_heavy + bit_b))))

        r0_smis, r0_lps = _generate_ar_draws(
            model, tok, fvec_t, hf_t, fp_probs, pk_emb, pk_mask_use, v_atoms, p_delta, p_min, k_star, args.r0_draws, device, args.temperature
        )
        r0_extra_smis, r0_extra_lps = _generate_ar_draws(
            model, tok, fvec_t, hf_t, fp_probs, pk_emb, pk_mask_use, v_atoms, p_delta, p_min, k_star, edit_draws, device, args.temperature
        )

        def _build_table(smis_in: List[str], lps_in: List[float], need_attr: bool = False):
            v_cnt = f_cnt = 0
            agg: Dict[str, Dict[str, object]] = {}
            for s, lp in zip(smis_in, lps_in):
                m = mol_from_smiles(s)
                if m is None or m.GetNumAtoms() == 0:
                    continue
                v_cnt += 1
                f_ok = (mol_formula(m) == tf)
                if f_ok:
                    f_cnt += 1
                csmi = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                if csmi not in agg:
                    agg[csmi] = {"smiles": csmi, "mol": m, "freq": 1, "logp": lp, "exact_formula": f_ok}
                else:
                    agg[csmi]["freq"] = int(agg[csmi]["freq"]) + 1
                    agg[csmi]["logp"] = max(float(agg[csmi]["logp"]), lp)
            c_list = list(agg.values())
            if not c_list:
                return [], v_cnt, f_cnt
            c_smis = [str(c["smiles"]) for c in c_list]
            can_sim = ad_str in ("[M+H]+", "[M+Na]+")

            ret_scores = np.zeros(len(c_list), dtype=np.float32)
            sim_scores = np.zeros(len(c_list), dtype=np.float32)
            sim_attrs: List[Optional[np.ndarray]] = [None] * len(c_list)
            ret_attrs: List[Optional[np.ndarray]] = [None] * len(c_list)

            if can_sim:
                sc_out = score_and_attribute_candidates(
                    model, z_spec_ret, mz, it, prec, ad_str, ad_id, in_id, ce_id,
                    c_smis, device, alpha_ret=0.60, strict_smiles=True, skip_attribution=(not need_attr),
                )
                for sc in sc_out:
                    oi = int(sc["orig_idx"])
                    if 0 <= oi < len(c_list):
                        ret_scores[oi] = float(sc["ret_score"])
                        sim_scores[oi] = float(sc["sim_cosine"])
                        if need_attr:
                            sim_attrs[oi] = sc.get("sim_atom_attr")
                            ret_attrs[oi] = sc.get("ret_atom_attr")
            else:
                graphs = [featurize_mol_graph(c["mol"]) for c in c_list]
                gb = {k: v.to(device) for k, v in collate_mol_graphs(graphs).items()}
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    ha, _ = model.encode_molecule(**gb, for_sim=False)
                    zm = model.retrieval_head.project_mol(ha, gb["atom_mask"])
                    zs = z_spec_ret.unsqueeze(0)
                    ret_scores = model.retrieval_head.pairwise_maxsim(zs, pk_m, zm, gb["atom_mask"])[0].float().cpu().numpy()
                    if need_attr:
                        # Compute per-atom inverse MaxSim support directly for unsupported sim adducts
                        sim_mat = torch.einsum("pd,bad->bpa", z_spec_ret.float(), zm.float())
                        a_sup = sim_mat.float().max(dim=1).values.cpu().numpy()
                        for oi, g in enumerate(graphs):
                            na = len(g["atomic_nums"])
                            ret_attrs[oi] = a_sup[oi, :na].astype(np.float32)

            tbl = []
            for oi, c in enumerate(c_list):
                cfp = morgan_fp(c["mol"], n_bits=4096, radius=2, as_numpy=True).astype(np.float32)
                s_fp = float(np.dot(cfp, fp_probs_np) / (np.linalg.norm(cfp) * fp_norm + 1e-6))
                row_d: Dict[str, object] = {
                    "smiles": c["smiles"],
                    "ret_score": float(ret_scores[oi]),
                    "sim_cosine": float(sim_scores[oi]),
                    "fp_cos": s_fp,
                    "log_freq": math.log1p(int(c["freq"])),
                    "logp": float(c["logp"]),
                    "exact_formula": bool(c["exact_formula"]),
                }
                if need_attr:
                    row_d["sim_atom_attr"] = sim_attrs[oi]
                    row_d["ret_atom_attr"] = ret_attrs[oi]
                tbl.append(row_d)
            return tbl, v_cnt, f_cnt

        all_ar_smis = r0_smis + r0_extra_smis
        all_ar_lps = r0_lps + r0_extra_lps
        assert len(all_ar_smis) == args.total_draws
        t_ar, vc_ar, fc_ar = _build_table(all_ar_smis, all_ar_lps, need_attr=False)
        arm_panels["0_pure_ar"]["trues"].append(tsmi)
        arm_panels["0_pure_ar"]["cand_tables"].append(t_ar)
        arm_panels["0_pure_ar"]["raw_valid_cnts"].append(vc_ar)
        arm_panels["0_pure_ar"]["raw_form_cnts"].append(fc_ar)

        # Score Round-0 WITH exact per-atom attribution & rank parents with EXACT `_rank_and_eval` ordering!
        t_r0, _, _ = _build_table(r0_smis, r0_lps, need_attr=True)
        p_ord = _rank_candidate_indices(t_r0, w5)
        parents = [t_r0[i] for i in p_ord[:args.n_parents]]

        if parents and edit_draws > 0:
            p_graphs = [featurize_mol_graph(mol_from_smiles(str(p["smiles"]))) for p in parents]
            pg_b = {k: v.to(device) for k, v in collate_mol_graphs(p_graphs).items()}
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                p_emb, _ = model.encode_molecule(**pg_b, for_sim=False)
            p_mask = pg_b["atom_mask"]
            K_p, max_a = p_mask.shape

            # Precompute parent dual attribution & exact keep labels once (for distribution-matched random control!)
            parent_dual_ca: List[np.ndarray] = []
            parent_dual_keep: List[np.ndarray] = []
            for pi, p in enumerate(parents):
                na = int(p_mask[pi].sum().item())
                sa = p.get("sim_atom_attr")
                ra = p.get("ret_atom_attr")
                sa_arr = np.zeros(na, dtype=np.float32) if (sa is None or len(sa) != na) else np.asarray(sa, dtype=np.float32)
                ra_arr = np.zeros(na, dtype=np.float32) if (ra is None or len(ra) != na) else np.asarray(ra, dtype=np.float32)
                ca_dual = fuse_dual_atom_attribution(sa_arr, ra_arr, lam=0.5)
                thr = float(np.quantile(ca_dual, 0.35)) if na > 2 else 0.0
                parent_dual_ca.append(ca_dual)
                parent_dual_keep.append((ca_dual >= thr).astype(np.bool_))

            for arm_idx, (arm_name, mode_attr) in enumerate((
                ("1_edit_random", "random"),
                ("2_edit_sim_only", "sim"),
                ("3_edit_ret_only", "ret"),
                ("4_edit_dual_attr", "dual"),
            )):
                d_sup = torch.zeros((K_p, max_a), dtype=torch.float32, device=device)
                d_keep = torch.zeros((K_p, max_a), dtype=torch.bool, device=device)
                # Process-independent deterministic blake2b seed for random permutation control!
                arm_seed = int.from_bytes(hashlib.blake2b(f"{q_seed}|{arm_name}".encode(), digest_size=4).digest(), "big")
                rng_a = np.random.default_rng(arm_seed)
                for pi, p in enumerate(parents):
                    na = int(p_mask[pi].sum().item())
                    if mode_attr == "dual":
                        ca = parent_dual_ca[pi]
                        kp = parent_dual_keep[pi]
                    elif mode_attr == "random":
                        perm = rng_a.permutation(na)
                        ca = parent_dual_ca[pi][perm]
                        kp = parent_dual_keep[pi][perm]
                    else:
                        sa = p.get("sim_atom_attr")
                        ra = p.get("ret_atom_attr")
                        sa_arr = np.zeros(na, dtype=np.float32) if (sa is None or len(sa) != na) else np.asarray(sa, dtype=np.float32)
                        ra_arr = np.zeros(na, dtype=np.float32) if (ra is None or len(ra) != na) else np.asarray(ra, dtype=np.float32)
                        ca = fuse_dual_atom_attribution(sa_arr, ra_arr, lam=(1.0 if mode_attr == "sim" else 0.0))
                        thr = float(np.quantile(ca, 0.35)) if na > 2 else 0.0
                        kp = (ca >= thr).astype(np.bool_)
                    d_sup[pi, :na] = torch.from_numpy(ca).to(device)
                    d_keep[pi, :na] = torch.from_numpy(kp).to(device)

                ed_smis, ed_lps = _generate_ar_draws(
                    model, tok, fvec_t, hf_t, fp_probs, pk_emb, pk_mask_use, v_atoms, p_delta, p_min, k_star, edit_draws, device, args.temperature,
                    draft_atom_emb=p_emb, draft_atom_mask=p_mask, draft_atom_support=d_sup, draft_keep_mask=d_keep,
                )
                merged_smis = r0_smis + ed_smis
                merged_lps = r0_lps + ed_lps
                assert len(merged_smis) == args.total_draws
                t_m, vc_m, fc_m = _build_table(merged_smis, merged_lps, need_attr=False)
                arm_panels[arm_name]["trues"].append(tsmi)
                arm_panels[arm_name]["cand_tables"].append(t_m)
                arm_panels[arm_name]["raw_valid_cnts"].append(vc_m)
                arm_panels[arm_name]["raw_form_cnts"].append(fc_m)
        else:
            for arm_name in arms[1:]:
                arm_panels[arm_name]["trues"].append(tsmi)
                arm_panels[arm_name]["cand_tables"].append(t_ar)
                arm_panels[arm_name]["raw_valid_cnts"].append(vc_ar)
                arm_panels[arm_name]["raw_form_cnts"].append(fc_ar)

        if (qi + 1) % 25 == 0 or (qi + 1) == len(confirm_rows):
            print(f"[EvoEdit Eval] {qi+1}/{len(confirm_rows)} molecules ({time.perf_counter()-t0:.1f}s)", flush=True)

    results = {}
    for arm_name in arms:
        ev = _rank_and_eval(arm_panels[arm_name], w5, compute_mces_flag=True, with_ci=True)
        results[arm_name] = ev
        print(
            f"  [EvoEdit {arm_name:18s}] Top1={100*ev['top1_acc']:.2f}% Top10={100*ev['top10_acc']:.2f}% "
            f"RawHit={100*ev['raw_hit_any']:.2f}% Tani={ev['top1_tanimoto']:.4f} MCES={ev['top1_mces']:.2f} "
            f"Valid={100*ev['raw_validity']:.1f}% Form={100*ev['raw_formula_match']:.1f}%",
            flush=True,
        )

    out_d = {
        "ckpt": args.ckpt,
        "n_mols": len(confirm_rows),
        "total_draws": args.total_draws,
        "r0_draws": args.r0_draws,
        "weights": list(w5),
        "arms": results,
        "elapsed_sec": time.perf_counter() - t0,
    }
    if args.out:
        save_json(out_d, args.out)
        print(f"Saved EvoEdit 5-arm causal ablation to {args.out}", flush=True)


if __name__ == "__main__":
    main()
