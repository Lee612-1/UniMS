"""Pillar 2 (UniMS 3.0): Self-Verifying Spectral GRPO Post-Training.

Exploits the unique property of a UNIFIED bidirectional spectral-molecular foundation model:
the model's OWN frozen internal verifier (RDKit chemical validity + exact formula conservation +
Peak<->Atom MaxSim + Exact-Mass DAG-3 Simulation Cosine + Internal FP Posterior) serves as a
100% self-contained, zero-external-tool Verifiable Reward Model for on-policy Group-Relative Policy
Optimization (GRPO) of the Causal AR SMILES Decoder!

Key mathematical & engineering safeguards (audited):
  1. Pure self-verifying default (`--gt-tani-weight 0.0`): reward uses ONLY the spectrum S and
     optional formula F — zero ground-truth SMILES needed! Unknown-F queries derive `k*` solely
     from `fp_probs` with zero formula leakage!
  2. Exact rollout-to-scoring policy identity: disables nucleus truncation (`top_p=1.0`), applies
     the IDENTICAL prefix feasibility mask + temperature across rollout, old, current, and ref
     policies, and runs differentiable scoring in eval mode (unchanged policy ratio == 1.000000).
  3. Exact categorical forward KL on the common feasible support at each prefix (`sum p_cur * (log p_cur - log p_ref)`
     in FP32) — zero clamp bias, exact gradient, guaranteed >= 0.
  4. Frozen isolated `mol_trunk` & verifier; strict DDP-safe forward (`mode='ar_tok_logprobs'`,
     disabled peak/SimLoRA branches frozen cleanly); device-aware dtype (BF16 on CUDA, FP32 on CPU).
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import Descriptors
from torch.nn.parallel import DistributedDataParallel as DDP

from unims_v2.chem import formula_to_vector, inchikey14, mol_formula, mol_from_smiles, morgan_fp, normalize_formula
from unims_v2.constants import (
    ADDUCT_CHARGE,
    ADDUCT_MASS_SHIFT,
    ADDUCT_TO_ID,
    ADDUCT_UNK_ID,
    DEFAULT_DATA_ROOT,
    DEFAULT_WORKSPACE,
    ELEMENT_TO_ID,
    INSTRUMENT_TO_ID,
    INSTRUMENT_UNK_ID,
    N_ELEMENTS,
    ce_to_bin,
    normalize_instrument,
)
from unims_v2.data.manifests import load_massspecgym_tsv, save_json
from unims_v2.models.ar_decoder import compute_vocab_paren_tables
from unims_v2.models.mdlm import extract_active_fp_tokens
from unims_v2.models.mol_encoder import SharedChemTrunk, collate_mol_graphs, featurize_mol_graph
from unims_v2.models.unims import UniMS2, load_unims2_checkpoint
from unims_v2.scripts.eval_ar_multiband import _fit_train_active_bit_rule, _stratified_unique_rows
from unims_v2.scripts.eval_benchmark import score_and_attribute_candidates
from unims_v2.scripts.train_ar_lora_adapt import _quick_val_ar
from unims_v2.spectra import annotate_peaks_subformula, parse_peak_csv, select_and_featurize_peaks
from unims_v2.tokenizer import SafeBPETokenizer


def _init_dist() -> Tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45))
        return rank, world, local_rank, torch.device(f"cuda:{local_rank}")
    return 0, 1, 0, torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _tanimoto_binary_np(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.logical_and(a > 0.5, b > 0.5).sum())
    union = float(np.logical_or(a > 0.5, b > 0.5).sum())
    return inter / max(union, 1.0)


def _encode_single_query_for_grpo(
    model: UniMS2,
    row: Dict[str, str],
    device: torch.device,
    bit_a: float,
    bit_b: float,
    rng: np.random.Generator,
    known_formula: bool = True,
    need_gt_mol: bool = False,
) -> Dict[str, object]:
    """Encode one training spectrum with frozen internal spec_encoder (zero formula leakage on Unknown-F!)."""
    mz, it = parse_peak_csv(row["mzs"], row["intensities"])
    prec = float(row["precursor_mz"])
    pf_np, pm_np = select_and_featurize_peaks(mz, it, prec)
    pf = torch.from_numpy(pf_np).unsqueeze(0).to(device)
    pm = torch.from_numpy(pm_np).unsqueeze(0).to(device)
    pk_m = torch.ones((1, len(pm_np)), dtype=torch.bool, device=device)

    ad_str = (row.get("adduct") or "[M+H]+").strip()
    ad_id = ADDUCT_TO_ID.get(ad_str, ADDUCT_UNK_ID)
    inorm = normalize_instrument(row.get("instrument_type"))
    in_id = INSTRUMENT_TO_ID.get(inorm, INSTRUMENT_UNK_ID) if inorm else INSTRUMENT_UNK_ID
    ce_raw = row.get("collision_energy")
    ce_v = float(ce_raw) if (ce_raw is not None and str(ce_raw).strip() not in ("", "nan", "None")) else None
    ce_id = ce_to_bin(ce_v)
    ad_t = torch.tensor([ad_id], device=device)
    in_t = torch.tensor([in_id], device=device)
    ce_t = torch.tensor([ce_id], device=device)

    tf_str = normalize_formula(row.get("formula")) or ""
    smi_raw = (row.get("smiles") or "").strip()
    tmol = mol_from_smiles(smi_raw) if (smi_raw and (need_gt_mol or (known_formula and not tf_str))) else None
    if known_formula:
        if not tf_str and tmol is not None:
            tf_str = normalize_formula(mol_formula(tmol)) or ""
        fvec_np, _ = formula_to_vector(tf_str)
    else:
        # Strictly ZERO formula vector on Unknown-F (zero heavy-atom leakage!)
        fvec_np = np.zeros(N_ELEMENTS, dtype=np.int64)
        tf_str = ""

    fvec_t = torch.from_numpy(fvec_np).unsqueeze(0).to(device)
    hf_t = torch.tensor([known_formula], dtype=torch.bool, device=device)

    use_sf = bool(model.cfg.use_subform)
    sf_t = None
    if known_formula and use_sf:
        sf_np = annotate_peaks_subformula(pm_np, fvec_np, adduct=ad_str)
        sf_t = torch.from_numpy(sf_np).unsqueeze(0).to(device)

    use_amp = (device.type == "cuda")
    use_fp_lora = bool(getattr(model.cfg, "use_spec_fp_lora", False))
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        so = model.encode_spectrum(
            pf, pm, pk_m, ad_t, in_t, ce_t,
            formula_vec=(fvec_t if known_formula else None),
            has_formula=hf_t,
            subform_feats=sf_t,
            for_fp=False,
        )
        z_spec_ret = model.retrieval_head.project_spec(so["peak_emb"], pk_m)[0]
        if use_fp_lora:
            so_fp = model.encode_spectrum(
                pf, pm, pk_m, ad_t, in_t, ce_t,
                formula_vec=(fvec_t if known_formula else None),
                has_formula=hf_t,
                subform_feats=sf_t,
                for_fp=True,
            )
            fp_probs = torch.sigmoid(so_fp["fp_logits"][0].float())  # [4096]
        else:
            fp_probs = torch.sigmoid(so["fp_logits"][0].float())  # [4096]
        fp_norm = float(fp_probs.norm().item())

    if known_formula:
        n_heavy = max(4, int(fvec_np.sum() - fvec_np[ELEMENT_TO_ID["H"]]))
        k_star = max(12, min(192, int(round(bit_a * n_heavy + bit_b))))
    else:
        # Strictly spectrum-derived active bit count on Unknown-F!
        k_star = max(12, min(160, int((fp_probs >= 0.22).sum().item())))

    use_topk = bool(rng.random() < 0.65)
    if use_topk:
        mult = float(rng.uniform(0.45, 1.35))
        k_use = max(10, min(192, int(round(mult * k_star))))
        top_idx = torch.topk(fp_probs, k=k_use).indices
        fp_in = torch.zeros_like(fp_probs)
        fp_in[top_idx] = 1.0
        b_idx = top_idx.unsqueeze(0)
        b_p = torch.ones((1, k_use), dtype=torch.float32, device=device)
        b_m = torch.ones((1, k_use), dtype=torch.bool, device=device)
    else:
        fp_in = fp_probs
        b_idx, b_p, b_m = extract_active_fp_tokens(fp_probs.unsqueeze(0), threshold=0.22, max_bits=192)

    return {
        "tmol": tmol,
        "tf": tf_str,
        "known_formula": known_formula,
        "fvec_t": fvec_t,
        "hf_t": hf_t,
        "fp_probs": fp_probs,
        "fp_norm": fp_norm,
        "fp_in": fp_in.unsqueeze(0),
        "b_idx": b_idx,
        "b_p": b_p,
        "b_m": b_m,
        "peak_emb": so["peak_emb"].detach(),
        "peak_mask": pk_m,
        "z_spec_ret": z_spec_ret.detach(),
        "exp_mz": mz,
        "exp_int": it,
        "prec": prec,
        "ad_str": ad_str,
        "ad_id": ad_id,
        "in_id": in_id,
        "ce_id": ce_id,
    }


def _score_group_rewards(
    raw_model: UniMS2,
    qinfo: Dict[str, object],
    decoded_smiles: List[str],
    device: torch.device,
    w_ret: float = 0.45,
    w_sim: float = 0.30,
    w_fp: float = 0.25,
    dup_decay: float = 0.50,
    gt_tani_weight: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compute 100%-internal verifiable chemical + spectral rewards for a group of G rollouts."""
    G = len(decoded_smiles)
    rewards = np.zeros(G, dtype=np.float32)
    valid_mols: List[Chem.Mol] = []
    valid_smis: List[str] = []
    valid_g_idxs: List[int] = []
    ik_list: List[str] = [""] * G

    known_formula = bool(qinfo["known_formula"])
    tf = str(qinfo["tf"])
    n_valid = 0
    n_form_known = 0
    for g, smi in enumerate(decoded_smiles):
        m = mol_from_smiles(smi)
        if m is None or m.GetNumAtoms() == 0:
            rewards[g] = 0.0
            continue
        n_valid += 1
        csmi = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        ik = inchikey14(m) or csmi
        ik_list[g] = ik
        if known_formula:
            f_ok = (mol_formula(m) == tf)
            if f_ok:
                n_form_known += 1
            else:
                rewards[g] = 0.15
                continue
        valid_mols.append(m)
        valid_smis.append(csmi)
        valid_g_idxs.append(g)

    # Deduplicate valid eligible candidates before calling GPU verifier
    uniq_smis: List[str] = []
    uniq_mols: List[Chem.Mol] = []
    smi_to_u: Dict[str, int] = {}
    for smi, m in zip(valid_smis, valid_mols):
        if smi not in smi_to_u:
            smi_to_u[smi] = len(uniq_smis)
            uniq_smis.append(smi)
            uniq_mols.append(m)

    u_scores = np.zeros(len(uniq_smis), dtype=np.float32)
    mean_ret = mean_sim = mean_fp = 0.0
    if uniq_smis:
        fp_probs_np = qinfo["fp_probs"].cpu().numpy()
        fp_norm = max(float(qinfo["fp_norm"]), 1e-6)
        ad_str = str(qinfo["ad_str"])
        can_sim = ad_str in ("[M+H]+", "[M+Na]+")
        use_amp = (device.type == "cuda")

        rets = np.zeros(len(uniq_smis), dtype=np.float32)
        sims = np.zeros(len(uniq_smis), dtype=np.float32)
        if can_sim:
            with torch.no_grad():
                cand_sc = score_and_attribute_candidates(
                    raw_model,
                    qinfo["z_spec_ret"],
                    qinfo["exp_mz"],
                    qinfo["exp_int"],
                    float(qinfo["prec"]),
                    ad_str,
                    int(qinfo["ad_id"]),
                    int(qinfo["in_id"]),
                    int(qinfo["ce_id"]),
                    uniq_smis,
                    device,
                    alpha_ret=0.60,
                    strict_smiles=True,
                    skip_attribution=True,
                )
            for item in cand_sc:
                oi = int(item["orig_idx"])
                if 0 <= oi < len(uniq_smis):
                    rets[oi] = float(item["ret_score"])
                    sims[oi] = float(item["sim_cosine"])
        else:
            # Retrieval-only path for unsupported simulation adducts
            graphs = [featurize_mol_graph(m) for m in uniq_mols]
            gb = {k: v.to(device) for k, v in collate_mol_graphs(graphs).items()}
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                ha, _ = raw_model.encode_molecule(**gb, for_sim=False)
                zm = raw_model.retrieval_head.project_mol(ha, gb["atom_mask"])
                zs = qinfo["z_spec_ret"].unsqueeze(0)
                sm_mask = qinfo["peak_mask"]
                rets = raw_model.retrieval_head.pairwise_maxsim(zs, sm_mask, zm, gb["atom_mask"])[0].float().cpu().numpy()

        rets_01 = np.clip((rets - 0.15) / 0.70, 0.0, 1.0)
        sims_01 = np.clip(sims, 0.0, 1.0)
        fps_01 = np.zeros(len(uniq_smis), dtype=np.float32)
        gt_tani = np.zeros(len(uniq_smis), dtype=np.float32)
        true_fp = (
            morgan_fp(qinfo["tmol"], n_bits=4096, radius=2, as_numpy=True)
            if (gt_tani_weight > 0.0 and qinfo["tmol"] is not None)
            else None
        )

        for ui, m in enumerate(uniq_mols):
            cfp = morgan_fp(m, n_bits=4096, radius=2, as_numpy=True).astype(np.float32)
            fps_01[ui] = float(np.dot(cfp, fp_probs_np) / (np.linalg.norm(cfp) * fp_norm + 1e-6))
            if true_fp is not None:
                gt_tani[ui] = _tanimoto_binary_np(cfp, true_fp)

        if can_sim:
            spec_comb = w_ret * rets_01 + w_sim * sims_01 + w_fp * fps_01
        else:
            w_sum = max(w_ret + w_fp, 1e-6)
            spec_comb = (w_ret / w_sum) * rets_01 + (w_fp / w_sum) * fps_01

        if gt_tani_weight > 0.0:
            spec_comb = (1.0 - gt_tani_weight) * spec_comb + gt_tani_weight * gt_tani

        if not known_formula:
            # Enforce exact precursor-mass conservation on Unknown-F / unlabeled GeMS spectra!
            prec_q = float(qinfo["prec"])
            is_gems = bool(qinfo.get("is_unlabeled_gems", False))
            mass_mult = np.ones(len(uniq_mols), dtype=np.float32)
            for ui, m in enumerate(uniq_mols):
                em = float(Descriptors.ExactMolWt(m))
                if is_gems:
                    # GeMS forward simulation assumes [M+H]+; verify exact [M+H]+ precursor mass!
                    dm = abs((em + ADDUCT_MASS_SHIFT["[M+H]+"]) - prec_q)
                else:
                    sh = ADDUCT_MASS_SHIFT.get(ad_str, ADDUCT_MASS_SHIFT["[M+H]+"])
                    z = max(abs(ADDUCT_CHARGE.get(ad_str, 1)), 1)
                    dm = abs((em + sh) / float(z) - prec_q)
                if dm > 0.05:
                    mass_mult[ui] = float(0.15 + 0.85 * math.exp(-dm / 1.5))
            u_scores = (0.35 + 0.65 * np.clip(spec_comb, 0.0, 1.0)) * mass_mult
        else:
            u_scores = 0.35 + 0.65 * np.clip(spec_comb, 0.0, 1.0)
        mean_ret = float(rets.mean())
        mean_sim = float(sims.mean())
        mean_fp = float(fps_01.mean())

    # Assign rewards with within-group duplicate dampening (prevents mode collapse!)
    seen_counts: Dict[str, int] = defaultdict(int)
    for g, smi in zip(valid_g_idxs, valid_smis):
        ik = ik_list[g]
        c = seen_counts[ik]
        seen_counts[ik] += 1
        base_r = float(u_scores[smi_to_u[smi]])
        rewards[g] = base_r * (dup_decay ** min(c, 3))

    stats: Dict[str, float] = {
        "r_mean": float(rewards.mean()),
        "r_std": float(rewards.std()),
        "valid_rate": n_valid / max(G, 1),
        "uniq_rate": len(uniq_smis) / max(G, 1),
        "v_ret": mean_ret,
        "v_sim": mean_sim,
        "v_fp": mean_fp,
    }
    if known_formula:
        stats["known_form_rate"] = n_form_known / max(G, 1)
    return rewards, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=str, required=True)
    ap.add_argument("--run-name", type=str, default="unims3_ar_grpo_selfver")
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--spectra-per-gpu", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.90)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--beta-kl", type=float, default=0.04, help="Exact categorical forward-KL penalty on feasible support")
    ap.add_argument("--clip-eps", type=float, default=0.20)
    ap.add_argument("--dup-decay", type=float, default=0.50)
    ap.add_argument("--gt-tani-weight", type=float, default=0.0)
    ap.add_argument("--unknown-formula-prob", type=float, default=0.15)
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rank, world, local_rank, device = _init_dist()
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    use_amp = (device.type == "cuda")
    score_dtype = torch.bfloat16 if use_amp else torch.float32

    ws = Path(args.workspace)
    cache_dir = ws / "data_cache"
    run_dir = ws / "runs" / args.run_name
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    tok = SafeBPETokenizer.load(cache_dir / "smiles_bpe_2048.json")
    rows = load_massspecgym_tsv(Path(args.data_root) / "msgym/MassSpecGym1.5.tsv")
    train_rows = [r for r in rows if r["fold"].strip() == "train"]
    val_rows = [r for r in rows if r["fold"].strip() == "val"]
    panels = json.loads((cache_dir / "val_panels.json").read_text())
    val_debug_84 = _stratified_unique_rows(
        [r for r in val_rows if r["identifier"].strip() in set(panels["val_debug_500"])],
        max_queries=84,
    )

    bit_a, bit_b = _fit_train_active_bit_rule(train_rows)

    ik_counts = Counter((r.get("inchikey") or "").strip()[:14] or r["smiles"].strip() for r in train_rows)
    probs = np.array([1.0 / math.sqrt(ik_counts[(r.get("inchikey") or "").strip()[:14] or r["smiles"].strip()]) for r in train_rows], dtype=np.float64)
    probs /= probs.sum()

    model, ck = load_unims2_checkpoint(args.base_ckpt, device)
    assert model.ar_head is not None, "GRPO requires a unified checkpoint with use_ar_decoder=True!"

    # Isolate frozen mol_trunk (enable_cross_attn=False!) from trainable decoder trunk if checkpoint had shared_trunk=True
    if model.cfg.shared_trunk or (model.mol_trunk is model.trunk):
        iso_mol = SharedChemTrunk(
            dim=model.cfg.dim, n_layers=model.cfg.trunk_layers, n_heads=model.cfg.trunk_heads,
            dropout=model.cfg.dropout, enable_cross_attn=False,
        ).to(device)
        t_sd = model.trunk.state_dict()
        m_sd = iso_mol.state_dict()
        iso_mol.load_state_dict({k: v for k, v in t_sd.items() if k in m_sd and m_sd[k].shape == v.shape}, strict=True)
        model.mol_trunk = iso_mol.eval()
        model.cfg.shared_trunk = False

    # Frozen reference policy (ONLY trunk + ar_head in device-appropriate dtype)
    ref_trunk = copy.deepcopy(model.trunk).to(device=device, dtype=score_dtype).eval()
    ref_ar_head = copy.deepcopy(model.ar_head).to(device=device, dtype=score_dtype).eval()
    for p in list(ref_trunk.parameters()) + list(ref_ar_head.parameters()):
        p.requires_grad_(False)

    # Freeze ENTIRE verifier & conditioning encoders; train ONLY active causal AR policy weights!
    for p in model.parameters():
        p.requires_grad_(False)
    for layer in model.trunk.layers:
        for name, p in layer.named_parameters():
            if (not model.cfg.use_live_peaks) and name.startswith(("cn2", "cq2", "ckv2", "cq2_norm", "ck2_norm", "cproj2", "peak_gate")):
                continue
            p.requires_grad_(True)
    for p in model.trunk.final_norm.parameters():
        p.requires_grad_(True)
    model.ar_head.tok_emb.weight.requires_grad_(True)  # weight-tied with lm_head
    model.ar_head.form_global_scale.requires_grad_(True)
    train_params = [p for p in model.parameters() if p.requires_grad]

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=False) if world > 1 else model
    opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.98))
    warmup = min(50, max(10, args.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / max(warmup, 1) if s < warmup else 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(args.steps - warmup, 1))),
    )

    v_atoms = torch.from_numpy(tok.compute_vocab_heavy_atom_table()).to(device)
    pd_np, pm_np = compute_vocab_paren_tables(tok)
    p_delta = torch.from_numpy(pd_np).to(device)
    p_min = torch.from_numpy(pm_np).to(device)

    if rank == 0:
        print(
            f"[Spectral-GRPO] Loaded {args.base_ckpt} | trainable={sum(p.numel() for p in train_params)/1e6:.2f}M | "
            f"steps={args.steps}, G={args.group_size}, specs/gpu={args.spectra_per_gpu}x{world}, "
            f"temp={args.temperature}, top_p=1.0 (exact policy match), beta_kl={args.beta_kl}, dup_decay={args.dup_decay}, gt_tani_w={args.gt_tani_weight}",
            flush=True,
        )

    rng = np.random.default_rng(args.seed + 7919 * rank)
    raw_m = ddp_model.module if world > 1 else ddp_model
    use_lp = bool(raw_m.cfg.use_live_peaks)
    best_score = -1.0
    t_start = time.perf_counter()
    log_buf: Dict[str, List[float]] = defaultdict(list)

    for step in range(1, args.steps + 1):
        # 1. Rollout phase (eval mode + top_p=1.0 for exact rollout/scoring distribution match!)
        raw_m.eval()
        all_seq_ids: List[torch.Tensor] = []
        all_feas: List[torch.Tensor] = []
        all_adv: List[float] = []
        all_cond_ctx: List[torch.Tensor] = []
        all_cond_mask: List[torch.Tensor] = []
        all_peak_ctx: List[Optional[torch.Tensor]] = []
        all_peak_mask: List[Optional[torch.Tensor]] = []

        chosen = rng.choice(len(train_rows), size=args.spectra_per_gpu, replace=False, p=probs)
        for idx in chosen:
            r = train_rows[int(idx)]
            kf = bool(rng.random() >= args.unknown_formula_prob)
            qinfo = _encode_single_query_for_grpo(
                raw_m, r, device, bit_a, bit_b, rng,
                known_formula=kf, need_gt_mol=(args.gt_tani_weight > 0.0),
            )

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                c_ctx, c_msk = raw_m.ar_head.build_condition(
                    qinfo["fvec_t"], qinfo["hf_t"], qinfo["b_idx"], qinfo["b_p"], qinfo["b_m"],
                    fp_dense=qinfo["fp_in"],
                )
                c_ctx_g = c_ctx.expand(args.group_size, -1, -1).contiguous()
                c_msk_g = c_msk.expand(args.group_size, -1).contiguous()
                pk_ctx_g = qinfo["peak_emb"].expand(args.group_size, -1, -1).contiguous() if use_lp else None
                pk_msk_g = qinfo["peak_mask"].expand(args.group_size, -1).contiguous() if use_lp else None
                fv_g = qinfo["fvec_t"].expand(args.group_size, -1).contiguous()
                hf_g = qinfo["hf_t"].expand(args.group_size).contiguous()

                # top_p=1.0 ensures exact distributional identity between rollout sampling & masked softmax scoring!
                seq_ids, _ = raw_m.ar_head.generate_formula_exact(
                    raw_m.trunk, c_ctx_g, c_msk_g,
                    peak_ctx=pk_ctx_g, peak_mask=pk_msk_g,
                    max_new_tokens=36, temperature=args.temperature, top_p=1.0,
                    formula_vec=fv_g, has_formula=hf_g,
                    vocab_heavy_atoms=v_atoms, vocab_paren_delta=p_delta, vocab_paren_min=p_min,
                )
                feas_g = raw_m.ar_head.build_prefix_feasibility_masks(
                    seq_ids, formula_vec=fv_g, has_formula=hf_g,
                    vocab_heavy_atoms=v_atoms, vocab_paren_delta=p_delta, vocab_paren_min=p_min,
                    max_new_tokens=36,
                )

            decoded = [tok.decode(seq_ids[g].tolist()) for g in range(args.group_size)]
            rew, st = _score_group_rewards(
                raw_m, qinfo, decoded, device,
                dup_decay=args.dup_decay, gt_tani_weight=args.gt_tani_weight,
            )
            for k, v in st.items():
                log_buf[k].append(v)

            r_std = float(rew.std())
            adv = np.zeros_like(rew) if r_std < 1e-4 else np.clip((rew - float(rew.mean())) / (r_std + 1e-4), -3.0, 3.0)

            all_seq_ids.append(seq_ids)
            all_feas.append(feas_g)
            all_adv.extend(adv.tolist())
            all_cond_ctx.append(c_ctx_g.detach())
            all_cond_mask.append(c_msk_g.detach())
            all_peak_ctx.append(pk_ctx_g.detach() if pk_ctx_g is not None else None)
            all_peak_mask.append(pk_msk_g.detach() if pk_msk_g is not None else None)

        max_L = max(s.shape[1] for s in all_seq_ids)
        max_C = max(c.shape[1] for c in all_cond_ctx)
        N_tot = sum(s.shape[0] for s in all_seq_ids)
        D = all_cond_ctx[0].shape[-1]
        V = raw_m.ar_head.vocab_size

        seq_batch = torch.full((N_tot, max_L), tok.pad_id, dtype=torch.long, device=device)
        feas_batch = torch.zeros((N_tot, max_L - 1, V), dtype=torch.bool, device=device)
        feas_batch[..., raw_m.ar_head.eos_id] = True  # safe default for padded tail positions
        cond_batch = torch.zeros((N_tot, max_C, D), dtype=score_dtype, device=device)
        cmask_batch = torch.zeros((N_tot, max_C), dtype=torch.bool, device=device)
        adv_batch = torch.tensor(all_adv, dtype=torch.float32, device=device)

        if use_lp:
            max_P = max(p.shape[1] for p in all_peak_ctx if p is not None)
            pk_batch = torch.zeros((N_tot, max_P, D), dtype=score_dtype, device=device)
            pmask_batch = torch.zeros((N_tot, max_P), dtype=torch.bool, device=device)
        else:
            pk_batch = pmask_batch = None

        off = 0
        for s_t, f_t, c_t, cm_t, p_t, pm_t in zip(all_seq_ids, all_feas, all_cond_ctx, all_cond_mask, all_peak_ctx, all_peak_mask):
            g_n = s_t.shape[0]
            seq_batch[off:off+g_n, :s_t.shape[1]] = s_t
            feas_batch[off:off+g_n, :f_t.shape[1], :] = f_t
            cond_batch[off:off+g_n, :c_t.shape[1]] = c_t.to(score_dtype)
            cmask_batch[off:off+g_n, :cm_t.shape[1]] = cm_t
            if use_lp and pk_batch is not None and pmask_batch is not None and p_t is not None and pm_t is not None:
                pk_batch[off:off+g_n, :p_t.shape[1]] = p_t.to(score_dtype)
                pmask_batch[off:off+g_n, :pm_t.shape[1]] = pm_t
            off += g_n

        # Reference & old-policy log-probs under the EXACT rollout feasibility mask + temperature (eval mode!)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, _, _, ref_full_lp = ref_ar_head.sequence_token_logprobs(
                ref_trunk, seq_batch, cond_batch, cmask_batch,
                peak_ctx=pk_batch, peak_mask=pmask_batch,
                feas_mask=feas_batch, temperature=args.temperature, return_full_logprobs=True,
            )
            old_lp, _, _, _ = raw_m.ar_head.sequence_token_logprobs(
                raw_m.trunk, seq_batch, cond_batch, cmask_batch,
                peak_ctx=pk_batch, peak_mask=pmask_batch,
                feas_mask=feas_batch, temperature=args.temperature, return_full_logprobs=False,
            )

        # 2. On-policy GRPO update in eval mode (zero dropout discrepancy -> exact ratio == 1.000000!)
        ddp_model.eval()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            cur_lp, cur_mask, tok_ent, cur_full_lp = ddp_model(
                mode="ar_tok_logprobs",
                seq_ids=seq_batch,
                cond_ctx=cond_batch,
                cond_mask=cmask_batch,
                peak_ctx=pk_batch,
                peak_mask=pmask_batch,
                feas_mask=feas_batch,
                temperature=args.temperature,
                return_full_logprobs=True,
            )

        mask_f = cur_mask.float()
        tok_cnt = mask_f.sum(dim=-1).clamp(min=1.0)
        ratio = torch.exp((cur_lp - old_lp.detach()).clamp(-10.0, 10.0))
        adv_tok = adv_batch.unsqueeze(-1)
        pg1 = ratio * adv_tok
        pg2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_tok
        pg_loss = -(torch.minimum(pg1, pg2) * mask_f).sum(dim=-1) / tok_cnt

        # Exact categorical forward KL on common feasible support: sum_{v in F_t} p_cur(v) * (log p_cur(v) - log p_ref(v))
        assert cur_full_lp is not None and ref_full_lp is not None
        p_cur = cur_full_lp.exp() * feas_batch.float()
        kl_tok = (p_cur * (cur_full_lp - ref_full_lp.detach())).masked_fill(~feas_batch, 0.0).sum(dim=-1)
        kl_loss = (kl_tok * mask_f).sum(dim=-1) / tok_cnt

        loss = (pg_loss + args.beta_kl * kl_loss).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        sched.step()

        ema_d = min(0.99, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, pm in zip(ema_model.trunk.parameters(), raw_m.trunk.parameters()):
                pe.mul_(ema_d).add_(pm, alpha=1.0 - ema_d)
            for pe, pm in zip(ema_model.ar_head.parameters(), raw_m.ar_head.parameters()):
                pe.mul_(ema_d).add_(pm, alpha=1.0 - ema_d)

        log_buf["loss"].append(float(loss.item()))
        log_buf["kl"].append(float(kl_loss.mean().item()))
        log_buf["ent"].append(float((tok_ent.sum(dim=-1) / tok_cnt).mean().item()))

        if rank == 0 and (step % 25 == 0 or step == 1):
            kf_rate = 100.0 * np.mean(log_buf["known_form_rate"]) if log_buf["known_form_rate"] else 0.0
            print(
                f"[GRPO Step {step:04d}/{args.steps} ({(time.perf_counter()-t_start)/60:.1f}m)] "
                f"R={np.mean(log_buf['r_mean']):.3f}±{np.mean(log_buf['r_std']):.3f} "
                f"Valid={100*np.mean(log_buf['valid_rate']):.1f}% KnownForm={kf_rate:.1f}% "
                f"Uniq={100*np.mean(log_buf['uniq_rate']):.1f}% "
                f"| Ret={np.mean(log_buf['v_ret']):.3f} Sim={np.mean(log_buf['v_sim']):.3f} FP={np.mean(log_buf['v_fp']):.3f} "
                f"| KL={np.mean(log_buf['kl']):.4f} Ent={np.mean(log_buf['ent']):.3f} lr={sched.get_last_lr()[0]:.2e}",
                flush=True,
            )
            log_buf.clear()

        if step % args.eval_every == 0 or step == args.steps:
            if rank == 0:
                val_m = _quick_val_ar(
                    ema_model, tok, val_debug_84, device, v_atoms, p_delta, p_min, n_draws=32,
                )
                print(
                    f"  [VAL debug_ar32 Step {step}] Top1={100*val_m['top1_acc']:.2f}% Top10={100*val_m['top10_acc']:.2f}% "
                    f"RawHit={100*val_m['raw_hit_any']:.2f}% Tani={val_m['top1_tanimoto']:.4f} "
                    f"Valid={100*val_m['raw_validity']:.1f}% Form={100*val_m['raw_formula_match']:.1f}%",
                    flush=True,
                )
                sc = float(val_m["top1_acc"]) + 0.5 * float(val_m["top10_acc"]) + 0.25 * float(val_m["top1_tanimoto"])
                save_json({"step": step, "score": sc, "val_debug_ar32": val_m}, run_dir / f"val_step{step}.json")
                payload = dict(ck)
                payload["cfg"] = raw_m.cfg.__dict__
                payload["model"] = ema_model.state_dict()
                payload["grpo_step"] = step
                payload["grpo_args"] = vars(args)
                torch.save(payload, run_dir / "latest_ema.pt")
                if sc > best_score:
                    best_score = sc
                    torch.save(payload, run_dir / "best.pt")
            if world > 1:
                dist.barrier()

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
