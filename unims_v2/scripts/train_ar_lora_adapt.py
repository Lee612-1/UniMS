"""Stage 3A (UniMS 2.5): Prior-Preserving LoRA + Live-Peak Posterior Adaptation on 4xA800 DDP.

Merges:
  - Stage 1 Formula-Exact Causal AR SMILES prior (`unims25_ar_smiles_768d/latest_ema.pt`)
  - Stage 2 Subformula Dual-Mode Verifier + 4L Cosine+JS Simulator (`unims25_verifier_subform_768d/best.pt`)
into ONE unified UniMS2 checkpoint, freezing 100% of the verifier (bit-for-bit preservation of SOTA
Retrieval & Simulation!) AND freezing the pretrained AR FFN + LM-head chemical prior, while training ONLY:
  1. Rank-32 LoRA adapters on `trunk` self-attention & cross-attention query pathways
  2. Zero-initialized gated Live-Peak cross-attention layers (`cn2/cq2/ckv2/cproj2/peak_gate`)
  3. `ar_head.fp_dense_proj` & `ar_head.fp_enc` (query-reading pathway)
on real MassSpecGym spectra + 5.68M self-bootstrapped spectra using ACTUAL verifier predicted FP posteriors
across a calibrated active-bit density band + live spectrum peaks!
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import json
import math
import os
import time
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.distributed as dist
from rdkit import Chem
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from unims_v2.chem import formula_to_vector, inchikey14, mol_formula, mol_from_smiles
from unims_v2.constants import (
    ADDUCTS,
    ADDUCT_TO_ID,
    ADDUCT_UNK_ID,
    DEFAULT_DATA_ROOT,
    DEFAULT_WORKSPACE,
    INSTRUMENT_TO_ID,
    INSTRUMENT_UNK_ID,
    ce_to_bin,
    normalize_instrument,
)
from unims_v2.scripts.train_pilot_ret_sim import PairedMSDataset, build_mol_feature_cache, collate_paired_ms
from unims_v2.data.manifests import load_massspecgym_tsv, save_json
from unims_v2.evaluator import evaluate_denovo_predictions
from unims_v2.models.ar_decoder import compute_vocab_paren_tables, inject_lora_into_trunk
from unims_v2.models.mdlm import extract_active_fp_tokens
from unims_v2.models.unims import UniMS2, UniMS2Config
from unims_v2.scripts.train_unified import SelfBootstrappedMDLMDataset, collate_bootstrapped_mdlm
from unims_v2.spectra import (
    SUBFORMULA_FEAT_DIM,
    annotate_peaks_subformula,
    parse_peak_csv,
    select_and_featurize_peaks,
)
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


def _compute_batch_subform(
    pmz_cpu: np.ndarray,
    pmask_cpu: np.ndarray,
    fvec_cpu: np.ndarray,
    ad_cpu: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    B, P = pmz_cpu.shape
    sf_np = np.zeros((B, P, SUBFORMULA_FEAT_DIM), dtype=np.float32)
    for i in range(B):
        L = int(pmask_cpu[i].sum())
        if L > 0 and fvec_cpu[i].sum() > 0:
            ad_s = ADDUCTS[int(ad_cpu[i])] if 0 <= int(ad_cpu[i]) < len(ADDUCTS) else "[M+H]+"
            sf_np[i, :L] = annotate_peaks_subformula(pmz_cpu[i, :L], fvec_cpu[i], adduct=ad_s)
    return torch.from_numpy(sf_np).to(device, non_blocking=True)


def _calibrated_band_fp(
    fp_probs: torch.Tensor,
    formula_vec: torch.Tensor,
    has_formula: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Randomly sample a calibrated active-bit density band per row during LoRA adaptation!

    Strictly prevents target heavy-atom leakage when `has_formula=False` by estimating `k*`
    purely from `fp_probs` (not `formula_vec`) on formula-dropped rows!
    """
    B, D = fp_probs.shape
    device = fp_probs.device
    hf = has_formula.bool()
    n_heavy_known = (formula_vec.float().sum(dim=-1) - formula_vec[:, 1].float()).clamp(min=5.0)
    # Match exact MassSpecGym train-fitted active ECFP4 bit rule `k*(H) = 1.244 * H + 10.64` used at inference!
    k_star_known = (1.244 * n_heavy_known + 10.64).clamp(min=10.0, max=160.0)
    k_star_unk = (fp_probs >= 0.22).float().sum(dim=-1).clamp(min=10.0, max=160.0)
    k_star = torch.where(hf, k_star_known, k_star_unk)
    scale = torch.empty(B, device=device).uniform_(0.45, 1.35)
    k_tgt = (k_star * scale).long().clamp(min=8, max=180)

    top_vals, top_idx = torch.topk(fp_probs, k=180, dim=-1)
    arange_k = torch.arange(180, device=device).unsqueeze(0).expand(B, -1)
    in_band = arange_k < k_tgt.unsqueeze(1)
    bin_mode = (torch.rand(B, 1, device=device) < 0.50)

    fp_dense_out = fp_probs.clone()
    fp_bin = torch.zeros_like(fp_probs)
    fp_bin.scatter_(1, top_idx, in_band.float())
    fp_dense_out = torch.where(bin_mode, fp_bin, fp_dense_out)

    b_probs = torch.where(bin_mode, in_band.float(), top_vals * in_band.float())
    # Align binary-mode token mask with inference (all top-k_b bits active); soft-mode filters tiny noise bits.
    b_mask = torch.where(bin_mode, in_band, in_band & (top_vals > 0.08))
    return fp_dense_out, top_idx, b_probs, b_mask


@torch.no_grad()
def _quick_val_ar(
    model: UniMS2,
    tok: SafeBPETokenizer,
    val_rows: List[Dict[str, str]],
    device: torch.device,
    v_atoms: torch.Tensor,
    p_delta: torch.Tensor,
    p_min: torch.Tensor,
    n_draws: int = 32,
) -> Dict[str, float]:
    model.eval()
    seen, val_u = set(), []
    for r in val_rows:
        ik = inchikey14(r["smiles"].strip())
        if ik and ik not in seen:
            seen.add(ik)
            val_u.append(r)

    trues, preds_all, raw_v, raw_f = [], [], [], []
    use_sf = bool(model.cfg.use_subform)
    use_lp = bool(model.cfg.use_live_peaks)
    for r in val_u:
        tsmi = r["smiles"].strip()
        tmol = mol_from_smiles(tsmi)
        tf = mol_formula(tmol)
        fvec_np, _ = formula_to_vector(tf)
        fvec = torch.from_numpy(fvec_np).unsqueeze(0).to(device)
        hf = torch.tensor([True], dtype=torch.bool, device=device)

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
        sf_t = torch.from_numpy(annotate_peaks_subformula(pm_np, fvec_np, adduct=ad_str)).unsqueeze(0).to(device) if use_sf else None

        use_fp_lora = bool(getattr(model.cfg, "use_spec_fp_lora", False))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            so = model.encode_spectrum(
                pf, pm, pk_m,
                torch.tensor([ad_id], device=device),
                torch.tensor([in_id], device=device),
                torch.tensor([ce_id], device=device),
                formula_vec=fvec, has_formula=hf, subform_feats=sf_t, for_fp=False,
            )
            so_fp = model.encode_spectrum(
                pf, pm, pk_m,
                torch.tensor([ad_id], device=device),
                torch.tensor([in_id], device=device),
                torch.tensor([ce_id], device=device),
                formula_vec=fvec, has_formula=hf, subform_feats=sf_t, for_fp=True,
            ) if use_fp_lora else so
            fp_p = torch.sigmoid(so_fp["fp_logits"].float())

        # Quick 2-band draw: half soft posterior, half calibrated binary top-k* band!
        n_heavy = max(5.0, float(fvec_np.sum() - fvec_np[1]))
        k_star = int(np.clip(round(1.244 * n_heavy + 10.64), 10, 160))
        top_v, top_i = torch.topk(fp_p, k=k_star, dim=-1)
        fp_bin = torch.zeros_like(fp_p).scatter_(1, top_i, 1.0)
        n_half = n_draws // 2
        fp_d = torch.cat([fp_p.expand(n_half, -1), fp_bin.expand(n_draws - n_half, -1)], dim=0)
        bi_s, bp_s, bm_s = extract_active_fp_tokens(fp_p, threshold=0.22, max_bits=180)
        bi_b = torch.zeros_like(bi_s); bp_b = torch.zeros_like(bp_s); bm_b = torch.zeros_like(bm_s)
        kk = min(k_star, bi_s.shape[1])
        bi_b[:, :kk] = top_i[:, :kk]; bp_b[:, :kk] = 1.0; bm_b[:, :kk] = True
        bi = torch.cat([bi_s.expand(n_half, -1), bi_b.expand(n_draws - n_half, -1)], dim=0)
        bp = torch.cat([bp_s.expand(n_half, -1), bp_b.expand(n_draws - n_half, -1)], dim=0)
        bm = torch.cat([bm_s.expand(n_half, -1), bm_b.expand(n_draws - n_half, -1)], dim=0)
        fv_b = fvec.expand(n_draws, -1)
        hf_b = hf.expand(n_draws)
        pk_ctx = so["peak_emb"].expand(n_draws, -1, -1) if use_lp else None
        pk_msk = pk_m.expand(n_draws, -1) if use_lp else None

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cc, cm = model.ar_head.build_condition(fv_b, hf_b, bi, bp, bm, fp_dense=fp_d)
            ids, lp = model.ar_head.generate_formula_exact(
                model.trunk, cc, cm, peak_ctx=pk_ctx, peak_mask=pk_msk,
                max_new_tokens=36, temperature=0.85, top_p=0.95,
                formula_vec=fv_b, has_formula=hf_b,
                vocab_heavy_atoms=v_atoms, vocab_paren_delta=p_delta, vocab_paren_min=p_min,
            )

        counts: Dict[str, Tuple[int, float, str, bool]] = {}
        vc = fc = 0
        for d in range(n_draws):
            sd = tok.decode(ids[d].tolist(), skip_special=True)
            md = Chem.MolFromSmiles(sd)
            if md is not None and md.GetNumAtoms() > 0:
                ikd = inchikey14(md)
                if ikd:
                    vc += 1
                    fm_ok = (mol_formula(md) == tf)
                    if fm_ok:
                        fc += 1
                    cs = Chem.MolToSmiles(md, canonical=True, isomericSmiles=False)
                    lpi = float(lp[d].item())
                    if ikd in counts:
                        c0, lp0, sm0, ok0 = counts[ikd]
                        counts[ikd] = (c0 + 1, max(lp0, lpi), sm0, ok0 or fm_ok)
                    else:
                        counts[ikd] = (1, lpi, cs, fm_ok)
        ordered = sorted(counts.values(), key=lambda x: (1 if x[3] else 0, x[0], x[1]), reverse=True)
        preds_all.append([x[2] for x in ordered])  # Pass full unique ranked list so raw_hit_any reflects full draw pool!
        trues.append(tsmi)
        raw_v.append(vc); raw_f.append(fc)

    return evaluate_denovo_predictions(trues, preds_all, raw_valid_counts=raw_v, raw_formula_match_counts=raw_f, raw_draw_budget=n_draws, ks=(1, 10))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--run-name", type=str, default="unims25_unified_ar_lora_768d")
    ap.add_argument("--ar-ckpt", type=str, required=True)
    ap.add_argument("--verifier-ckpt", type=str, required=True)
    ap.add_argument("--bootstrapped-pt", nargs="*", default=[])
    ap.add_argument("--synth-batches-per-real", type=int, default=2)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--no-live-peaks", action="store_true")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--formula-drop-prob", type=float, default=0.15)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rank, world, local_rank, device = _init_dist()
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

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
    holdout_iks = set((cache_dir / "holdout_inchikey14.txt").read_text().splitlines())
    panels = json.loads((cache_dir / "val_panels.json").read_text())
    val_debug_rows = [r for r in val_rows if r["identifier"].strip() in set(panels["val_debug_500"])]

    train_smi_map = {}
    for r in train_rows:
        s = r["smiles"].strip()
        if s not in train_smi_map:
            m = mol_from_smiles(s)
            if m is not None:
                train_smi_map[s] = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)

    all_smiles = list({r["smiles"].strip() for r in train_rows + val_rows})
    if rank == 0:
        mol_cache = build_mol_feature_cache(all_smiles, max_cuts=2, max_fragments=192, workers=args.workers, cache_path=cache_dir / "mol_cache_c2_f192_canon.pkl")
    if world > 1:
        dist.barrier()
    if rank != 0:
        mol_cache = build_mol_feature_cache(all_smiles, max_cuts=2, max_fragments=192, workers=1, cache_path=cache_dir / "mol_cache_c2_f192_canon.pkl")

    train_ds = PairedMSDataset(
        train_rows, mol_cache, smiles_to_safe=train_smi_map, tokenizer=tok,
        n_hard_neg=0, is_train=True, augment_spectrum=True,
        spec_ce_drop_prob=0.15, spec_inst_drop_prob=0.10,
    )
    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed) if world > 1 else None
    loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler,
        num_workers=4, pin_memory=True, drop_last=True,
        collate_fn=partial(collate_paired_ms, mol_cache=mol_cache),
    )

    synth_loader = synth_sampler = None
    bt_paths = [p for p in (args.bootstrapped_pt or []) if p]
    if bt_paths:
        synth_ds = SelfBootstrappedMDLMDataset(bt_paths, tok, holdout_iks=holdout_iks, augment_spectrum=True)
        if rank == 0:
            print(f"[AR-LoRA] Loaded {len(synth_ds):,} self-bootstrapped spectra across {len(synth_ds.smiles):,} clean mols!", flush=True)
        synth_sampler = DistributedSampler(synth_ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed) if world > 1 else None
        synth_loader = DataLoader(
            synth_ds, batch_size=args.batch_size, shuffle=(synth_sampler is None), sampler=synth_sampler,
            num_workers=6, pin_memory=True, drop_last=True, persistent_workers=True,
            collate_fn=partial(collate_bootstrapped_mdlm, pad_id=tok.pad_id),
        )

    ck_ar = torch.load(args.ar_ckpt, map_location="cpu", weights_only=False)
    ck_v = torch.load(args.verifier_ckpt, map_location="cpu", weights_only=False)

    cfg_dict = dict(ck_ar["cfg"])
    for kv in ("spec_dim", "spec_layers", "spec_heads", "frag_dim", "frag_layers", "frag_heads", "retrieval_proj_dim", "fp_dim", "use_subform"):
        if kv in ck_v["cfg"]:
            cfg_dict[kv] = ck_v["cfg"][kv]
    cfg_dict["shared_trunk"] = False  # Separate mol_trunk preserves verifier 100% bit-for-bit!
    cfg_dict["use_live_peaks"] = not args.no_live_peaks
    cfg_dict["use_ar_decoder"] = True
    cfg = UniMS2Config(**cfg_dict)
    model = UniMS2(cfg).to(device)

    # 1. Load pretrained AR trunk + ar_head
    ar_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in ck_ar["model"].items()}
    ar_sd = {k: v for k, v in ar_sd.items() if k.startswith(("trunk.", "ar_head."))}
    model.load_state_dict(ar_sd, strict=False)

    # 2. Load frozen verifier (spec_encoder + mol_adapter + mol_trunk + retrieval_head + sim_head) with fail-fast check!
    raw_v = {(k[7:] if k.startswith("module.") else k): v for k, v in ck_v["model"].items()}
    has_mt = any(k.startswith("mol_trunk.") for k in raw_v)
    v_sd = {}
    for k, v in raw_v.items():
        if k.startswith(("spec_encoder.", "mol_adapter.", "retrieval_head.", "sim_head.", "mol_trunk.")):
            v_sd[k] = v
        elif (not has_mt) and k.startswith("trunk."):
            mk = k.replace("trunk.", "mol_trunk.", 1)
            if mk in model.state_dict() and model.state_dict()[mk].shape == v.shape:
                v_sd[mk] = v
    req_p = ("spec_encoder.", "mol_adapter.", "mol_trunk.", "retrieval_head.", "sim_head.")
    missing_v = [k for k in model.state_dict() if k.startswith(req_p) and k not in v_sd]
    if missing_v:
        raise RuntimeError(f"Missing {len(missing_v)} verifier keys (e.g. {missing_v[:5]})!")
    model.load_state_dict(v_sd, strict=False)

    # 3. Freeze ENTIRE verifier + Freeze AR FFN/LM-head; inject Rank-32 LoRA + Live-Peak cross-attn!
    for p in model.parameters():
        p.requires_grad_(False)
    n_lora = inject_lora_into_trunk(
        model.trunk, rank=args.lora_rank, alpha=args.lora_alpha, dropout=0.05,
        adapt_self_attn=True, adapt_cross_attn=True, train_peak_branch=(not args.no_live_peaks),
    )
    model = model.to(device)
    # Also adapt query-reading FP projections in ar_head (keep tok_emb / lm_head / formula_enc frozen!)
    for p in model.ar_head.fp_dense_proj.parameters():
        p.requires_grad_(True)
    for p in model.ar_head.fp_enc.parameters():
        p.requires_grad_(True)

    train_params = [p for p in model.parameters() if p.requires_grad]
    if rank == 0:
        print(f"[AR-LoRA] Merged {len(v_sd)} verifier tensors + {len(ar_sd)} AR tensors | wrapped {n_lora} LoRA layers | trainable={sum(p.numel() for p in train_params)/1e6:.2f}M", flush=True)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=True) if world > 1 else model

    opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.98))
    total_steps = args.epochs * len(loader)
    warmup = min(300, total_steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / max(warmup, 1) if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(total_steps - warmup, 1))),
    )

    def _inf_s(ldr, smp):
        ep_s = 0
        while True:
            ep_s += 1
            if smp is not None:
                smp.set_epoch(ep_s)
            for item in ldr:
                yield item

    synth_it = _inf_s(synth_loader, synth_sampler) if synth_loader is not None else None
    v_atoms = p_delta = p_min = None
    if rank == 0:
        v_atoms = torch.from_numpy(tok.compute_vocab_heavy_atom_table()).to(device)
        pd_np, pm_np = compute_vocab_paren_tables(tok)
        p_delta = torch.from_numpy(pd_np).to(device)
        p_min = torch.from_numpy(pm_np).to(device)

    use_sf = bool(cfg.use_subform)
    step = 0
    best_score = -1.0
    for epoch in range(1, args.epochs + 1):
        ddp_model.train()
        raw_m = ddp_model.module if world > 1 else ddp_model
        raw_m.spec_encoder.eval()
        raw_m.mol_adapter.eval()
        raw_m.mol_trunk.eval()
        raw_m.retrieval_head.eval()
        raw_m.sim_head.eval()
        if sampler is not None:
            sampler.set_epoch(epoch)
        ep_r, ep_s_log = [], []

        for batch in loader:
            opt.zero_grad(set_to_none=True)
            pf = batch["peak_feats"].to(device, non_blocking=True)
            pmz = batch["peak_mz"].to(device, non_blocking=True)
            pmask = batch["peak_mask"].to(device, non_blocking=True)
            ad = batch["adduct_id"].to(device, non_blocking=True)
            s_inst = batch["spec_inst_id"].to(device, non_blocking=True)
            s_ce = batch["spec_ce_bin"].to(device, non_blocking=True)
            form_tgt = batch["formula_vec"].to(device, non_blocking=True)
            has_form = (torch.rand(len(ad), device=device) >= args.formula_drop_prob) & (form_tgt.sum(dim=-1) > 0)
            sf_r = _compute_batch_subform(batch["peak_mz"].numpy(), batch["peak_mask"].numpy(), batch["formula_vec"].numpy(), batch["adduct_id"].numpy(), device) if use_sf else None
            sb = batch["safe_batch"]
            x0 = sb["x0"].to(device, non_blocking=True)
            tm = sb["token_mask"].to(device, non_blocking=True)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                so = raw_m.encode_spectrum(pf, pmz, pmask, ad, s_inst, s_ce, formula_vec=form_tgt, has_formula=has_form, subform_feats=sf_r)
                fp_p = torch.sigmoid(so["fp_logits"].float())
                fp_d, bi, bp, bm = _calibrated_band_fp(fp_p, form_tgt, has_form)
                pk_ctx = so["peak_emb"] if cfg.use_live_peaks else None
                pk_m = pmask if cfg.use_live_peaks else None

            n_s = args.synth_batches_per_real if synth_it is not None else 0
            sync_r = ddp_model.no_sync() if (world > 1 and n_s > 0) else contextlib.nullcontext()
            with sync_r:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss_r, st_r = ddp_model(
                        mode="ar", x0=x0, token_mask=tm, formula_vec=form_tgt, has_formula=has_form,
                        fp_idx=bi, fp_probs=bp, fp_mask=bm, fp_dense=fp_d, peak_ctx=pk_ctx, peak_mask=pk_m,
                    )
                loss_r.backward()
            ep_r.append(st_r["ar_loss"])

            for si in range(n_s):
                syb = next(synth_it)
                s_pf = syb["peak_feats"].to(device, non_blocking=True)
                s_pmz = syb["peak_mz"].to(device, non_blocking=True)
                s_pmask = syb["peak_mask"].to(device, non_blocking=True)
                s_ad = syb["adduct_id"].to(device, non_blocking=True)
                s_in = syb["inst_id"].to(device, non_blocking=True)
                s_ce_b = syb["ce_bin"].to(device, non_blocking=True)
                s_fm = syb["formula_vec"].to(device, non_blocking=True)
                s_hf = (torch.rand(len(s_ad), device=device) >= args.formula_drop_prob) & (s_fm.sum(dim=-1) > 0)
                s_sf = _compute_batch_subform(syb["peak_mz"].numpy(), syb["peak_mask"].numpy(), syb["formula_vec"].numpy(), syb["adduct_id"].numpy(), device) if use_sf else None
                s_x0 = syb["x0"].to(device, non_blocking=True)
                s_tm = syb["token_mask"].to(device, non_blocking=True)

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    so_s = raw_m.encode_spectrum(s_pf, s_pmz, s_pmask, s_ad, s_in, s_ce_b, formula_vec=s_fm, has_formula=s_hf, subform_feats=s_sf)
                    fp_s = torch.sigmoid(so_s["fp_logits"].float())
                    fpd_s, bi_s, bp_s, bm_s = _calibrated_band_fp(fp_s, s_fm, s_hf)
                    spk_c = so_s["peak_emb"] if cfg.use_live_peaks else None
                    spk_m = s_pmask if cfg.use_live_peaks else None

                sync_s = ddp_model.no_sync() if (world > 1 and si < n_s - 1) else contextlib.nullcontext()
                with sync_s:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss_s, st_s = ddp_model(
                            mode="ar", x0=s_x0, token_mask=s_tm, formula_vec=s_fm, has_formula=s_hf,
                            fp_idx=bi_s, fp_probs=bp_s, fp_mask=bm_s, fp_dense=fpd_s, peak_ctx=spk_c, peak_mask=spk_m,
                        )
                    (loss_s / float(n_s)).backward()
                ep_s_log.append(st_s["ar_loss"])

            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            sched.step()
            step += 1
            ema_d = min(0.998, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), raw_m.parameters()):
                    if pm.requires_grad:
                        pe.mul_(ema_d).add_(pm, alpha=1.0 - ema_d)

        if rank == 0:
            gates = [float(torch.tanh(l.peak_gate).item()) for l in ema_model.trunk.layers]
            s_str = f" synth_ar={np.mean(ep_s_log):.3f}" if ep_s_log else ""
            print(f"[AR-LoRA Ep {epoch:02d}/{args.epochs}] real_ar={np.mean(ep_r):.3f}{s_str} peak_gate={np.mean(np.abs(gates)):.4f}", flush=True)
            if epoch % args.eval_every == 0 or epoch == args.epochs:
                ev = _quick_val_ar(ema_model, tok, val_debug_rows, device, v_atoms, p_delta, p_min, n_draws=32)
                print(
                    f"  [VAL debug_500 AR-LoRA (32d)] Top1={100*ev['top1_acc']:.2f}% Top10={100*ev['top10_acc']:.2f}% "
                    f"RawHit={100*ev['raw_hit_any']:.2f}% Tani={ev['top1_tanimoto']:.4f} "
                    f"Valid={100*ev['raw_validity']:.1f}% Form={100*ev['raw_formula_match']:.1f}%",
                    flush=True,
                )
                payload = {
                    "cfg": cfg.__dict__, "model": ema_model.state_dict(), "epoch": epoch,
                    "repr": "smiles", "decoder": "ar_lora", "lora_rank": args.lora_rank, "lora_alpha": args.lora_alpha,
                }
                torch.save(payload, run_dir / "latest_ema.pt")
                sc = float(ev["top1_acc"]) + 0.4 * float(ev["top10_acc"]) + 0.2 * float(ev["top1_tanimoto"])
                if sc > best_score:
                    best_score = sc
                    torch.save(payload, run_dir / "best_ema.pt")
                save_json({"epoch": epoch, "val_debug_ar32": ev, "score": sc}, run_dir / f"val_ep{epoch}.json")

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
