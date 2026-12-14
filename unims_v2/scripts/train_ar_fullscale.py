"""Stage 3A-Full (UniMS 2.5): Full-Scale 5.68M Self-Bootstrapped Spectrum->SMILES AR Pretraining + Light Real Polish.

Eliminates the two bottlenecks of LoRA-only adaptation:
  1. Unfreezes the ENTIRE generative AR branch (`trunk` + Live-Peak cross-attn + `ar_head`, ~130M params)
     while keeping 100% of the verifier (`spec_encoder`, `mol_adapter`, `mol_trunk`, `retrieval_head`, `sim_head`)
     FROZEN bit-for-bit inside ONE unified `UniMS2` checkpoint!
  2. Trains in two clean phases on 4xA800 DDP:
       - Phase 1 (`synth_steps`, e.g. 10,000 steps = 2.56M clean spectra across millions of unique molecules!):
         Pure self-bootstrapped Spectrum->SMILES AR training so the decoder learns to read exact live MS/MS peaks
         + subformula FP posteriors across millions of diverse scaffolds with ZERO 20k-molecule overfitting!
       - Phase 2 (`polish_steps`, e.g. 2,500 steps at small cosine LR, mixing 1 real + 3 synth batches):
         Light real MassSpecGym alignment (~1.5 real epochs) to match real Orbitrap/QTOF noise & intensities
         without memorizing the 20k training molecules!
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
from functools import partial
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.distributed as dist
from rdkit import Chem
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from unims_v2.chem import mol_from_smiles
from unims_v2.constants import DEFAULT_DATA_ROOT, DEFAULT_WORKSPACE
from unims_v2.data.manifests import assert_zero_leakage, load_massspecgym_tsv, save_json
from unims_v2.models.ar_decoder import compute_vocab_paren_tables, inject_lora_into_trunk
from unims_v2.models.unims import UniMS2, UniMS2Config
from unims_v2.scripts.train_ar_lora_adapt import _calibrated_band_fp, _compute_batch_subform, _quick_val_ar
from unims_v2.scripts.train_pilot_ret_sim import PairedMSDataset, build_mol_feature_cache, collate_paired_ms
from unims_v2.scripts.train_unified import SelfBootstrappedMDLMDataset, collate_bootstrapped_mdlm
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--run-name", type=str, default="unims25_unified_ar_fullscale_768d")
    ap.add_argument("--ar-ckpt", type=str, required=True)
    ap.add_argument("--verifier-ckpt", type=str, required=True)
    ap.add_argument("--resume-ckpt", type=str, default="", help="Optional fullscale unified checkpoint to continue training from")
    ap.add_argument("--extra-train-tsv", nargs="*", default=[], help="Optional zero-leakage extra real train TSVs (e.g. gnps_hires_datasafe.tsv)")
    ap.add_argument("--bootstrapped-pt", nargs="+", required=True)
    ap.add_argument("--no-live-peaks", action="store_true")
    ap.add_argument("--synth-steps", type=int, default=10000, help="Phase 1 pure 5.68M synth steps (batch 64x4=256)")
    ap.add_argument("--polish-steps", type=int, default=2500, help="Phase 2 mixed real+3xsynth polish steps")
    ap.add_argument("--polish-synth-ratio", type=int, default=3)
    ap.add_argument("--real-loss-weight", type=float, default=1.0, help="Relative weight on real AR loss in Phase 2 (e.g. 0.35 prevents 20k-mol over-sharpening)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--polish-lr", type=float, default=4e-5)
    ap.add_argument("--formula-drop-prob", type=float, default=0.15)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--lora-rank", type=int, default=0, help="If >0, freeze Stage 1B 20M prior FFN/tok_emb/lm_head and train LoRA + Live-Peak cross-attn + FP query projections!")
    ap.add_argument("--lora-alpha", type=float, default=128.0)
    ap.add_argument("--eval-every", type=int, default=2500)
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
    for etsv in (args.extra_train_tsv or []):
        if etsv:
            erows = load_massspecgym_tsv(Path(etsv))
            e_iks = {(r.get("inchikey") or "").strip()[:14] for r in erows if (r.get("inchikey") or "").strip()}
            assert_zero_leakage(e_iks, holdout_iks, context=f"train_ar_fullscale.extra_train_tsv({etsv})")
            train_rows.extend(erows)
            if rank == 0:
                print(f"[AR-FullScale] Appended {len(erows):,} zero-leakage extra real spectra ({len(e_iks):,} uniq IKs) from {etsv}", flush=True)
    panels = json.loads((cache_dir / "val_panels.json").read_text())
    val_debug_rows = [r for r in val_rows if r["identifier"].strip() in set(panels["val_debug_500"])]

    train_smi_map = {}
    for r in train_rows:
        s = r["smiles"].strip()
        if s not in train_smi_map:
            m = mol_from_smiles(s)
            if m is not None:
                train_smi_map[s] = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)

    ck_ar = torch.load(args.ar_ckpt, map_location="cpu", weights_only=False)
    ck_v = torch.load(args.verifier_ckpt, map_location="cpu", weights_only=False)

    mc_cuts = int(ck_v["cfg"].get("sim_max_cuts", 2))
    mc_frags = int(ck_v["cfg"].get("sim_max_frags", 192))
    all_smiles = list({r["smiles"].strip() for r in train_rows + val_rows})
    mc_path = cache_dir / f"mol_cache_c{mc_cuts}_f{mc_frags}_canon.pkl"
    if rank == 0:
        mol_cache = build_mol_feature_cache(all_smiles, max_cuts=mc_cuts, max_fragments=mc_frags, workers=args.workers, cache_path=mc_path)
    if world > 1:
        dist.barrier()
    if rank != 0:
        mol_cache = build_mol_feature_cache(all_smiles, max_cuts=mc_cuts, max_fragments=mc_frags, workers=1, cache_path=mc_path)

    real_ds = PairedMSDataset(
        train_rows, mol_cache, smiles_to_safe=train_smi_map, tokenizer=tok,
        n_hard_neg=0, is_train=True, augment_spectrum=True,
        spec_ce_drop_prob=0.15, spec_inst_drop_prob=0.10,
    )
    real_sampler = DistributedSampler(real_ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed) if world > 1 else None
    real_loader = DataLoader(
        real_ds, batch_size=args.batch_size, shuffle=(real_sampler is None), sampler=real_sampler,
        num_workers=4, pin_memory=True, drop_last=True, persistent_workers=True,
        collate_fn=partial(collate_paired_ms, mol_cache=mol_cache),
    )

    synth_ds = SelfBootstrappedMDLMDataset(args.bootstrapped_pt, tok, holdout_iks=holdout_iks, augment_spectrum=True)
    if rank == 0:
        print(f"[AR-FullScale] Loaded {len(synth_ds):,} self-bootstrapped spectra across {len(synth_ds.smiles):,} clean mols!", flush=True)
    synth_sampler = DistributedSampler(synth_ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed) if world > 1 else None
    synth_loader = DataLoader(
        synth_ds, batch_size=args.batch_size, shuffle=(synth_sampler is None), sampler=synth_sampler,
        num_workers=8, pin_memory=True, drop_last=True, persistent_workers=True,
        collate_fn=partial(collate_bootstrapped_mdlm, pad_id=tok.pad_id),
    )

    cfg_dict = dict(ck_ar["cfg"])
    for kv in (
        "spec_dim", "spec_layers", "spec_heads", "frag_dim", "frag_layers", "frag_heads",
        "retrieval_proj_dim", "fp_dim", "use_subform", "use_dag_sim", "sim_max_cuts", "sim_max_frags",
        "use_sim_lora", "sim_lora_rank", "sim_lora_alpha",
        "use_spec_fp_lora", "spec_fp_lora_rank", "spec_fp_lora_alpha",
        "use_deep_fp_sup", "separate_fp_bridge",
    ):
        if kv in ck_v["cfg"]:
            cfg_dict[kv] = ck_v["cfg"][kv]
    cfg_dict["shared_trunk"] = False
    cfg_dict["use_live_peaks"] = not args.no_live_peaks
    cfg_dict["use_ar_decoder"] = True
    cfg = UniMS2Config(**cfg_dict)
    model = UniMS2(cfg).to(device)

    if args.resume_ckpt:
        ck_res = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        res_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in ck_res["model"].items()}
        res_ar = {k: v for k, v in res_sd.items() if k.startswith(("trunk.", "ar_head."))}
        model.load_state_dict(res_ar, strict=False)
        if rank == 0:
            print(f"[AR-FullScale] Resumed {len(res_ar)} AR/trunk tensors from {args.resume_ckpt}", flush=True)
    else:
        ar_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in ck_ar["model"].items()}
        ar_sd = {k: v for k, v in ar_sd.items() if k.startswith(("trunk.", "ar_head."))}
        model.load_state_dict(ar_sd, strict=False)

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

    # Freeze ENTIRE verifier bit-for-bit; adapt AR generative branch (either full-unfreeze or Prior-Preserving LoRA + Live-Peak)!
    for p in model.parameters():
        p.requires_grad_(False)
    if args.lora_rank > 0:
        n_lora = inject_lora_into_trunk(
            model.trunk,
            rank=int(args.lora_rank),
            alpha=float(args.lora_alpha),
            dropout=0.05,
            adapt_self_attn=True,
            adapt_cross_attn=True,
            train_peak_branch=(not args.no_live_peaks),
        )
        model = model.to(device)
        for p in model.ar_head.fp_dense_proj.parameters():
            p.requires_grad_(True)
        for p in model.ar_head.fp_enc.parameters():
            p.requires_grad_(True)
    else:
        n_lora = 0
        for p in model.trunk.parameters():
            p.requires_grad_(True)
        for p in model.ar_head.parameters():
            p.requires_grad_(True)

    train_params = [p for p in model.parameters() if p.requires_grad]
    if rank == 0:
        print(
            f"[AR-FullScale] Merged {len(v_sd)} frozen verifier tensors | "
            f"lora_rank={args.lora_rank} (wrapped={n_lora}) | "
            f"trainable={sum(p.numel() for p in train_params)/1e6:.2f}M (use_live_peaks={cfg.use_live_peaks}, use_subform={cfg.use_subform}, ls={args.label_smoothing})",
            flush=True,
        )

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=(bool(args.no_live_peaks) or args.lora_rank > 0)) if world > 1 else model

    opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=2e-2, betas=(0.9, 0.98))
    total_steps = args.synth_steps + args.polish_steps
    warmup = min(500, max(100, args.synth_steps // 20))

    def _lr_scale(s: int) -> float:
        if s < warmup:
            return float(s + 1) / max(warmup, 1)
        if s < args.synth_steps:
            prog = (s - warmup) / max(args.synth_steps - warmup, 1)
            return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
        # Phase 2 light real+synth polish at smooth lower LR
        p2_prog = (s - args.synth_steps) / max(args.polish_steps, 1)
        base_r = args.polish_lr / max(args.lr, 1e-8)
        return base_r * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * p2_prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_scale)

    def _inf(ldr, smp):
        ep = 0
        while True:
            ep += 1
            if smp is not None:
                smp.set_epoch(ep)
            for item in ldr:
                yield item

    real_it = _inf(real_loader, real_sampler)
    synth_it = _inf(synth_loader, synth_sampler)

    v_atoms = p_delta = p_min = None
    if rank == 0:
        v_atoms = torch.from_numpy(tok.compute_vocab_heavy_atom_table()).to(device)
        pd_np, pm_np = compute_vocab_paren_tables(tok)
        p_delta = torch.from_numpy(pd_np).to(device)
        p_min = torch.from_numpy(pm_np).to(device)

    use_sf = bool(cfg.use_subform)
    use_fp_lora = bool(getattr(cfg, "use_spec_fp_lora", False))
    best_score = -1.0
    s_losses, r_losses = [], []
    t_start = time.perf_counter()

    ddp_model.train()
    raw_m = ddp_model.module if world > 1 else ddp_model
    raw_m.spec_encoder.eval()
    raw_m.mol_adapter.eval()
    raw_m.mol_trunk.eval()
    raw_m.retrieval_head.eval()
    raw_m.sim_head.eval()

    def _run_synth_fwd(syb: Dict[str, object]):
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
            so_s = raw_m.encode_spectrum(s_pf, s_pmz, s_pmask, s_ad, s_in, s_ce_b, formula_vec=s_fm, has_formula=s_hf, subform_feats=s_sf, for_fp=False)
            so_s_fp = raw_m.encode_spectrum(s_pf, s_pmz, s_pmask, s_ad, s_in, s_ce_b, formula_vec=s_fm, has_formula=s_hf, subform_feats=s_sf, for_fp=True) if use_fp_lora else so_s
            fp_s = torch.sigmoid(so_s_fp["fp_logits"].float())
            fpd_s, bi_s, bp_s, bm_s = _calibrated_band_fp(fp_s, s_fm, s_hf)
            spk_c = so_s["peak_emb"] if cfg.use_live_peaks else None
            spk_m = s_pmask if cfg.use_live_peaks else None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return ddp_model(
                mode="ar", x0=s_x0, token_mask=s_tm, formula_vec=s_fm, has_formula=s_hf,
                fp_idx=bi_s, fp_probs=bp_s, fp_mask=bm_s, fp_dense=fpd_s, peak_ctx=spk_c, peak_mask=spk_m,
                label_smoothing=args.label_smoothing,
            )

    for step in range(1, total_steps + 1):
        opt.zero_grad(set_to_none=True)
        in_polish = (step > args.synth_steps)

        if not in_polish:
            loss_s, st_s = _run_synth_fwd(next(synth_it))
            loss_s.backward()
            s_losses.append(st_s["ar_loss"])
        else:
            # Phase 2: 1 real MassSpecGym batch + `polish_synth_ratio` synthetic batches!
            batch = next(real_it)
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
                so = raw_m.encode_spectrum(pf, pmz, pmask, ad, s_inst, s_ce, formula_vec=form_tgt, has_formula=has_form, subform_feats=sf_r, for_fp=False)
                so_fp = raw_m.encode_spectrum(pf, pmz, pmask, ad, s_inst, s_ce, formula_vec=form_tgt, has_formula=has_form, subform_feats=sf_r, for_fp=True) if use_fp_lora else so
                fp_p = torch.sigmoid(so_fp["fp_logits"].float())
                fp_d, bi, bp, bm = _calibrated_band_fp(fp_p, form_tgt, has_form)
                pk_ctx = so["peak_emb"] if cfg.use_live_peaks else None
                pk_m = pmask if cfg.use_live_peaks else None
            n_sr = max(0, int(args.polish_synth_ratio))
            sync_r = ddp_model.no_sync() if (world > 1 and n_sr > 0) else contextlib.nullcontext()
            with sync_r:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss_r, st_r = ddp_model(
                        mode="ar", x0=x0, token_mask=tm, formula_vec=form_tgt, has_formula=has_form,
                        fp_idx=bi, fp_probs=bp, fp_mask=bm, fp_dense=fp_d, peak_ctx=pk_ctx, peak_mask=pk_m,
                        label_smoothing=args.label_smoothing,
                    )
                (loss_r * float(args.real_loss_weight)).backward()
            r_losses.append(st_r["ar_loss"])
            for si in range(n_sr):
                sync_s = ddp_model.no_sync() if (world > 1 and si < n_sr - 1) else contextlib.nullcontext()
                with sync_s:
                    loss_s, st_s = _run_synth_fwd(next(synth_it))
                    (loss_s / float(n_sr)).backward()
                s_losses.append(st_s["ar_loss"])

        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        sched.step()

        ema_d = min(0.998, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, pm in zip(ema_model.parameters(), raw_m.parameters()):
                if pm.requires_grad:
                    pe.mul_(ema_d).add_(pm, alpha=1.0 - ema_d)

        if rank == 0 and step % 500 == 0:
            gates = [float(torch.tanh(l.peak_gate).item()) for l in ema_model.trunk.layers] if cfg.use_live_peaks else [0.0]
            r_s = f" real_ar={np.mean(r_losses[-200:]):.3f}" if r_losses else ""
            print(
                f"[AR-FullScale step {step:05d}/{total_steps} ({time.perf_counter()-t_start:.0f}s) {'P2' if in_polish else 'P1'}] "
                f"synth_ar={np.mean(s_losses[-500:]):.3f}{r_s} peak_gate={np.mean(np.abs(gates)):.4f} lr={sched.get_last_lr()[0]:.2e}",
                flush=True,
            )

        if rank == 0 and (step % args.eval_every == 0 or step == args.synth_steps or step == total_steps):
            ev = _quick_val_ar(ema_model, tok, val_debug_rows, device, v_atoms, p_delta, p_min, n_draws=32)
            print(
                f"  [VAL debug_500 AR-Full (32d) @step {step}] Top1={100*ev['top1_acc']:.2f}% Top10={100*ev['top10_acc']:.2f}% "
                f"RawHit={100*ev['raw_hit_any']:.2f}% Tani={ev['top1_tanimoto']:.4f} "
                f"Valid={100*ev['raw_validity']:.1f}% Form={100*ev['raw_formula_match']:.1f}%",
                flush=True,
            )
            payload = {
                "cfg": cfg.__dict__,
                "model": ema_model.state_dict(),
                "step": step,
                "repr": "smiles",
                "decoder": ("ar_lora" if args.lora_rank > 0 else "ar"),
            }
            if args.lora_rank > 0:
                payload["lora_rank"] = int(args.lora_rank)
                payload["lora_alpha"] = float(args.lora_alpha)
            torch.save(payload, run_dir / "latest_ema.pt")
            if step == args.synth_steps:
                torch.save(payload, run_dir / "phase1_end_ema.pt")
            sc = float(ev["top1_acc"]) + 0.4 * float(ev["top10_acc"]) + 0.2 * float(ev["top1_tanimoto"])
            if sc > best_score:
                best_score = sc
                torch.save(payload, run_dir / "best.pt")
            save_json({"step": step, "val_debug_ar32": ev, "score": sc}, run_dir / f"val_step{step}.json")

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
