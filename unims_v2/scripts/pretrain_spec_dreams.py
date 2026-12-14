"""DreaMS-Style Unlabeled MS/MS Self-Supervised Pretraining for UniMS SpectrumEncoder (GeMS-17.8M).

Pretrains `SpectrumEncoder` (supports both 8Lx768d and Scaled 12Lx1024d) on millions of unlabeled
real tandem mass spectra (`gemsb_dedup.hdf5`, 17.84M spectra) with ZERO labeled molecules needed
(100% compliant with MassSpecGym's official Unlabeled Pretraining track, matching DreaMS):

  1. Masked Peak m/z + Intensity Modeling (MPM):
     - Keeps precursor token (index 0) unmasked; masks `mask_prob=0.25` of fragment peaks by zeroing
       input peak features AND setting masked peak m/z to 0.0 (preventing MassDiffBias leakage!).
     - Predicts 0.5 Da quantized peak m/z bin (`0..2000` classes) + normalized log-intensity from
       contextualized `peak_emb[masked]`.

  2. Sub-Spectrum View Contrastive InfoNCE (Noise & CE Invariance):
     - Encodes two independently peak-dropped / intensity-jittered views of each real spectrum and
       aligns L2-normalized projected `global_emb` via symmetric in-batch InfoNCE (`tau=0.07`).

Saves a clean `spec_encoder.state_dict()` + config checkpoint that drops directly into Stage 2/3!
"""

from __future__ import annotations

import argparse
import datetime
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from unims_v2.constants import (
    ADDUCT_UNK_ID,
    CE_UNK_ID,
    DEFAULT_DATA_ROOT,
    DEFAULT_WORKSPACE,
    INSTRUMENT_UNK_ID,
    MAX_PEAKS,
)
from unims_v2.data.datasets import augment_spectrum_peaks
from unims_v2.data.manifests import save_json
from unims_v2.models.spec_encoder import SpectrumEncoder
from unims_v2.spectra import PEAK_FEAT_DIM, select_and_featurize_peaks


def _init_dist() -> Tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45))
        return rank, world, local_rank, torch.device(f"cuda:{local_rank}")
    return 0, 1, 0, torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GeMSUnlabeledDataset(Dataset):
    """Worker-safe lazy HDF5 reader for GeMS deduplicated unlabeled real MS/MS spectra."""

    def __init__(
        self,
        h5_path: Path,
        max_peaks: int = MAX_PEAKS,
        min_quality: float = 0.60,
        max_spectra: int = 0,
        seed: int = 42,
    ):
        self.h5_path = str(h5_path)
        self.max_peaks = int(max_peaks)
        self._h5 = None

        with h5py.File(self.h5_path, "r") as h:
            n_tot = len(h["precursor_mz"])
            if min_quality > 0.0 and "quality" in h:
                q = h["quality"][:]
                p = h["precursor_mz"][:]
                idx = np.flatnonzero((q >= min_quality) & (p >= 50.0) & (p <= 1005.0))
            else:
                p = h["precursor_mz"][:]
                idx = np.flatnonzero((p >= 50.0) & (p <= 1005.0))
        if max_spectra > 0 and len(idx) > max_spectra:
            rng = np.random.default_rng(seed)
            idx = np.sort(rng.choice(idx, size=max_spectra, replace=False))
        self.indices = idx.astype(np.int64)

    def _get_h5(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> Dict[str, np.ndarray]:
        h = self._get_h5()
        ri = int(self.indices[i])
        mz = np.asarray(h["mz"][ri], dtype=np.float64)
        it = np.asarray(h["intensity"][ri], dtype=np.float64)
        prec = float(h["precursor_mz"][ri])

        if len(mz) < 3:
            return self.__getitem__((i + 13) % len(self.indices))

        # View 1: clean-ish view for Masked Peak Modeling + Contrastive anchor
        pf1, pm1 = select_and_featurize_peaks(mz, it, prec, max_peaks=self.max_peaks)
        # View 2: peak-dropped + intensity-jittered view for Contrastive invariance
        mz2, it2 = augment_spectrum_peaks(
            mz, it, prec, drop_prob_range=(0.15, 0.35), int_jitter_sigma=0.35, mz_jitter_da=0.002
        )
        pf2, pm2 = select_and_featurize_peaks(mz2, it2, prec, max_peaks=self.max_peaks)
        return {
            "pf1": pf1,
            "pm1": pm1,
            "pf2": pf2,
            "pm2": pm2,
        }


def _collate_gems(batch: List[Dict[str, np.ndarray]]) -> Dict[str, torch.Tensor]:
    B = len(batch)
    p1_max = max(len(x["pm1"]) for x in batch)
    p2_max = max(len(x["pm2"]) for x in batch)

    pf1 = torch.zeros((B, p1_max, PEAK_FEAT_DIM), dtype=torch.float32)
    pm1 = torch.zeros((B, p1_max), dtype=torch.float32)
    mk1 = torch.zeros((B, p1_max), dtype=torch.bool)

    pf2 = torch.zeros((B, p2_max, PEAK_FEAT_DIM), dtype=torch.float32)
    pm2 = torch.zeros((B, p2_max), dtype=torch.float32)
    mk2 = torch.zeros((B, p2_max), dtype=torch.bool)

    for i, x in enumerate(batch):
        n1 = len(x["pm1"])
        pf1[i, :n1] = torch.from_numpy(x["pf1"])
        pm1[i, :n1] = torch.from_numpy(x["pm1"])
        mk1[i, :n1] = True

        n2 = len(x["pm2"])
        pf2[i, :n2] = torch.from_numpy(x["pf2"])
        pm2[i, :n2] = torch.from_numpy(x["pm2"])
        mk2[i, :n2] = True

    return {
        "pf1": pf1, "pm1": pm1, "mk1": mk1,
        "pf2": pf2, "pm2": pm2, "mk2": mk2,
    }


class DreaMSSpecSSL(nn.Module):
    """Self-supervised wrapper around `SpectrumEncoder` (discarded after pretraining)."""

    MZ_BINS: int = 2010  # 0.5 Da bins covering [0, 1005 Da]

    def __init__(self, spec_encoder: SpectrumEncoder, proj_dim: int = 256):
        super().__init__()
        self.spec_encoder = spec_encoder
        out_dim = spec_encoder.out_dim
        self.mask_feat = nn.Parameter(torch.zeros(PEAK_FEAT_DIM))
        self.mz_head = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, self.MZ_BINS),
        )
        self.int_head = nn.Sequential(
            nn.Linear(out_dim, out_dim // 2),
            nn.GELU(),
            nn.Linear(out_dim // 2, 1),
        )
        self.cl_proj = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, proj_dim, bias=False),
        )

    def forward(
        self,
        pf1: torch.Tensor,
        pm1: torch.Tensor,
        mk1: torch.Tensor,
        pf2: torch.Tensor,
        pm2: torch.Tensor,
        mk2: torch.Tensor,
        mask_prob: float = 0.25,
        cl_tau: float = 0.07,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B, P1, _ = pf1.shape
        device = pf1.device

        # Mask EXACTLY ONE fragment peak per spectrum (NEVER index 0 precursor token!)
        # Guarantees 100% permutation-unambiguous Masked Peak Modeling in a set Transformer!
        is_frag = mk1.clone()
        is_frag[:, 0] = False
        mpm_mask = torch.zeros((B, P1), dtype=torch.bool, device=device)
        for bi in range(B):
            cands = is_frag[bi].nonzero(as_tuple=True)[0]
            if len(cands) > 0:
                pick = int(cands[torch.randint(len(cands), (1,), device=device).item()].item())
                mpm_mask[bi, pick] = True

        # Also randomly drop a fraction of OTHER context peaks so the encoder must infer from partial spectra
        ctx_drop = is_frag & (~mpm_mask) & (torch.rand((B, P1), device=device) < mask_prob)
        mk1_in = mk1 & (~ctx_drop)

        # Replace masked peak features with learned mask token and zero masked m/z (zero MassDiffBias leakage!)
        pf1_in = torch.where(mpm_mask.unsqueeze(-1), self.mask_feat.to(pf1.dtype).view(1, 1, -1), pf1)
        pm1_in = torch.where(mpm_mask, torch.zeros_like(pm1), pm1)

        ad = torch.full((B,), ADDUCT_UNK_ID, dtype=torch.long, device=device)
        ins = torch.full((B,), INSTRUMENT_UNK_ID, dtype=torch.long, device=device)
        ce = torch.full((B,), CE_UNK_ID, dtype=torch.long, device=device)
        hf = torch.zeros(B, dtype=torch.bool, device=device)

        o1 = self.spec_encoder(pf1_in, pm1_in, mk1_in, ad, ins, ce, formula_vec=None, has_formula=hf)
        o2 = self.spec_encoder(pf2, pm2, mk2, ad, ins, ce, formula_vec=None, has_formula=hf)

        # 1. Masked Peak m/z + Intensity Prediction (exact normalized log-intensity is feature index -3!)
        if mpm_mask.any():
            h_m = o1["peak_emb"][mpm_mask]
            tgt_mz_bin = (pm1[mpm_mask] * 2.0).long().clamp(0, self.MZ_BINS - 1)
            tgt_int = pf1[..., -3][mpm_mask].float()
            mz_logits = self.mz_head(h_m).float()
            int_pred = self.int_head(h_m).squeeze(-1).float()
            loss_mz = F.cross_entropy(mz_logits, tgt_mz_bin)
            loss_int = F.smooth_l1_loss(int_pred, tgt_int)
            with torch.no_grad():
                mz_acc = (mz_logits.argmax(dim=-1) == tgt_mz_bin).float().mean().item()
        else:
            loss_mz = o1["peak_emb"].sum() * 0.0
            loss_int = loss_mz
            mz_acc = 0.0

        # 2. Symmetric View Contrastive InfoNCE
        z1 = F.normalize(self.cl_proj(o1["global_emb"]).float(), dim=-1)
        z2 = F.normalize(self.cl_proj(o2["global_emb"]).float(), dim=-1)
        logits = (z1 @ z2.T) / cl_tau
        labels = torch.arange(B, device=device)
        loss_cl = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        with torch.no_grad():
            cl_acc = (logits.argmax(dim=-1) == labels).float().mean().item()

        loss = loss_mz + 2.0 * loss_int + 0.5 * loss_cl
        return loss, {
            "loss": float(loss.item()),
            "loss_mz": float(loss_mz.item()),
            "loss_int": float(loss_int.item()),
            "loss_cl": float(loss_cl.item()),
            "mz_acc": mz_acc,
            "cl_acc": cl_acc,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5-path", type=str, default=f"{DEFAULT_DATA_ROOT}/corpus/gemsb_dedup.hdf5")
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--run-name", type=str, default="unims3_dreams_spec_ssl_1024d")
    ap.add_argument("--enc-dim", type=int, default=1024)
    ap.add_argument("--out-dim", type=int, default=1024)
    ap.add_argument("--n-layers", type=int, default=12)
    ap.add_argument("--n-heads", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--use-subform", action="store_true")
    ap.add_argument("--min-quality", type=float, default=0.60)
    ap.add_argument("--max-spectra", type=int, default=0, help="0 = use all quality-filtered GeMS spectra (~17M)")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--mask-prob", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rank, world, local_rank, device = _init_dist()
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    run_dir = Path(args.workspace) / "runs" / args.run_name
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    ds = GeMSUnlabeledDataset(
        Path(args.h5_path), min_quality=args.min_quality, max_spectra=args.max_spectra, seed=args.seed
    )
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed) if world > 1 else None
    loader = DataLoader(
        ds, batch_size=args.batch_size, sampler=sampler, shuffle=(sampler is None),
        num_workers=args.workers, pin_memory=True, drop_last=True, persistent_workers=(args.workers > 0),
        multiprocessing_context=("spawn" if args.workers > 0 else None),
        collate_fn=_collate_gems,
    )
    if len(loader) == 0:
        raise ValueError(
            f"GeMS DataLoader has 0 batches (dataset={len(ds)}, world={world}, batch_size={args.batch_size})!"
        )

    spec_enc = SpectrumEncoder(
        enc_dim=args.enc_dim, out_dim=args.out_dim, n_layers=args.n_layers, n_heads=args.n_heads,
        dropout=args.dropout, use_subform=args.use_subform,
    ).to(device)
    ssl_model = DreaMSSpecSSL(spec_enc).to(device)
    # Note: unused supervised heads (fp/formula/length/subform/meta) do not get grads in SSL -> find_unused_parameters=True
    ddp_model = DDP(ssl_model, device_ids=[local_rank], find_unused_parameters=True) if world > 1 else ssl_model

    opt = torch.optim.AdamW(ssl_model.parameters(), lr=args.lr, weight_decay=2e-2, betas=(0.9, 0.95))
    warmup = min(1000, max(100, args.steps // 15))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / max(warmup, 1)
        if s < warmup
        else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(args.steps - warmup, 1))),
    )

    if rank == 0:
        n_enc = sum(p.numel() for p in spec_enc.parameters()) / 1e6
        print(
            f"[DreaMS-SSL] GeMS={len(ds):,} spectra | SpectrumEncoder={args.n_layers}Lx{args.enc_dim}d->{args.out_dim}d "
            f"({n_enc:.2f}M params) | steps={args.steps}, bs={args.batch_size}x{world}={args.batch_size*world}",
            flush=True,
        )

    step = 0
    epoch = 0
    t0 = time.perf_counter()
    buf: Dict[str, List[float]] = {k: [] for k in ("loss", "loss_mz", "loss_int", "loss_cl", "mz_acc", "cl_acc")}

    while step < args.steps:
        epoch += 1
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            if step >= args.steps:
                break
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss, st = ddp_model(
                    batch["pf1"].to(device, non_blocking=True),
                    batch["pm1"].to(device, non_blocking=True),
                    batch["mk1"].to(device, non_blocking=True),
                    batch["pf2"].to(device, non_blocking=True),
                    batch["pm2"].to(device, non_blocking=True),
                    batch["mk2"].to(device, non_blocking=True),
                    mask_prob=args.mask_prob,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ssl_model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            for k, v in st.items():
                buf[k].append(v)

            if rank == 0 and (step % 200 == 0 or step == 1):
                print(
                    f"[DreaMS-SSL Step {step:05d}/{args.steps} ({(time.perf_counter()-t0)/60:.1f}m)] "
                    f"loss={np.mean(buf['loss']):.3f} mz={np.mean(buf['loss_mz']):.3f} (acc={100*np.mean(buf['mz_acc']):.1f}%) "
                    f"int={np.mean(buf['loss_int']):.4f} cl={np.mean(buf['loss_cl']):.3f} (acc={100*np.mean(buf['cl_acc']):.1f}%) "
                    f"lr={sched.get_last_lr()[0]:.2e}",
                    flush=True,
                )
                for k in buf:
                    buf[k].clear()

            if step % args.save_every == 0 or step == args.steps:
                if rank == 0:
                    raw_enc = (ddp_model.module if world > 1 else ddp_model).spec_encoder
                    payload = {
                        "spec_encoder": raw_enc.state_dict(),
                        "cfg": {
                            "enc_dim": args.enc_dim,
                            "out_dim": args.out_dim,
                            "n_layers": args.n_layers,
                            "n_heads": args.n_heads,
                            "dropout": args.dropout,
                            "use_subform": args.use_subform,
                        },
                        "step": step,
                        "n_gems_spectra": len(ds),
                    }
                    torch.save(payload, run_dir / f"spec_ssl_step{step}.pt")
                    torch.save(payload, run_dir / "best.pt")
                    save_json({"step": step, "n_gems_spectra": len(ds), "cfg": payload["cfg"]}, run_dir / "meta.json")
                if world > 1:
                    dist.barrier()

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
