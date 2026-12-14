"""Fit OOF (Out-Of-Fold) Spectral Fingerprint Noise Model strictly on MassSpecGym TRAIN molecules.

Never reads validation or test spectra/labels!
Uses a fast molecule-disjoint 10% holdout of MassSpecGym TRAIN (`train_oof_val`) trained on the
remaining 90% of TRAIN (`train_oof_fit`), measures true-bit false-negative rate and false-positive
bit count per molecule at the OOF-optimal threshold, and saves `oof_fp_noise.json` for Stage 1 MDLM!
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from unims_v2.constants import DEFAULT_DATA_ROOT, DEFAULT_WORKSPACE
from unims_v2.data.datasets import PairedMSDataset, build_mol_feature_cache, collate_paired_ms
from unims_v2.data.manifests import load_massspecgym_tsv, save_json
from unims_v2.models.spec_encoder import SpectrumEncoder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_root = Path(args.data_root)
    cache_dir = Path(args.workspace) / "data_cache"
    rows = load_massspecgym_tsv(data_root / "msgym" / "MassSpecGym1.5.tsv")
    train_rows = [r for r in rows if r["fold"].strip() == "train"]

    mol_cache = build_mol_feature_cache(
        list({r["smiles"].strip() for r in train_rows}),
        max_cuts=2,
        max_fragments=192,
        workers=24,
        cache_path=cache_dir / "mol_cache_c2_f192.pkl",
    )

    # Strictly molecule-disjoint 90/10 split of TRAIN only (by inchikey14!)
    ik_to_rows: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in train_rows:
        mc = mol_cache.get(r["smiles"].strip())
        if mc is not None:
            ik_to_rows[mc["inchikey14"]].append(r)

    rng = np.random.default_rng(args.seed)
    all_iks = sorted(ik_to_rows.keys())
    rng.shuffle(all_iks)
    n_oof = max(1, len(all_iks) // 10)
    oof_iks = set(all_iks[:n_oof])
    fit_rows = [r for ik in all_iks[n_oof:] for r in ik_to_rows[ik]]
    oof_rows = [r for ik in all_iks[:n_oof] for r in ik_to_rows[ik]]
    print(f"[OOF FP] Train-only split: fit={len(fit_rows)} ({len(all_iks)-n_oof} mols), oof={len(oof_rows)} ({n_oof} mols)")

    fit_ds = PairedMSDataset(fit_rows, mol_cache, n_hard_neg=0, is_train=True)
    oof_ds = PairedMSDataset(oof_rows, mol_cache, n_hard_neg=0, is_train=False)
    fit_loader = DataLoader(
        fit_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True,
        collate_fn=partial(collate_paired_ms, mol_cache=mol_cache),
    )
    oof_loader = DataLoader(
        oof_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True,
        collate_fn=partial(collate_paired_ms, mol_cache=mol_cache),
    )

    enc = SpectrumEncoder(enc_dim=512, out_dim=512, n_layers=6, n_heads=8, dropout=0.1).to(device)
    opt = torch.optim.AdamW(enc.parameters(), lr=args.lr, weight_decay=1e-2)

    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        enc.train()
        losses = []
        for batch in fit_loader:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = enc(
                    batch["peak_feats"].to(device),
                    batch["peak_mz"].to(device),
                    batch["peak_mask"].to(device),
                    batch["adduct_id"].to(device),
                    batch["inst_id"].to(device),
                    batch["ce_bin"].to(device),
                )
                loss = F.binary_cross_entropy_with_logits(out["fp_logits"].float(), batch["fp_targets"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        print(f"[OOF FP] Epoch {ep}/{args.epochs} bce={np.mean(losses):.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    enc.eval()
    probs_list, trues_list = [], []
    with torch.no_grad():
        for batch in oof_loader:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = enc(
                    batch["peak_feats"].to(device),
                    batch["peak_mz"].to(device),
                    batch["peak_mask"].to(device),
                    batch["adduct_id"].to(device),
                    batch["inst_id"].to(device),
                    batch["ce_bin"].to(device),
                )
            probs_list.append(torch.sigmoid(out["fp_logits"].float()).cpu().numpy())
            trues_list.append(batch["fp_targets"].numpy())

    probs_all = np.concatenate(probs_list, axis=0)
    trues_all = np.concatenate(trues_list, axis=0)

    best_tani, best_thr, best_fn, best_fp = 0.0, 0.25, 0.35, 12.0
    for thr in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
        pred = (probs_all >= thr).astype(np.float32)
        tp = (pred * trues_all).sum(axis=1)
        fn = ((1.0 - pred) * trues_all).sum(axis=1)
        fp = (pred * (1.0 - trues_all)).sum(axis=1)
        tani = float((tp / np.maximum(tp + fn + fp, 1.0)).mean())
        fn_rate = float((fn / np.maximum(tp + fn, 1.0)).mean())
        fp_cnt = float(fp.mean())
        print(f"  OOF thr={thr:.2f} | tani={tani:.4f} | fn_rate={fn_rate:.4f} | fp_count={fp_cnt:.2f}")
        if tani > best_tani:
            best_tani, best_thr, best_fn, best_fp = tani, thr, fn_rate, fp_cnt

    summary = {
        "provenance": "MassSpecGym1.5 train-only 90/10 molecule-disjoint OOF (ZERO val/test access)",
        "n_oof_spectra": int(len(oof_rows)),
        "n_oof_mols": int(n_oof),
        "oof_best_thr": best_thr,
        "oof_best_tanimoto": best_tani,
        "oof_fn_rate": best_fn,
        "oof_fp_count": best_fp,
    }
    save_json(summary, cache_dir / "oof_fp_noise.json")
    print(f"[OOF FP] Saved -> {cache_dir / 'oof_fp_noise.json'}\n{json.dumps(summary, indent=2)}")


if __name__ == "__main__":
    main()
