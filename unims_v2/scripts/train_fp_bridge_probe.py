"""Fast Controlled FP Bridge Probe: Real-Only vs Real + Self-Bootstrapped on val_debug_500 & val_confirm_3k.

Directly validates Codex Gate 1 P1:
- Measures binary 4096-bit ECFP4 Tanimoto at frozen debug-selected threshold AND continuous cosine
  on the EXACT SAME `val_confirm_3k` panel (3,016 OOD queries / 513 unseen molecules).
- Tests matched step budget for Real-Only vs Real + 486k Self-Bootstrapped spectra.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from unims_v2.chem import formula_to_vector, mol_from_smiles, morgan_fp
from unims_v2.constants import (
    ADDUCT_TO_ID,
    ADDUCT_UNK_ID,
    CE_UNK_ID,
    DEFAULT_DATA_ROOT,
    DEFAULT_WORKSPACE,
    INSTRUMENT_TO_ID,
    INSTRUMENT_UNK_ID,
    MAX_PEAKS,
    ce_to_bin,
    normalize_instrument,
)
from unims_v2.data.datasets import augment_spectrum_peaks, build_mol_feature_cache
from unims_v2.data.manifests import assert_zero_leakage, load_massspecgym_tsv, save_json
from unims_v2.models.spec_encoder import SpectrumEncoder
from unims_v2.spectra import (
    PEAK_FEAT_DIM,
    SUBFORMULA_FEAT_DIM,
    annotate_peaks_subformula,
    parse_peak_csv,
    select_and_featurize_peaks,
)


class FastRealFPDataset(Dataset):
    def __init__(self, rows: List[Dict[str, str]], mol_cache: Dict[str, Dict[str, object]], augment: bool = True, use_subform: bool = False):
        self.mol_cache = mol_cache
        self.augment = augment
        self.use_subform = use_subform
        self.recs = []
        for r in rows:
            smi = r["smiles"].strip()
            mc = mol_cache.get(smi)
            if mc is None:
                continue
            ad_str = (r.get("adduct") or "[M+H]+").strip()
            ad_id = ADDUCT_TO_ID.get(ad_str, ADDUCT_UNK_ID)
            inorm = normalize_instrument(r.get("instrument_type"))
            in_id = INSTRUMENT_TO_ID.get(inorm, INSTRUMENT_UNK_ID) if inorm else INSTRUMENT_UNK_ID
            ce_raw = r.get("collision_energy")
            ce_v = float(ce_raw) if (ce_raw is not None and str(ce_raw).strip() not in ("", "nan", "None")) else None
            f_vec, ok_f = formula_to_vector(r.get("formula"))
            self.recs.append({
                "smiles": smi, "ik": mc["inchikey14"],
                "mzs": r["mzs"], "ints": r["intensities"],
                "prec": float(r["precursor_mz"]),
                "ad_str": ad_str,
                "ad": ad_id, "inst": in_id, "ce": ce_to_bin(ce_v),
                "fvec": f_vec, "ok_f": ok_f,
            })

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        r = self.recs[idx]
        mzs, ints = parse_peak_csv(r["mzs"], r["ints"])
        if self.augment and random.random() < 0.8:
            mzs, ints = augment_spectrum_peaks(mzs, ints, r["prec"])
        pf, pm = select_and_featurize_peaks(mzs, ints, r["prec"], max_peaks=MAX_PEAKS)
        sf = annotate_peaks_subformula(pm, r["fvec"] if r["ok_f"] else None, adduct=r["ad_str"]) if self.use_subform else None
        inst = INSTRUMENT_UNK_ID if (self.augment and random.random() < 0.10) else r["inst"]
        ce = CE_UNK_ID if (self.augment and random.random() < 0.15) else r["ce"]
        return {
            "pf": pf, "pm": pm, "sf": sf, "ad": r["ad"], "inst": inst, "ce": ce,
            "fp": self.mol_cache[r["smiles"]]["fp"],
            "fvec": r["fvec"], "ok_f": r["ok_f"],
        }


class FastSynthFPDataset(Dataset):
    def __init__(self, pt_paths: Sequence[Path], holdout_iks: Set[str], use_subform: bool = False):
        self.use_subform = use_subform
        self.smiles: List[str] = []
        self.iks: List[str] = []
        self.formulas: List[str] = []
        mi_c, ad_c, in_c, ce_c, pr_c, mz_c, int_c = [], [], [], [], [], [], []
        off_c = [np.array([0], dtype=np.int64)]
        m_base, p_base = 0, 0
        for pt_path in pt_paths:
            p = torch.load(pt_path, map_location="cpu", weights_only=False)
            assert_zero_leakage(set(p["inchikey14"]), holdout_iks, context=f"FastSynthFPDataset({pt_path})")
            self.smiles.extend(p["smiles"])
            self.iks.extend(p["inchikey14"])
            self.formulas.extend(p["formulas"])
            mi_c.append(p["mol_idx"].astype(np.int32) + m_base)
            ad_c.append(p["adduct_id"]); in_c.append(p["inst_id"]); ce_c.append(p["ce_bin"]); pr_c.append(p["precursor_mz"])
            mz_c.append(p["peak_mzs"]); int_c.append(p["peak_ints"])
            offs = p["peak_offsets"].astype(np.int64)
            off_c.append(offs[1:] + p_base)
            m_base += len(p["smiles"]); p_base += len(p["peak_mzs"])
        self.mol_idx = np.concatenate(mi_c, 0); self.ad = np.concatenate(ad_c, 0); self.inst = np.concatenate(in_c, 0)
        self.ce = np.concatenate(ce_c, 0); self.prec = np.concatenate(pr_c, 0)
        self.off = np.concatenate(off_c, 0); self.mzs = np.concatenate(mz_c, 0); self.ints = np.concatenate(int_c, 0)

    def __len__(self) -> int:
        return len(self.mol_idx)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        mi = int(self.mol_idx[idx])
        mol = mol_from_smiles(self.smiles[mi])
        if mol is None or mol.GetNumAtoms() == 0:
            return self.__getitem__((idx + 1) % len(self))
        s0, s1 = int(self.off[idx]), int(self.off[idx + 1])
        mzs = self.mzs[s0:s1].astype(np.float64)
        ints = self.ints[s0:s1].astype(np.float64)
        prec = float(self.prec[idx])
        if len(mzs) > 2:
            mzs, ints = augment_spectrum_peaks(mzs, ints, prec, drop_prob_range=(0.10, 0.30), int_jitter_sigma=0.35, mz_jitter_da=0.002)
        pf, pm = select_and_featurize_peaks(mzs, ints, prec, max_peaks=MAX_PEAKS)
        fp = morgan_fp(mol, n_bits=4096, radius=2, as_numpy=True)
        f_vec, ok_f = formula_to_vector(self.formulas[mi])
        sf = annotate_peaks_subformula(pm, f_vec if ok_f else None, adduct="[M+H]+") if self.use_subform else None
        inst = INSTRUMENT_UNK_ID if random.random() < 0.15 else int(self.inst[idx])
        ce = CE_UNK_ID if random.random() < 0.20 else int(self.ce[idx])
        return {"pf": pf, "pm": pm, "sf": sf, "ad": int(self.ad[idx]), "inst": inst, "ce": ce, "fp": fp, "fvec": f_vec, "ok_f": ok_f}


def _collate_fp(batch: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
    B = len(batch)
    mp = max(len(x["pm"]) for x in batch)
    pf = torch.zeros((B, mp, PEAK_FEAT_DIM), dtype=torch.float32)
    pm = torch.zeros((B, mp), dtype=torch.float32)
    has_sf = batch[0].get("sf") is not None
    sf = torch.zeros((B, mp, SUBFORMULA_FEAT_DIM), dtype=torch.float32) if has_sf else None
    mask = torch.zeros((B, mp), dtype=torch.bool)
    ad = torch.zeros(B, dtype=torch.long)
    inst = torch.zeros(B, dtype=torch.long)
    ce = torch.zeros(B, dtype=torch.long)
    fp = torch.zeros((B, 4096), dtype=torch.float32)
    fvec = torch.zeros((B, 60), dtype=torch.long)
    ok_f = torch.zeros(B, dtype=torch.bool)
    for i, x in enumerate(batch):
        p = len(x["pm"])
        pf[i, :p] = torch.from_numpy(x["pf"])
        pm[i, :p] = torch.from_numpy(x["pm"])
        if has_sf:
            sf[i, :p] = torch.from_numpy(x["sf"])
        mask[i, :p] = True
        ad[i] = x["ad"]; inst[i] = x["inst"]; ce[i] = x["ce"]
        fp[i] = torch.from_numpy(x["fp"].astype(np.float32))
        fvec[i] = torch.from_numpy(x["fvec"])
        ok_f[i] = bool(x["ok_f"])
    return {"pf": pf, "pm": pm, "sf": sf, "mask": mask, "ad": ad, "inst": inst, "ce": ce, "fp": fp, "fvec": fvec, "ok_f": ok_f}


def _fp_loss(logits: torch.Tensor, tgt: torch.Tensor, bce_w: float = 40.0, tani_w: float = 4.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits.float(), tgt.float())
    p = torch.sigmoid(logits.float())
    inter = (p * tgt.float()).sum(dim=-1)
    union = (p + tgt.float() - p * tgt.float()).sum(dim=-1).clamp(min=1e-6)
    stani = (1.0 - inter / union).mean()
    return bce_w * bce + tani_w * stani


@torch.no_grad()
def _eval_fp(
    enc: SpectrumEncoder, loader: DataLoader, device: torch.device,
    fixed_thr: Optional[float] = None, known_formula: bool = False,
) -> Dict[str, float]:
    enc.eval()
    ps, ys = [], []
    for b in loader:
        fv = b["fvec"].to(device) if known_formula else None
        hf = b["ok_f"].to(device) if known_formula else torch.zeros(len(b["ad"]), dtype=torch.bool, device=device)
        sf = b["sf"].to(device) if (known_formula and b.get("sf") is not None) else None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = enc(
                b["pf"].to(device), b["pm"].to(device), b["mask"].to(device),
                b["ad"].to(device), b["inst"].to(device), b["ce"].to(device),
                formula_vec=fv, has_formula=hf, subform_feats=sf,
            )
        ps.append(torch.sigmoid(out["fp_logits"].float()).cpu().numpy())
        ys.append(b["fp"].numpy())
    P = np.concatenate(ps, 0); Y = np.concatenate(ys, 0)
    cos = float(((P * Y).sum(1) / (np.linalg.norm(P, axis=1) * np.linalg.norm(Y, axis=1) + 1e-8)).mean())
    if fixed_thr is not None:
        pb = (P >= fixed_thr).astype(np.float32)
        tp = (pb * Y).sum(1); fn = ((1 - pb) * Y).sum(1); fp_c = (pb * (1 - Y)).sum(1)
        tani = float((tp / np.maximum(tp + fn + fp_c, 1.0)).mean())
        return {
            "thr": fixed_thr, "binary_tanimoto": tani, "cont_cosine": cos,
            "fn_rate": float((fn / np.maximum(tp + fn, 1.0)).mean()),
            "fp_count": float(fp_c.mean()), "pred_bits": float(pb.sum(1).mean()),
        }
    best_t, best_thr = -1.0, 0.35
    for thr in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
        pb = (P >= thr).astype(np.float32)
        inter = (pb * Y).sum(1)
        union = np.maximum((pb + Y - pb * Y).sum(1), 1.0)
        t = float((inter / union).mean())
        if t > best_t:
            best_t, best_thr = t, thr
    pb = (P >= best_thr).astype(np.float32)
    tp = (pb * Y).sum(1); fn = ((1 - pb) * Y).sum(1); fp_c = (pb * (1 - Y)).sum(1)
    return {
        "best_thr": best_thr, "binary_tanimoto": best_t, "cont_cosine": cos,
        "fn_rate": float((fn / np.maximum(tp + fn, 1.0)).mean()),
        "fp_count": float(fp_c.mean()), "pred_bits": float(pb.sum(1).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--run-name", type=str, default="fp_bridge_bootstrapped")
    ap.add_argument("--bootstrapped-pt", nargs="*", default=[])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--eval-every", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--dual-formula", action="store_true", default=False, help="Train with 50% known-formula / 50% unknown-formula conditioning")
    ap.add_argument("--subformula-peaks", action="store_true", default=False, help="Add 100%-internal exact-mass subformula & neutral-loss peak features")
    ap.add_argument("--pretrain-synth-steps", type=int, default=0, help="Pretrain on synthetic spectra before mixing real spectra")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ws = Path(args.workspace); cache_dir = ws / "data_cache"
    run_dir = ws / "runs" / args.run_name; run_dir.mkdir(parents=True, exist_ok=True)

    rows = load_massspecgym_tsv(Path(args.data_root) / "msgym" / "MassSpecGym1.5.tsv")
    train_rows = [r for r in rows if r["fold"].strip() == "train"]
    val_rows = [r for r in rows if r["fold"].strip() == "val"]
    holdout_iks = set((cache_dir / "holdout_inchikey14.txt").read_text().splitlines())
    panels = json.loads((cache_dir / "val_panels.json").read_text())
    val_debug_rows = [r for r in val_rows if r["identifier"].strip() in set(panels["val_debug_500"])]
    val_confirm_rows = [r for r in val_rows if r["identifier"].strip() in set(panels["val_confirm_3k"])]

    mol_cache = build_mol_feature_cache(
        list({r["smiles"].strip() for r in train_rows + val_rows}),
        max_cuts=2, max_fragments=192, workers=24,
        cache_path=cache_dir / "mol_cache_c2_f192_canon.pkl",
    )

    real_ds = FastRealFPDataset(train_rows, mol_cache, augment=True, use_subform=args.subformula_peaks)
    ik_cnt = Counter(r["ik"] for r in real_ds.recs)
    wts = [1.0 / math.sqrt(ik_cnt[r["ik"]]) for r in real_ds.recs]
    real_loader = DataLoader(
        real_ds, batch_size=args.batch_size,
        sampler=WeightedRandomSampler(wts, num_samples=len(real_ds), replacement=True),
        num_workers=6, pin_memory=True, drop_last=True, persistent_workers=True, collate_fn=_collate_fp,
    )
    debug_loader = DataLoader(FastRealFPDataset(val_debug_rows, mol_cache, augment=False, use_subform=args.subformula_peaks), batch_size=256, shuffle=False, num_workers=4, collate_fn=_collate_fp)
    confirm_loader = DataLoader(FastRealFPDataset(val_confirm_rows, mol_cache, augment=False, use_subform=args.subformula_peaks), batch_size=256, shuffle=False, num_workers=4, collate_fn=_collate_fp)

    synth_loader = None
    bt_paths = [Path(p) for p in (args.bootstrapped_pt or []) if p]
    if bt_paths:
        s_ds = FastSynthFPDataset(bt_paths, holdout_iks, use_subform=args.subformula_peaks)
        synth_loader = DataLoader(s_ds, batch_size=args.batch_size, shuffle=True, num_workers=6, pin_memory=True, drop_last=True, persistent_workers=True, collate_fn=_collate_fp)
        print(f"[FPProbe] Loaded {len(s_ds):,} self-bootstrapped spectra across {len(s_ds.smiles):,} clean mols ({len(bt_paths)} shards)")

    enc = SpectrumEncoder(
        enc_dim=args.dim, out_dim=args.dim, n_layers=args.layers, n_heads=8,
        dropout=args.dropout, use_subform=args.subformula_peaks,
    ).to(device)
    opt = torch.optim.AdamW(enc.parameters(), lr=args.lr, weight_decay=3e-2, betas=(0.9, 0.98))
    warmup = min(500, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warmup, 1) if s < warmup else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(args.steps - warmup, 1)))
    )

    def _inf(dl):
        while True:
            for x in dl:
                yield x

    r_it = _inf(real_loader)
    s_it = _inf(synth_loader) if synth_loader is not None else None
    best_tani, best_thr = -1.0, 0.35
    t0 = time.perf_counter()

    enc.train()
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        use_real = (s_it is None) or (step > args.pretrain_synth_steps and (step % 2 == 0 or args.pretrain_synth_steps == 0))
        if use_real:
            rb = next(r_it)
            if args.dual_formula:
                hf_r = rb["ok_f"].to(device) & (torch.rand(len(rb["ad"]), device=device) < 0.5)
                fv_r = rb["fvec"].to(device)
            else:
                hf_r = torch.zeros(len(rb["ad"]), dtype=torch.bool, device=device)
                fv_r = None
            sf_r = rb["sf"].to(device) if (args.dual_formula and rb.get("sf") is not None) else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ro = enc(
                    rb["pf"].to(device), rb["pm"].to(device), rb["mask"].to(device),
                    rb["ad"].to(device), rb["inst"].to(device), rb["ce"].to(device),
                    formula_vec=fv_r, has_formula=hf_r, subform_feats=sf_r,
                )
                lr_val = _fp_loss(ro["fp_logits"], rb["fp"].to(device))
            lr_val.backward()

        if s_it is not None:
            sb = next(s_it)
            if args.dual_formula:
                hf_s = sb["ok_f"].to(device) & (torch.rand(len(sb["ad"]), device=device) < 0.5)
                fv_s = sb["fvec"].to(device)
            else:
                hf_s = torch.zeros(len(sb["ad"]), dtype=torch.bool, device=device)
                fv_s = None
            sf_s = sb["sf"].to(device) if (args.dual_formula and sb.get("sf") is not None) else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                so = enc(
                    sb["pf"].to(device), sb["pm"].to(device), sb["mask"].to(device),
                    sb["ad"].to(device), sb["inst"].to(device), sb["ce"].to(device),
                    formula_vec=fv_s, has_formula=hf_s, subform_feats=sf_s,
                )
                ls_val = _fp_loss(so["fp_logits"], sb["fp"].to(device))
            ls_val.backward()

        torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
        opt.step(); sched.step()

        if step % args.eval_every == 0 or step == args.steps:
            ev_unk = _eval_fp(enc, debug_loader, device, known_formula=False)
            ev_kn = _eval_fp(enc, debug_loader, device, known_formula=True) if args.dual_formula else ev_unk
            enc.train()
            print(
                f"Step {step:05d}/{args.steps} ({time.perf_counter()-t0:.0f}s) | "
                f"UNK_F tani={ev_unk['binary_tanimoto']:.4f} (@{ev_unk['best_thr']:.2f}) cos={ev_unk['cont_cosine']:.4f} | "
                f"KNOWN_F tani={ev_kn['binary_tanimoto']:.4f} (@{ev_kn['best_thr']:.2f}) cos={ev_kn['cont_cosine']:.4f}",
                flush=True,
            )
            score_tani = ev_kn["binary_tanimoto"] if args.dual_formula else ev_unk["binary_tanimoto"]
            if score_tani > best_tani:
                best_tani = score_tani
                best_thr = ev_kn["best_thr"] if args.dual_formula else ev_unk["best_thr"]
                torch.save({"model": enc.state_dict(), "step": step, "best_thr_unk": ev_unk["best_thr"], "best_thr_known": ev_kn["best_thr"]}, run_dir / "best.pt")

    ck = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    enc.load_state_dict(ck["model"])
    conf_unk = _eval_fp(enc, confirm_loader, device, fixed_thr=float(ck["best_thr_unk"]), known_formula=False)
    conf_kn = _eval_fp(enc, confirm_loader, device, fixed_thr=float(ck["best_thr_known"]), known_formula=True) if args.dual_formula else conf_unk
    out_summary = {"args": vars(args), "best_step": ck["step"], "confirm_3k_unknown_formula": conf_unk, "confirm_3k_known_formula": conf_kn}
    print(f"[FPProbe CONFIRM_3K]\n{json.dumps(out_summary, indent=2)}")
    save_json(out_summary, run_dir / "summary.json")


if __name__ == "__main__":
    main()
