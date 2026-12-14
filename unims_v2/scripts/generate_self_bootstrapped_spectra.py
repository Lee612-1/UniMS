"""Bidirectional Self-Bootstrapping Generator (UniMS 2.0 Core Contribution).

Uses UniMS 2.0's OWN Exact-Mass Forward Simulator (trained STRICTLY on MassSpecGym train fold!)
to simulate realistic, exact-mass MS/MS spectra for clean data-safe unlabeled molecules
(`mols_2.5M_datasafe.tsv`, Tanimoto < 0.7 to MassSpecGym val/test, 0 holdout InChIKey overlap).

Those self-bootstrapped synthetic spectra then train UniMS 2.0's OWN Inverse Spectral Encoder
(MaxSim Retrieval + Compositional Bridge + Live-Peak De Novo) alongside real MassSpecGym train
spectra — closing the bidirectional loop with zero external models and zero data leakage!
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import time
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from rdkit import Chem
from unims_v2.chem import inchikey14, mol_formula, mol_from_smiles, safe_decode_to_mol
from unims_v2.constants import (
    ADDUCT_TO_ID,
    CE_UNK_ID,
    DEFAULT_WORKSPACE,
    INSTRUMENT_TO_ID,
    MZ_MAX,
    PROTON_MASS,
    SODIUM_ION_MASS,
)
from unims_v2.data.manifests import assert_zero_leakage, save_json
from unims_v2.fragments import N_DH, extract_fragments, fragment_ion_masses
from unims_v2.models.mol_encoder import collate_mol_graphs, featurize_mol_graph
from unims_v2.models.unims import UniMS2, UniMS2Config, load_unims2_checkpoint
from unims_v2.spectra import official_bin_indices


def _init_worker() -> None:
    torch.set_num_threads(1)


def _featurize_chunk_item(args: Tuple[str, str, int, int], adduct_na_prob: float = 0.0) -> Optional[Dict[str, object]]:
    raw_s, formula_hint, max_cuts, max_frags = args
    mol = Chem.MolFromSmiles(raw_s)
    if mol is None:
        mol = safe_decode_to_mol(raw_s)
    if mol is None or mol.GetNumAtoms() < 3 or mol.GetNumAtoms() > 75:
        return None
    smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    if smi != raw_s:
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() < 3 or mol.GetNumAtoms() > 75:
            return None
    ik = inchikey14(mol)
    if ik is None:
        return None
    fr = extract_fragments(mol, max_cuts=max_cuts, max_fragments=max_frags)
    pm = float(fr.base_masses[0])
    prec_mz = pm + PROTON_MASS
    # Apply the original precursor window independently to each allowed adduct.
    prec_na = pm + SODIUM_ION_MASS
    ions = {}
    for suffix, adduct, precursor, prob in (
        ("h", "[M+H]+", prec_mz, 1.0 - adduct_na_prob),
        ("na", "[M+Na]+", prec_na, adduct_na_prob),
    ):
        if prob <= 0.0 or not 50.0 <= precursor <= 995.0:
            continue
        ion, feas = fragment_ion_masses(fr, adduct=adduct)
        if not feas.any():
            continue
        bins = np.full(ion.shape, -1, dtype=np.int32)
        bins[feas] = official_bin_indices(ion[feas]).astype(np.int32)
        ions[f"ion_{suffix}"] = ion.astype(np.float32)
        ions[f"bins_{suffix}"] = bins
        ions[f"feas_{suffix}"] = feas
    if not ions:
        return None
    g = featurize_mol_graph(mol)
    form = formula_hint if formula_hint else mol_formula(mol)
    return {
        "smiles": smi,
        "inchikey14": ik,
        "formula": form,
        "parent_mass": pm,
        "precursor_mz": prec_mz,
        "graph": g,
        "n_atoms": fr.n_atoms,
        "frag_masks": fr.masks,
        "frag_depths": fr.cut_depths,
        "frag_base_masses": fr.base_masses.astype(np.float32),
        "frag_atom_counts": fr.atom_counts,
        "precursor_mz_na": prec_na,
        **ions,
    }


def _pack_predicted_spectrum(
    pred_int: np.ndarray,   # [F, C]
    ion_mz: np.ndarray,     # [F, C]
    bins: np.ndarray,       # [F, C]
    feas: np.ndarray,       # [F, C]
    max_peaks: int = 64,
    min_rel_int: float = 0.005,
    *,
    precursor_mz: Optional[float] = None,
    rng: Optional[np.random.Generator] = None,
    mz_jitter_ppm: float = 0.0,
    int_jitter_sigma: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Merge duplicate 0.01 Da bins (intensity-weighted exact m/z) & keep top-K peaks."""
    keep = feas & (bins >= 0) & (pred_int > 1e-4)
    if not keep.any():
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float16)

    kb = bins[keep]
    kmz = ion_mz[keep].astype(np.float64)
    kint = pred_int[keep].astype(np.float64)

    ub, inv = np.unique(kb, return_inverse=True)
    sum_int = np.zeros(len(ub), dtype=np.float64)
    sum_mz_int = np.zeros(len(ub), dtype=np.float64)
    np.add.at(sum_int, inv, kint)
    np.add.at(sum_mz_int, inv, kmz * kint)

    mx = float(sum_int.max())
    if mx <= 0.0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float16)

    rel = sum_int / mx
    valid = rel >= min_rel_int
    if not valid.any():
        top1 = int(np.argmax(rel))
        valid[top1] = True

    out_mz = (sum_mz_int[valid] / np.maximum(sum_int[valid], 1e-12)).astype(np.float32)
    out_int = rel[valid].astype(np.float32)

    if len(out_int) > max_peaks:
        top_idx = np.argpartition(out_int, -max_peaks)[-max_peaks:]
        out_mz = out_mz[top_idx]
        out_int = out_int[top_idx]

    if mz_jitter_ppm > 0.0:
        if precursor_mz is None or rng is None:
            raise ValueError("m/z jitter requires precursor_mz and rng")
        pbin = official_bin_indices(np.array([precursor_mz], dtype=np.float32))[0]
        fragments = official_bin_indices(out_mz) != pbin
        shifts = rng.normal(0.0, mz_jitter_ppm * 1e-6, size=fragments.sum())
        out_mz[fragments] = np.clip(out_mz[fragments] * (1.0 + shifts), 10.0, MZ_MAX - 0.1)
    if int_jitter_sigma > 0.0:
        if rng is None:
            raise ValueError("Intensity jitter requires rng")
        # Multiplicative log-normal noise with stable unit-max normalization.
        log_int = np.log(out_int.astype(np.float64)) + rng.normal(0.0, int_jitter_sigma, size=len(out_int))
        out_int = np.exp(log_int - log_int.max())

    order = np.argsort(out_mz)
    return out_mz[order], out_int[order].astype(np.float16)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True, help="Path to MSG-train-only UniMS2 checkpoint (e.g. best_sim.pt)")
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--mols-tsv", type=str, default="", help="Defaults to <workspace>/data_cache/mols_2.5M_datasafe.tsv")
    ap.add_argument("--out-name", type=str, default="self_bootstrapped_250k.pt")
    ap.add_argument("--n-mols", type=int, default=250000, help="0 = use all molecules in shard")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--spectra-per-mol", type=int, default=2)
    ap.add_argument("--chunk-size", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-cuts", type=int, default=0, help="0 = inherit sim_max_cuts from checkpoint cfg")
    ap.add_argument("--max-frags", type=int, default=0, help="0 = inherit sim_max_frags from checkpoint cfg")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--adduct-na-prob", type=float, default=0.0, help="Sodium probability when both precursors are in range")
    ap.add_argument("--noce-prob", type=float, default=0.0, help="Probability of unknown collision energy")
    ap.add_argument("--mz-jitter-ppm", type=float, default=0.0, help="Gaussian fragment m/z noise (ppm standard deviation)")
    ap.add_argument("--int-jitter-sigma", type=float, default=0.0, help="Standard deviation of Gaussian log-intensity noise")
    args = ap.parse_args()
    if not (0.0 <= args.adduct_na_prob <= 1.0 and 0.0 <= args.noce_prob <= 1.0):
        ap.error("Acquisition probabilities must be in [0, 1]")
    if any(not np.isfinite(v) or v < 0.0 for v in (args.mz_jitter_ppm, args.int_jitter_sigma)):
        ap.error("Jitter scales must be finite and nonnegative")

    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ws = Path(args.workspace)
    cache_dir = ws / "data_cache"
    mols_tsv = Path(args.mols_tsv) if args.mols_tsv else (cache_dir / "mols_2.5M_datasafe.tsv")
    holdout_iks = set((cache_dir / "holdout_inchikey14.txt").read_text().splitlines())

    print(f"[Self-Bootstrap] Loading simulator checkpoint: {args.ckpt}")
    model, ck = load_unims2_checkpoint(args.ckpt, device)
    model.eval()
    if args.max_cuts <= 0:
        args.max_cuts = int(getattr(model.cfg, "sim_max_cuts", 2))
    if args.max_frags <= 0:
        args.max_frags = int(getattr(model.cfg, "sim_max_frags", 192))
    print(f"[Self-Bootstrap] Loaded UniMS2 (epoch={ck.get('sim_polish_epoch', ck.get('epoch'))}, use_sim_lora={model.cfg.use_sim_lora}, use_dag_sim={model.cfg.use_dag_sim}, max_cuts={args.max_cuts}, max_frags={args.max_frags})")

    # Read candidate molecules from strictly audited data-safe TSV
    print(f"[Self-Bootstrap] Reading up to {args.n_mols} molecules from {mols_tsv}...")
    rows_raw: List[Tuple[str, str]] = []
    with open(mols_tsv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            ik = (r.get("inchikey14") or "").strip()
            if ik and ik in holdout_iks:
                raise RuntimeError(f"Holdout leak detected in {mols_tsv}: {ik}")
            raw_s = (r.get("smiles") or r.get("safe") or "").strip()
            if raw_s:
                rows_raw.append((raw_s, (r.get("formula") or "").strip()))

    if args.num_shards > 1:
        rows_raw = rows_raw[args.shard_id :: args.num_shards]
        print(f"[Self-Bootstrap] Shard {args.shard_id}/{args.num_shards}: {len(rows_raw):,} molecules.")

    if args.n_mols > 0 and len(rows_raw) > args.n_mols:
        pick_idx = rng.choice(len(rows_raw), size=args.n_mols, replace=False)
        pick_idx.sort()
        rows_sel = [rows_raw[i] for i in pick_idx]
    else:
        rows_sel = rows_raw
    print(f"[Self-Bootstrap] Selected {len(rows_sel)} molecules for {args.spectra_per_mol}x synthesis.")

    # Realistic acquisition condition pools (MassSpecGym [M+H]+ orbitrap + qtof across CEs 15-70 eV)
    # Note: CE_BIN_WIDTH = 2.0 eV -> bins [7, 10, 15, 20, 25, 35] correspond to 14, 20, 30, 40, 50, 70 eV!
    adduct_mh = ADDUCT_TO_ID["[M+H]+"]
    adduct_na = ADDUCT_TO_ID["[M+Na]+"]
    inst_choices = np.array([INSTRUMENT_TO_ID["orbitrap"], INSTRUMENT_TO_ID["qtof"]], dtype=np.int64)
    inst_probs = np.array([0.60, 0.40], dtype=np.float64)
    ce_choices = np.array([7, 10, 15, 20, 25, 35], dtype=np.int64)
    ce_probs = np.array([0.12, 0.22, 0.24, 0.20, 0.14, 0.08], dtype=np.float64)

    out_smiles: List[str] = []
    out_iks: List[str] = []
    out_formulas: List[str] = []
    out_pm: List[float] = []

    spec_mol_idx: List[int] = []
    spec_adduct: List[int] = []
    spec_inst: List[int] = []
    spec_ce: List[int] = []
    spec_prec: List[float] = []
    peak_offsets: List[int] = [0]
    peak_mzs_chunks: List[np.ndarray] = []
    peak_ints_chunks: List[np.ndarray] = []
    total_peaks = 0

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    featurize = partial(_featurize_chunk_item, adduct_na_prob=args.adduct_na_prob)
    with ctx.Pool(processes=args.workers, initializer=_init_worker) as pool:
        for ch_start in range(0, len(rows_sel), args.chunk_size):
            chunk = rows_sel[ch_start : ch_start + args.chunk_size]
            tasks = [(s, fm, args.max_cuts, args.max_frags) for s, fm in chunk]
            items = [x for x in pool.map(featurize, tasks, chunksize=64) if x is not None]
            # Extra defense-in-depth holdout check
            items = [x for x in items if x["inchikey14"] not in holdout_iks]
            if not items:
                continue

            base_mol_idx = len(out_smiles)
            for it in items:
                out_smiles.append(it["smiles"])
                out_iks.append(it["inchikey14"])
                out_formulas.append(it["formula"])
                out_pm.append(it["parent_mass"])

            # Simulate spectra_per_mol diverse conditions per molecule
            for rep in range(args.spectra_per_mol):
                rep_inst = rng.choice(inst_choices, size=len(items), p=inst_probs)
                rep_ce = rng.choice(ce_choices, size=len(items), p=ce_probs)
                if args.noce_prob > 0.0:
                    rep_ce[rng.random(len(items)) < args.noce_prob] = CE_UNK_ID
                rep_ad = np.full(len(items), adduct_mh, dtype=np.int64)
                if args.adduct_na_prob > 0.0:
                    choose_na = rng.random(len(items)) < args.adduct_na_prob
                    for j, it in enumerate(items):
                        if "ion_h" not in it or (choose_na[j] and "ion_na" in it):
                            rep_ad[j] = adduct_na

                for b0 in range(0, len(items), args.batch_size):
                    sub = items[b0 : b0 + args.batch_size]
                    K = len(sub)
                    gb = {k: v.to(device, non_blocking=True) for k, v in collate_mol_graphs([x["graph"] for x in sub]).items()}
                    max_f = max(len(x["frag_depths"]) for x in sub)
                    max_a = gb["atom_mask"].shape[1]

                    f_masks = torch.zeros((K, max_f, max_a), dtype=torch.bool, device=device)
                    f_valid = torch.zeros((K, max_f), dtype=torch.bool, device=device)
                    f_depths = torch.zeros((K, max_f), dtype=torch.long, device=device)
                    f_mn = torch.zeros((K, max_f), dtype=torch.float32, device=device)
                    f_mf = torch.zeros((K, max_f), dtype=torch.float32, device=device)
                    f_af = torch.zeros((K, max_f), dtype=torch.float32, device=device)
                    f_ip = torch.zeros((K, max_f), dtype=torch.float32, device=device)
                    batch_ad = rep_ad[b0 : b0 + K]
                    channels = 2 * N_DH if adduct_na in batch_ad else N_DH
                    feas_t = torch.zeros((K, max_f, channels), dtype=torch.bool, device=device)

                    for i, it in enumerate(sub):
                        fl, al = len(it["frag_depths"]), it["n_atoms"]
                        f_masks[i, :fl, :al] = torch.from_numpy(it["frag_masks"]).to(device)
                        f_valid[i, :fl] = True
                        f_depths[i, :fl] = torch.from_numpy(it["frag_depths"].astype(np.int64)).to(device)
                        pm = float(it["frag_base_masses"][0])
                        f_mn[i, :fl] = torch.from_numpy(it["frag_base_masses"] / 1005.0).to(device)
                        f_mf[i, :fl] = torch.from_numpy(it["frag_base_masses"] / max(pm, 1.0)).to(device)
                        f_af[i, :fl] = torch.from_numpy(it["frag_atom_counts"].astype(np.float32) / max(al, 1)).to(device)
                        f_ip[i, 0] = 1.0
                        feas = it["feas_na" if batch_ad[i] == adduct_na else "feas_h"]
                        feas_t[i, :fl, :feas.shape[1]] = torch.from_numpy(feas).to(device)

                    ad_t = torch.from_numpy(batch_ad).to(device)
                    in_t = torch.from_numpy(rep_inst[b0 : b0 + K]).to(device)
                    ce_t = torch.from_numpy(rep_ce[b0 : b0 + K]).to(device)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        h_a, h_g = model.encode_molecule(**gb, adduct_id=ad_t, inst_id=in_t, ce_bin=ce_t, for_sim=True)
                        pred_int = model.sim_head(
                            h_a, h_g, f_masks, f_valid, f_depths,
                            f_mn, f_mf, f_af, f_ip, ad_t, in_t, ce_t, feas_t,
                            atom_mask=gb["atom_mask"], bond_mat=gb["bond_mat"], atomic_nums=gb["atomic_nums"],
                        )
                    pi_np = pred_int.cpu().numpy()

                    for i, it in enumerate(sub):
                        is_na = batch_ad[i] == adduct_na
                        suffix = "na" if is_na else "h"
                        precursor = it["precursor_mz_na" if is_na else "precursor_mz"]
                        ions = it[f"ion_{suffix}"]
                        fl, nc = ions.shape
                        pmz, pint = _pack_predicted_spectrum(
                            pi_np[i, :fl, :nc], ions, it[f"bins_{suffix}"], it[f"feas_{suffix}"],
                            precursor_mz=precursor, rng=rng, mz_jitter_ppm=args.mz_jitter_ppm,
                            int_jitter_sigma=args.int_jitter_sigma,
                        )
                        if len(pmz) == 0:
                            continue
                        spec_mol_idx.append(base_mol_idx + b0 + i)
                        spec_adduct.append(int(batch_ad[i]))
                        spec_inst.append(int(rep_inst[b0 + i]))
                        spec_ce.append(int(rep_ce[b0 + i]))
                        spec_prec.append(float(precursor))
                        peak_mzs_chunks.append(pmz)
                        peak_ints_chunks.append(pint)
                        total_peaks += len(pmz)
                        peak_offsets.append(total_peaks)

            done = min(ch_start + args.chunk_size, len(rows_sel))
            if done % (args.chunk_size * 5) == 0 or done == len(rows_sel):
                dt = time.perf_counter() - t0
                print(
                    f"  [Self-Bootstrap] {done}/{len(rows_sel)} mols -> {len(spec_mol_idx)} spectra "
                    f"({dt:.1f}s, {len(spec_mol_idx)/max(dt,1e-3):.0f} spec/s, avg_peaks={total_peaks/max(len(spec_mol_idx),1):.1f})",
                    flush=True,
                )

    assert_zero_leakage(set(out_iks), holdout_iks, context="self_bootstrapped_spectra")

    out_path = cache_dir / args.out_name
    payload = {
        "metadata": {
            "source_mols_tsv": str(mols_tsv),
            "simulator_ckpt": str(args.ckpt),
            "simulator_epoch": ck.get("epoch"),
            "simulator_val_cos": ck.get("sim_cos"),
            "n_mols": len(out_smiles),
            "n_spectra": len(spec_mol_idx),
            "avg_peaks": float(total_peaks / max(len(spec_mol_idx), 1)),
            "zero_holdout_leakage_verified": True,
            "elapsed_sec": time.perf_counter() - t0,
        },
        "smiles": out_smiles,
        "inchikey14": out_iks,
        "formulas": out_formulas,
        "parent_masses": np.array(out_pm, dtype=np.float32),
        "mol_idx": np.array(spec_mol_idx, dtype=np.int32),
        "adduct_id": np.array(spec_adduct, dtype=np.int16),
        "inst_id": np.array(spec_inst, dtype=np.int16),
        "ce_bin": np.array(spec_ce, dtype=np.int16),
        "precursor_mz": np.array(spec_prec, dtype=np.float32),
        "peak_offsets": np.array(peak_offsets, dtype=np.int64),
        "peak_mzs": np.concatenate(peak_mzs_chunks, axis=0) if peak_mzs_chunks else np.empty(0, dtype=np.float32),
        "peak_ints": np.concatenate(peak_ints_chunks, axis=0) if peak_ints_chunks else np.empty(0, dtype=np.float16),
    }
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(out_path)
    save_json(payload["metadata"], out_path.with_suffix(".meta.json"))
    print(f"[Self-Bootstrap] Saved {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)!\n{json.dumps(payload['metadata'], indent=2)}")


if __name__ == "__main__":
    main()
