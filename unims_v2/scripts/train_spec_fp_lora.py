"""Symmetric Inverse Route (UniMS 3.0): SpecFPLoRA + Pairwise Subformula-DAG Attention Bias.

Exact mathematical dual of `SimLoRA` on the spectrum side:
  - Preserves 100% BIT-FOR-BIT Retrieval (`for_fp=False`: `peak_emb`, `MaxSim`), Simulation (`sim_head`,
    `SimLoRA`), and AR weights inside ONE unified `UniMS2` checkpoint!
  - Trains ONLY the dedicated Inverse Substructure Composition Route (`SpecFPLoRA` on all 8 layers of
    `spec_encoder` + Pairwise `SubformDAGBias` [j ⊂ i, i ⊂ j, F_i - F_j] + FP bridge head) with
    molecule-balanced DDP sampling, spectral augmentation, and BCE + Soft-Tanimoto + Cosine loss!
  - Supports BOTH Known-Formula (75%, with SubformDAGBias) and Formula-Blind (25%, strictly masked to 0)
    so both Known-F and Unknown-F internal fingerprint Tanimoto improve cleanly!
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
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler, WeightedRandomSampler

from unims_v2.chem import canonical_smiles, formula_to_vector, inchikey14, mol_formula, mol_from_smiles, morgan_fp
from unims_v2.constants import (
    ADDUCT_TO_ID,
    ADDUCT_UNK_ID,
    DEFAULT_DATA_ROOT,
    DEFAULT_WORKSPACE,
    INSTRUMENT_TO_ID,
    INSTRUMENT_UNK_ID,
    MAX_PEAKS,
    N_CE_BINS,
    N_ELEMENTS,
    ce_to_bin,
    normalize_instrument,
)
ID_TO_ADDUCT = {v: k for k, v in ADDUCT_TO_ID.items()}
from unims_v2.data.datasets import augment_spectrum_peaks
from unims_v2.data.manifests import assert_zero_leakage, load_massspecgym_tsv, save_json
from unims_v2.models.ar_decoder import inject_lora_into_trunk
from unims_v2.models.mol_encoder import DualModeLoRALinear
from unims_v2.models.unims import UniMS2, UniMS2Config
from unims_v2.scripts.train_sim_head_polish import DistributedMolBalancedSampler
from unims_v2.spectra import SUBFORMULA_FEAT_DIM, annotate_peaks_subformula, parse_peak_csv, select_and_featurize_peaks


class RealFPSpectrumDataset(Dataset):
    """Fast real-spectrum dataset for SpecFPLoRA (computes subformula & ECFP4 in parallel workers)."""

    def __init__(
        self,
        rows: List[Dict[str, str]],
        augment_spectrum: bool = True,
        compute_subform: bool = True,
        ce_drop_prob: float = 0.15,
        inst_drop_prob: float = 0.10,
    ):
        self.augment_spectrum = augment_spectrum
        self.compute_subform = compute_subform
        self.ce_drop_prob = ce_drop_prob
        self.inst_drop_prob = inst_drop_prob
        self.records: List[Dict[str, object]] = []
        self.smi_cache: Dict[str, Tuple[np.ndarray, np.ndarray, str]] = {}

        for r in rows:
            smi = r["smiles"].strip()
            if smi not in self.smi_cache:
                m = mol_from_smiles(smi)
                if m is None or m.GetNumAtoms() == 0:
                    continue
                ik = inchikey14(m) or ""
                fm = mol_formula(m)
                fv, _ = formula_to_vector(fm)
                fp = morgan_fp(m, n_bits=4096, radius=2, as_numpy=True).astype(np.float32)
                self.smi_cache[smi] = (fv.astype(np.int64), fp, ik)
            fv, _, ik = self.smi_cache[smi]
            mz, it = parse_peak_csv(r["mzs"], r["intensities"])
            if len(mz) == 0:
                continue
            prec = float(r["precursor_mz"])
            ad_str = (r.get("adduct") or "[M+H]+").strip()
            ad_id = ADDUCT_TO_ID.get(ad_str, ADDUCT_UNK_ID)
            inorm = normalize_instrument(r.get("instrument_type"))
            in_id = INSTRUMENT_TO_ID.get(inorm, INSTRUMENT_UNK_ID) if inorm else INSTRUMENT_UNK_ID
            ce_raw = r.get("collision_energy")
            ce_v = float(ce_raw) if (ce_raw is not None and str(ce_raw).strip() not in ("", "nan", "None")) else None
            ce_id = ce_to_bin(ce_v)
            self.records.append({
                "smiles": smi,
                "inchikey14": ik or smi,
                "mzs": mz.astype(np.float32),
                "ints": it.astype(np.float32),
                "prec": prec,
                "adduct_id": ad_id,
                "adduct_str": ad_str,
                "inst_id": in_id,
                "ce_bin": ce_id,
            })

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rec = self.records[idx]
        fv, fp, _ = self.smi_cache[rec["smiles"]]
        mz, it = rec["mzs"], rec["ints"]
        if self.augment_spectrum:
            mz, it = augment_spectrum_peaks(mz, it, float(rec["prec"]))
        pf, pm = select_and_featurize_peaks(mz, it, float(rec["prec"]), max_peaks=MAX_PEAKS)
        sf = annotate_peaks_subformula(pm, fv, adduct=str(rec["adduct_str"])) if self.compute_subform else None
        ce_id = int(rec["ce_bin"])
        in_id = int(rec["inst_id"])
        if self.augment_spectrum:
            if np.random.rand() < self.ce_drop_prob:
                ce_id = ce_to_bin(None)
            if np.random.rand() < self.inst_drop_prob:
                in_id = INSTRUMENT_UNK_ID
        return {
            "peak_feats": pf, "peak_mz": pm, "subform_feats": sf,
            "adduct_id": int(rec["adduct_id"]), "inst_id": in_id, "ce_bin": ce_id,
            "formula_vec": fv, "fp_targets": fp,
        }


class BootstrappedFPSpectrumDataset(Dataset):
    """Zero-leakage self-bootstrapped 3-cut DAG synthetic spectrum dataset for SpecFPLoRA."""

    def __init__(
        self,
        pt_paths: Sequence[str | Path],
        holdout_iks: Set[str],
        augment_spectrum: bool = True,
        compute_subform: bool = True,
        build_pairs: bool = False,
    ):
        self.augment_spectrum = augment_spectrum
        self.compute_subform = compute_subform
        self.smiles: List[str] = []
        self.formulas: List[str] = []
        mi_chunks, ad_chunks, in_chunks, ce_chunks, pr_chunks = [], [], [], [], []
        mz_chunks, int_chunks = [], []
        off_list: List[np.ndarray] = [np.array([0], dtype=np.int64)]
        mol_base = 0
        peak_base = 0
        keys = []

        for pt_path in pt_paths:
            payload = torch.load(pt_path, map_location="cpu", weights_only=False)
            sm = payload["smiles"]
            ik = payload["inchikey14"]
            fm = payload["formulas"]
            assert_zero_leakage(set(ik), holdout_iks, context=f"BootstrappedFPSpectrumDataset({pt_path})")
            if build_pairs:
                if len(ik) != len(sm) or any(not k or len(k) != 14 for k in ik):
                    raise ValueError(f"Missing molecule identity in {pt_path}")
                local = payload["mol_idx"]
                if len(local) and (local.min() < 0 or local.max() >= len(sm)):
                    raise ValueError(f"Out-of-range molecule index in {pt_path}")
                keys.extend(ik)
            self.smiles.extend(sm)
            self.formulas.extend(fm)
            mi_chunks.append(payload["mol_idx"].astype(np.int32) + mol_base)
            ad_chunks.append(payload["adduct_id"])
            in_chunks.append(payload["inst_id"])
            ce_chunks.append(payload["ce_bin"])
            pr_chunks.append(payload["precursor_mz"])
            mz_chunks.append(payload["peak_mzs"])
            int_chunks.append(payload["peak_ints"])
            offs = payload["peak_offsets"].astype(np.int64)
            off_list.append(offs[1:] + peak_base)
            mol_base += len(sm)
            peak_base += len(payload["peak_mzs"])
            del payload

        self.mol_idx = np.concatenate(mi_chunks, axis=0); del mi_chunks
        self.adduct_id = np.concatenate(ad_chunks, axis=0); del ad_chunks
        self.inst_id = np.concatenate(in_chunks, axis=0); del in_chunks
        self.ce_bin = np.concatenate(ce_chunks, axis=0); del ce_chunks
        self.precursor_mz = np.concatenate(pr_chunks, axis=0); del pr_chunks
        self.peak_offsets = np.concatenate(off_list, axis=0); del off_list
        self.peak_mzs = np.concatenate(mz_chunks, axis=0); del mz_chunks
        self.peak_ints = np.concatenate(int_chunks, axis=0); del int_chunks
        if build_pairs:
            # Group by (IK14 -> canonical SMILES on multi-string IK14s): O(N) fast, merges synonyms, never pairs tautomers!
            self.mol_to_spec_idxs = MoleculeViews(keys, self)

    def __len__(self) -> int:
        return len(self.mol_idx)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        mi = int(self.mol_idx[idx])
        smi = self.smiles[mi]
        fm = self.formulas[mi]
        fv, _ = formula_to_vector(fm)
        fp = morgan_fp(smi, n_bits=4096, radius=2, as_numpy=True).astype(np.float32)
        st, ed = int(self.peak_offsets[idx]), int(self.peak_offsets[idx + 1])
        mz = self.peak_mzs[st:ed].astype(np.float32)
        it = self.peak_ints[st:ed].astype(np.float32)
        prec = float(self.precursor_mz[idx])
        if self.augment_spectrum:
            mz, it = augment_spectrum_peaks(mz, it, prec)
        pf, pm = select_and_featurize_peaks(mz, it, prec, max_peaks=MAX_PEAKS)
        ad_id = int(self.adduct_id[idx])
        ad_str = ID_TO_ADDUCT.get(ad_id, "[M+H]+")
        sf = annotate_peaks_subformula(pm, fv, adduct=ad_str) if self.compute_subform else None
        ce_id = int(self.ce_bin[idx])
        in_id = int(self.inst_id[idx])
        if self.augment_spectrum:
            if np.random.rand() < 0.15:
                ce_id = ce_to_bin(None)
            if np.random.rand() < 0.10:
                in_id = INSTRUMENT_UNK_ID
        return {
            "peak_feats": pf, "peak_mz": pm, "subform_feats": sf,
            "adduct_id": ad_id, "inst_id": in_id, "ce_bin": ce_id,
            "formula_vec": fv.astype(np.int64), "fp_targets": fp,
        }


SynthFPBank = BootstrappedFPSpectrumDataset


class MoleculeViews:
    """Compact ragged index over canonical-molecule groups with >=2 distinct acquisition conditions.

    Groups by IK14 first, then canonicalizes SMILES ONLY for IK14 buckets with >1 distinct raw SMILES
    string — O(N) instant on 10M molecules, merges non-canonical synonyms, and never pairs tautomers
    that have different 4096-bit Morgan fingerprints!
    """

    def __init__(self, keys, bank):
        if not len(bank):
            raise ValueError("Empty synthetic spectrum bank")
        ik_arr = np.asarray(keys, dtype="S14")
        _, ik_gid = np.unique(ik_arr, return_inverse=True)
        # Check which IK14 buckets have >1 distinct SMILES string (rare: synonyms or tautomers)
        smiles = bank.smiles
        ik_first_smi: Dict[int, str] = {}
        multi_smi_iks: Set[int] = set()
        for i, g in enumerate(ik_gid.tolist()):
            s = smiles[i]
            prev = ik_first_smi.get(g)
            if prev is None:
                ik_first_smi[g] = s
            elif prev != s:
                multi_smi_iks.add(g)
        del ik_first_smi
        if multi_smi_iks:
            next_g = int(ik_gid.max()) + 1
            split_map: Dict[Tuple[int, str], int] = {}
            gid_list = ik_gid.tolist()
            for i, g in enumerate(gid_list):
                if g in multi_smi_iks:
                    cs = canonical_smiles(smiles[i]) or smiles[i]
                    k = (g, cs)
                    ng = split_map.get(k)
                    if ng is None:
                        ng = next_g
                        next_g += 1
                        split_map[k] = ng
                    gid_list[i] = ng
            groups = np.asarray(gid_list, dtype=np.int32)
        else:
            groups = ik_gid.astype(np.int32)
        group = groups[bank.mol_idx]
        self.indices = np.argsort(group, kind="stable").astype(np.int32)
        offsets = np.flatnonzero(np.r_[True, np.diff(group[self.indices]) != 0, True])
        condition = (bank.adduct_id.astype(np.int32) * (INSTRUMENT_UNK_ID + 1)
                     + bank.inst_id) * N_CE_BINS + bank.ce_bin
        self.conditions = condition[self.indices]
        lo = np.minimum.reduceat(self.conditions, offsets[:-1])
        hi = np.maximum.reduceat(self.conditions, offsets[:-1])
        self.starts = offsets[:-1][lo != hi]
        self.ends = offsets[1:][lo != hi]
        if not len(self.starts):
            raise ValueError("No synthetic molecule has two distinct acquisition conditions")

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        return self.indices[self.starts[i]:self.ends[i]]

    def sample(self, rng, count):
        for i in rng.choice(len(self), count, replace=count > len(self)):
            rows = self[i]
            cond = self.conditions[self.starts[i]:self.ends[i]]
            first = rng.integers(len(rows))
            yield int(rows[first])
            yield int(rng.choice(rows[cond != cond[first]]))


class PairedBatchSampler:
    """Adjacent pairs first, independent random spectra in any remaining slots."""

    def __init__(self, bank, batch_size, paired_view_frac, seed, rank=0, world=1):
        self.bank = bank
        self.batch_size = batch_size
        self.num_pairs = min(batch_size // 2, int(batch_size * paired_view_frac))
        if not self.num_pairs:
            raise ValueError("Increase --batch-size or --paired-view-frac to fit a pair")
        self.rng = np.random.default_rng([seed, rank])
        self.batches = max(1, len(bank) // (batch_size * world))

    def __len__(self):
        return self.batches

    def __iter__(self):
        for _ in range(self.batches):
            indices = list(self.bank.mol_to_spec_idxs.sample(self.rng, self.num_pairs))
            indices.extend(self.rng.integers(len(self.bank), size=self.batch_size - len(indices)).tolist())
            yield indices


def collate_fp_spectra(items: List[Dict[str, object]]) -> Dict[str, torch.Tensor | None]:
    B = len(items)
    max_p = max(x["peak_feats"].shape[0] for x in items)
    pf_dim = items[0]["peak_feats"].shape[1]
    pf = torch.zeros((B, max_p, pf_dim), dtype=torch.float32)
    pmz = torch.zeros((B, max_p), dtype=torch.float32)
    pmask = torch.zeros((B, max_p), dtype=torch.bool)
    has_sf = items[0]["subform_feats"] is not None
    sf = torch.zeros((B, max_p, SUBFORMULA_FEAT_DIM), dtype=torch.float32) if has_sf else None
    for i, x in enumerate(items):
        L = x["peak_feats"].shape[0]
        pf[i, :L] = torch.from_numpy(x["peak_feats"])
        pmz[i, :L] = torch.from_numpy(x["peak_mz"])
        pmask[i, :L] = True
        if sf is not None and x["subform_feats"] is not None:
            sf[i, :L] = torch.from_numpy(x["subform_feats"])
    return {
        "peak_feats": pf,
        "peak_mz": pmz,
        "peak_mask": pmask,
        "subform_feats": sf,
        "adduct_id": torch.tensor([x["adduct_id"] for x in items], dtype=torch.long),
        "inst_id": torch.tensor([x["inst_id"] for x in items], dtype=torch.long),
        "ce_bin": torch.tensor([x["ce_bin"] for x in items], dtype=torch.long),
        "formula_vec": torch.from_numpy(np.stack([x["formula_vec"] for x in items], axis=0)),
        "fp_targets": torch.from_numpy(np.stack([x["fp_targets"] for x in items], axis=0)),
    }


def remap_state_dict_for_spec_fp_lora(
    raw_sd: Dict[str, torch.Tensor], cur_sd: Dict[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    """Load non-SpecFPLoRA checkpoints cleanly into DualModeLoRALinear-wrapped `spec_encoder.blocks`."""
    out: Dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k in cur_sd and cur_sd[k].shape == v.shape:
            out[k] = v
        elif k.startswith("spec_encoder.blocks.") and k.endswith(".weight"):
            cand = k[:-len(".weight")] + ".base.weight"
            if cand in cur_sd and cur_sd[cand].shape == v.shape:
                out[cand] = v
    return out


def load_spec_fp_weights(model, ck, *, strict_warm_start=False):
    raw = {(k[7:] if k.startswith("module.") else k): v for k, v in ck["model"].items()}
    current = model.state_dict()
    mapped = remap_state_dict_for_spec_fp_lora(raw, current)
    loaded = len(mapped)
    missing = current.keys() - mapped.keys()
    if strict_warm_start:
        # Only a wholly new component may be absent. Never silently reset a
        # partially present adapter, including a rank/shape mismatch.
        new = set()
        if not ck["cfg"].get("use_spec_fp_lora"):
            new.update(k for k in current if k.startswith("spec_encoder.subform_dag_bias.")
                       or (k.startswith("spec_encoder.blocks.") and ".lora_" in k))
        if not ck["cfg"].get("use_deep_fp_sup"):
            new.update(k for k in current if k.startswith(("spec_encoder.aux_fp_heads.", "spec_encoder.deep_fp_skip.")))
        if not ck["cfg"].get("separate_fp_bridge"):
            new.update(k for k in current if k.startswith("spec_encoder.fp_bridge."))
        if missing != new or len(mapped) != len(ck["model"]):
            raise RuntimeError(f"Incompatible SpecFPLoRA checkpoint: {sorted(missing ^ new)[:6]}, "
                               f"mapped {len(mapped)}/{len(ck['model'])} source tensors")
    else:
        bad = [k for k in missing if not (".lora_" in k or "subform_dag_bias." in k)]
        if bad:
            raise RuntimeError(f"SpecFPLoRA base remap missed {len(bad)} unexpected keys: {bad[:6]}")
    if model.cfg.separate_fp_bridge and not ck["cfg"].get("separate_fp_bridge"):
        for k in model.spec_encoder.fp_bridge.state_dict():
            mapped["spec_encoder.fp_bridge." + k] = mapped["spec_encoder." + k]
    model.load_state_dict(mapped, strict=False)
    return loaded


def _init_dist() -> Tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45))
        return rank, world, local_rank, torch.device(f"cuda:{local_rank}")
    return 0, 1, 0, torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluate_fp_bridge(
    model: UniMS2,
    rows: List[Dict[str, str]],
    device: torch.device,
    known_formula: bool = True,
    batch_size: int = 64,
    fixed_thr: float | None = None,
) -> Dict[str, float]:
    """Evaluate exact 4096-bit ECFP4 Cosine & Tanimoto across thresholds on `rows` (for_fp=True)."""
    model.eval()
    use_amp = (device.type == "cuda")
    thrs = (0.18, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
    tani_by_thr = {t: [] for t in thrs}
    cos_list: List[float] = []

    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        pfs, pms, ads, ins, ces, fvecs, fps, sfs = [], [], [], [], [], [], [], []
        for r in chunk:
            m = mol_from_smiles(r["smiles"].strip())
            if m is None:
                continue
            mz, it = parse_peak_csv(r["mzs"], r["intensities"])
            prec = float(r["precursor_mz"])
            pf_np, pm_np = select_and_featurize_peaks(mz, it, prec)
            ad_str = (r.get("adduct") or "[M+H]+").strip()
            ad_id = ADDUCT_TO_ID.get(ad_str, ADDUCT_UNK_ID)
            inorm = normalize_instrument(r.get("instrument_type"))
            in_id = INSTRUMENT_TO_ID.get(inorm, INSTRUMENT_UNK_ID) if inorm else INSTRUMENT_UNK_ID
            ce_raw = r.get("collision_energy")
            ce_v = float(ce_raw) if (ce_raw is not None and str(ce_raw).strip() not in ("", "nan", "None")) else None
            ce_id = ce_to_bin(ce_v)
            if known_formula:
                fv_np, _ = formula_to_vector(mol_formula(m))
                sf_np = annotate_peaks_subformula(pm_np, fv_np, adduct=ad_str)
            else:
                fv_np = np.zeros(N_ELEMENTS, dtype=np.int64)
                sf_np = None
            pfs.append(pf_np)
            pms.append(pm_np)
            ads.append(ad_id)
            ins.append(in_id)
            ces.append(ce_id)
            fvecs.append(fv_np)
            fps.append(morgan_fp(m, n_bits=4096, radius=2, as_numpy=True).astype(np.float32))
            sfs.append(sf_np)

        if not pfs:
            continue
        B = len(pfs)
        max_p = max(len(x) for x in pms)
        pf_b = torch.zeros((B, max_p, pfs[0].shape[-1]), dtype=torch.float32, device=device)
        pm_b = torch.zeros((B, max_p), dtype=torch.float32, device=device)
        pk_m = torch.zeros((B, max_p), dtype=torch.bool, device=device)
        sf_b = torch.zeros((B, max_p, sfs[0].shape[-1]), dtype=torch.float32, device=device) if known_formula else None
        for i in range(B):
            L = len(pms[i])
            pf_b[i, :L] = torch.from_numpy(pfs[i])
            pm_b[i, :L] = torch.from_numpy(pms[i])
            pk_m[i, :L] = True
            if sf_b is not None and sfs[i] is not None:
                sf_b[i, :L] = torch.from_numpy(sfs[i])
        ad_b = torch.tensor(ads, dtype=torch.long, device=device)
        in_b = torch.tensor(ins, dtype=torch.long, device=device)
        ce_b = torch.tensor(ces, dtype=torch.long, device=device)
        fv_b = torch.from_numpy(np.stack(fvecs, axis=0)).to(device)
        hf_b = torch.full((B,), bool(known_formula), dtype=torch.bool, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            so = model.encode_spectrum(
                pf_b, pm_b, pk_m, ad_b, in_b, ce_b,
                formula_vec=(fv_b if known_formula else None),
                has_formula=hf_b,
                subform_feats=sf_b,
                for_fp=True,
            )
            p = torch.sigmoid(so["fp_logits"].float()).cpu().numpy()

        y = np.stack(fps, axis=0)
        dots = (p * y).sum(axis=-1)
        norms = np.linalg.norm(p, axis=-1) * np.linalg.norm(y, axis=-1) + 1e-8
        cos_list.extend((dots / norms).tolist())
        yb = y > 0.5
        for t in thrs:
            pb = p >= t
            inter = np.logical_and(pb, yb).sum(axis=-1)
            union = np.maximum(np.logical_or(pb, yb).sum(axis=-1), 1)
            tani_by_thr[t].extend((inter / union).tolist())

    out: Dict[str, float] = {"n_spectra": float(len(cos_list)), "fp_cosine": float(np.mean(cos_list)) if cos_list else 0.0}
    if fixed_thr is not None:
        pb = None
        # Compute exact Tanimoto at the strictly frozen validation threshold
        fixed_list = tani_by_thr.get(fixed_thr)
        if fixed_list is None:
            # Nearest threshold fallback (or exact sweep only on debug)
            fixed_thr = min(thrs, key=lambda x: abs(x - fixed_thr))
            fixed_list = tani_by_thr[fixed_thr]
        out["fp_frozen_thr"] = float(fixed_thr)
        out["fp_tanimoto_at_frozen_thr"] = float(np.mean(fixed_list)) if fixed_list else 0.0
    best_t, best_v = 0.30, 0.0
    for t in thrs:
        v = float(np.mean(tani_by_thr[t])) if tani_by_thr[t] else 0.0
        out[f"fp_tani@{t:.2f}"] = v
        if v > best_v:
            best_v, best_t = v, t
    if fixed_thr is None:
        out["fp_best_tanimoto"] = best_v
        out["fp_best_thr"] = best_t
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=str, required=True)
    ap.add_argument("--run-name", type=str, default="unims3_spec_fp_lora_dag")
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--extra-train-tsv", nargs="*", default=[], help="Optional zero-leakage extra real train TSVs (e.g. gnps_hires_datasafe.tsv)")
    ap.add_argument("--bootstrapped-pt", nargs="*", default=[], help="Optional zero-leakage 3-cut DAG bootstrapped .pt shards")
    ap.add_argument("--synth-batches-per-real", type=int, default=2, help="Number of synth batches accumulated per real batch when --bootstrapped-pt is set")
    ap.add_argument("--real-loss-weight", type=float, default=0.5, help="Fraction of gradient weight on real batch vs synth batches (e.g. 0.05 for MIST-style ~19:1 synth:real!)")
    ap.add_argument("--total-steps", type=int, default=0, help="If >0, run step-based training instead of --epochs")
    ap.add_argument("--eval-every-steps", type=int, default=1000)
    ap.add_argument("--lora-rank", type=int)
    ap.add_argument("--lora-alpha", type=float)
    ap.add_argument("--use-deep-fp-sup", action="store_true")
    ap.add_argument("--aux-fp-weight", type=float, default=0.30, help="Weight per intermediate FP head")
    ap.add_argument("--consistency-weight", type=float, default=0.0)
    ap.add_argument("--paired-view-frac", type=float, default=0.50,
                    help="Fraction of synthetic slots reserved for second views (saturates at 0.5 for B//2 pairs)")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--head-lr", type=float, default=1.5e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-2)
    ap.add_argument("--bce-weight", type=float, default=40.0)
    ap.add_argument("--tani-weight", type=float, default=4.0)
    ap.add_argument("--cos-weight", type=float, default=2.0)
    ap.add_argument("--known-formula-prob", type=float, default=0.75)
    ap.add_argument("--mol-balanced", action="store_true")
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--eval-on-confirm", action="store_true", help="Select best.pt on full val_confirm_3k (3,016 spectra w/ H/Na/CE stratification) instead of 84-mol val_debug_500")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if any(not math.isfinite(w) or w < 0 for w in (args.consistency_weight, args.aux_fp_weight)):
        ap.error("Loss weights must be finite and nonnegative")
    if not 0 <= args.paired_view_frac <= 1:
        ap.error("--paired-view-frac must be in [0, 1]")
    if args.consistency_weight > 0 and args.paired_view_frac == 0:
        ap.error("--consistency-weight > 0 requires --paired-view-frac > 0")
    paired = args.consistency_weight > 0 and args.paired_view_frac > 0
    if paired and (not args.bootstrapped_pt or args.synth_batches_per_real < 1):
        ap.error("Paired consistency requires synthetic batches from --bootstrapped-pt")

    rank, world, local_rank, device = _init_dist()
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    use_amp = (device.type == "cuda")

    ws = Path(args.workspace)
    cache_dir = ws / "data_cache"
    run_dir = ws / "runs" / args.run_name
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    rows = load_massspecgym_tsv(Path(args.data_root) / "msgym/MassSpecGym1.5.tsv")
    train_rows = [r for r in rows if r["fold"].strip() == "train"]
    val_rows = [r for r in rows if r["fold"].strip() == "val"]
    holdout_iks = set((cache_dir / "holdout_inchikey14.txt").read_text().splitlines())
    for etsv in (args.extra_train_tsv or []):
        if etsv:
            erows = []
            e_iks: Set[str] = set()
            for r in load_massspecgym_tsv(Path(etsv)):
                if (r.get("fold") or "").strip() != "train":
                    continue
                ik_c = inchikey14((r.get("smiles") or "").strip())
                if not ik_c:
                    continue
                e_iks.add(ik_c)
                erows.append(r)
            assert_zero_leakage(e_iks, holdout_iks, context=f"train_spec_fp_lora.extra_train_tsv({etsv})")
            train_rows.extend(erows)
            if rank == 0:
                print(f"[SpecFPLoRA] Appended {len(erows):,} zero-leakage extra real spectra ({len(e_iks):,} uniq IKs) from {etsv}", flush=True)
    panels = json.loads((cache_dir / "val_panels.json").read_text())
    val_debug = [r for r in val_rows if r["identifier"].strip() in set(panels["val_debug_500"])]
    val_confirm = [r for r in val_rows if r["identifier"].strip() in set(panels["val_confirm_3k"])]

    ck = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    compute_sf = (args.known_formula_prob > 0.0)
    t_ds = time.perf_counter()
    train_ds = RealFPSpectrumDataset(train_rows, augment_spectrum=True, compute_subform=compute_sf)
    if rank == 0:
        print(f"[SpecFPLoRA] Built RealFPSpectrumDataset ({len(train_ds):,} spectra across {len(train_ds.smi_cache):,} unique real SMILES) in {time.perf_counter()-t_ds:.1f}s.", flush=True)
    ik_cnt = Counter(r["inchikey14"] for r in train_ds.records)
    mol_w = [1.0 / math.sqrt(ik_cnt[r["inchikey14"]]) for r in train_ds.records]
    if world > 1:
        sampler = (
            DistributedMolBalancedSampler(mol_w, num_replicas=world, rank=rank, seed=args.seed)
            if args.mol_balanced
            else DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed)
        )
    else:
        sampler = WeightedRandomSampler(mol_w, num_samples=len(train_ds), replacement=True) if args.mol_balanced else None

    loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler, shuffle=(sampler is None),
        num_workers=args.workers, pin_memory=use_amp, drop_last=True, persistent_workers=(args.workers > 0),
        collate_fn=collate_fp_spectra,
    )

    synth_loader = None
    synth_sampler = None
    if args.bootstrapped_pt:
        synth_ds = SynthFPBank(args.bootstrapped_pt, holdout_iks=holdout_iks, augment_spectrum=True,
                               compute_subform=compute_sf, build_pairs=paired)
        if rank == 0:
            print(f"[SpecFPLoRA] Loaded BootstrappedFPSpectrumDataset ({len(synth_ds):,} 3-cut DAG spectra across {len(synth_ds.smiles):,} zero-leakage mols)!", flush=True)
        if paired:
            synth_sampler = PairedBatchSampler(synth_ds, args.batch_size, args.paired_view_frac, args.seed, rank, world)
            sampling = dict(batch_sampler=synth_sampler)
        else:
            synth_sampler = DistributedSampler(synth_ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed) if world > 1 else None
            sampling = dict(batch_size=args.batch_size, sampler=synth_sampler, shuffle=(synth_sampler is None), drop_last=True)
        synth_loader = DataLoader(
            synth_ds, **sampling,
            num_workers=args.workers, pin_memory=use_amp, persistent_workers=(args.workers > 0),
            collate_fn=collate_fp_spectra,
        )

    cfg_d = dict(ck["cfg"])
    if not cfg_d.get("use_subform", False):
        raise ValueError("train_spec_fp_lora requires a base checkpoint with use_subform=True so retrieval invariance holds!")
    cfg_d["use_deep_fp_sup"] = args.use_deep_fp_sup or cfg_d.get("use_deep_fp_sup", False)
    strict_warm = cfg_d["use_deep_fp_sup"] or paired or cfg_d.get("separate_fp_bridge", False)
    cfg_d["separate_fp_bridge"] = strict_warm
    inherit = bool(cfg_d.get("use_spec_fp_lora", False))
    cfg_d["use_spec_fp_lora"] = True
    for field, arg, default in (("spec_fp_lora_rank", args.lora_rank, 32), ("spec_fp_lora_alpha", args.lora_alpha, 64.0)):
        previous = cfg_d.get(field, default) if inherit else default
        if inherit and strict_warm and arg is not None and arg != previous:
            raise ValueError(f"Warm-start requires checkpoint {field}={previous}")
        cfg_d[field] = previous if arg is None else arg
    cfg = UniMS2Config(**cfg_d)
    model = UniMS2(cfg).to(device)
    if ck.get("decoder") == "ar_lora":
        inject_lora_into_trunk(
            model.trunk,
            rank=int(ck.get("lora_rank", 32)),
            alpha=float(ck.get("lora_alpha", 64.0)),
            dropout=0.0,
            adapt_self_attn=True,
            adapt_cross_attn=True,
            train_peak_branch=bool(cfg.use_live_peaks),
        )
        model = model.to(device)

    loaded = load_spec_fp_weights(model, ck, strict_warm_start=strict_warm)

    # Freeze EVERYTHING except SpecFPLoRA + SubformDAGBias + FP bridge head!
    # Retrieval (`for_fp=False` peak_emb), Simulation, and AR remain 100% bit-for-bit preserved!
    for p in model.parameters():
        p.requires_grad_(False)

    lora_dag_params = []
    for mod in model.spec_encoder.blocks.modules():
        if isinstance(mod, DualModeLoRALinear):
            mod.lora_a.requires_grad_(True)
            mod.lora_b.requires_grad_(True)
            lora_dag_params.extend([mod.lora_a, mod.lora_b])
    assert model.spec_encoder.subform_dag_bias is not None
    for p in model.spec_encoder.subform_dag_bias.parameters():
        p.requires_grad_(True)
        lora_dag_params.append(p)

    fp_head_params = []
    bridge = model.spec_encoder.fp_bridge if cfg.separate_fp_bridge else model.spec_encoder
    heads = [bridge.fp_att_queries, bridge.fp_fuse, bridge.fp_res, bridge.fp_head, bridge.form_out_proj]
    if cfg.use_deep_fp_sup:
        heads.extend([model.spec_encoder.aux_fp_heads, model.spec_encoder.deep_fp_skip])
    for mod in heads:
        for p in mod.parameters():
            p.requires_grad_(True)
            fp_head_params.append(p)

    train_params = lora_dag_params + fp_head_params
    if rank == 0:
        print(
            f"[SpecFPLoRA] Loaded {loaded}/{len(model.state_dict())} tensors from {args.base_ckpt} | "
            f"trainable lora+dag={sum(p.numel() for p in lora_dag_params)/1e6:.2f}M "
            f"+ fp_head={sum(p.numel() for p in fp_head_params)/1e6:.2f}M",
            flush=True,
        )

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=(args.known_formula_prob <= 0.0)) if world > 1 else model

    opt = torch.optim.AdamW(
        [
            {"params": lora_dag_params, "lr": args.lr},
            {"params": fp_head_params, "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay, betas=(0.9, 0.98),
    )
    total_steps = args.total_steps if args.total_steps > 0 else (args.epochs * len(loader))
    warmup = min(400, max(50, total_steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / max(warmup, 1) if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(total_steps - warmup, 1))),
    )

    def _inf(ldr, smp):
        if not len(ldr):
            raise ValueError("No complete batches available, reduce --batch-size or supply more spectra")
        ep = 0
        while True:
            ep += 1
            if smp is not None and hasattr(smp, "set_epoch"):
                smp.set_epoch(ep)
            for item in ldr:
                yield item

    def _fwd_fp(batch: Dict[str, torch.Tensor | None], num_pairs=0):
        pf = batch["peak_feats"].to(device, non_blocking=True)
        pmz = batch["peak_mz"].to(device, non_blocking=True)
        pmask = batch["peak_mask"].to(device, non_blocking=True)
        ad = batch["adduct_id"].to(device, non_blocking=True)
        inst = batch["inst_id"].to(device, non_blocking=True)
        ce = batch["ce_bin"].to(device, non_blocking=True)
        fvec = batch["formula_vec"].to(device, non_blocking=True)
        fpt = batch["fp_targets"].to(device, non_blocking=True)
        sf = batch["subform_feats"].to(device, non_blocking=True) if batch["subform_feats"] is not None else None
        B = len(ad)
        hf = (torch.rand(B, device=device) < args.known_formula_prob)
        if args.known_formula_prob > 0.0 and not hf.any():
            hf[0] = True
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return ddp_model(
                mode="fp_only",
                peak_feats=pf, peak_mz=pmz, peak_mask=pmask,
                adduct_id=ad, inst_id=inst, ce_bin=ce,
                formula_vec=fvec, has_formula=hf, subform_feats=sf,
                fp_targets=fpt,
                bce_weight=args.bce_weight, tani_weight=args.tani_weight, cos_weight=args.cos_weight,
                aux_fp_weight=args.aux_fp_weight, consistency_weight=args.consistency_weight, num_pairs=num_pairs,
            )

    def _set_train_modes() -> None:
        ddp_model.eval()
        if cfg.use_deep_fp_sup:
            # Enable auxiliary outputs without recursively enabling frozen block dropout.
            raw_m.spec_encoder.training = True
            raw_m.spec_encoder.aux_fp_heads.train()
            raw_m.spec_encoder.deep_fp_skip.train()
        for mod in raw_m.spec_encoder.blocks.modules():
            if isinstance(mod, DualModeLoRALinear):
                mod.drop.train()
        bridge.fp_fuse.train()
        bridge.fp_res.train()

    def _eval_and_save(tag: str, step_val: int) -> None:
        nonlocal best_sc
        eval_rows = val_confirm if args.eval_on_confirm else val_debug
        ev_tag = "confirm_3k" if args.eval_on_confirm else "debug_500"
        ev_k = evaluate_fp_bridge(ema_model, eval_rows, device, known_formula=True)
        ev_u = evaluate_fp_bridge(ema_model, eval_rows, device, known_formula=False)
        extra_str = ""
        if args.eval_on_confirm:
            na_rows = [r for r in eval_rows if (r.get("adduct") or "").strip() == "[M+Na]+"]
            noce_rows = [r for r in eval_rows if str(r.get("collision_energy") or "").strip() in ("", "nan", "None")]
            if na_rows:
                ev_na = evaluate_fp_bridge(ema_model, na_rows, device, known_formula=True, fixed_thr=ev_k["fp_best_thr"])
                extra_str += f" | [M+Na]+({len(na_rows)}) Tani={ev_na['fp_tanimoto_at_frozen_thr']:.4f}"
            if noce_rows:
                ev_nc = evaluate_fp_bridge(ema_model, noce_rows, device, known_formula=True, fixed_thr=ev_k["fp_best_thr"])
                extra_str += f" | noCE({len(noce_rows)}) Tani={ev_nc['fp_tanimoto_at_frozen_thr']:.4f}"
        print(
            f"  [VAL {ev_tag} FP @ {tag}] KNOWN_F Cos={ev_k['fp_cosine']:.4f} Tani={ev_k['fp_best_tanimoto']:.4f}@{ev_k['fp_best_thr']:.2f} | "
            f"UNK_F Cos={ev_u['fp_cosine']:.4f} Tani={ev_u['fp_best_tanimoto']:.4f}@{ev_u['fp_best_thr']:.2f}{extra_str}",
            flush=True,
        )
        payload = dict(ck)
        payload["cfg"] = cfg.__dict__
        payload["model"] = ema_model.state_dict()
        payload["spec_fp_lora_step"] = step_val
        torch.save(payload, run_dir / "latest_ema.pt")
        sc = 0.7 * float(ev_k["fp_best_tanimoto"]) + 0.3 * float(ev_u["fp_best_tanimoto"])
        if sc > best_sc:
            best_sc = sc
            torch.save(payload, run_dir / "best.pt")

    best_sc = -1.0
    raw_m = ddp_model.module if world > 1 else ddp_model
    real_it = _inf(loader, sampler)
    synth_it = _inf(synth_loader, synth_sampler) if synth_loader is not None else None
    n_sb = int(args.synth_batches_per_real) if synth_it is not None else 0
    eval_interval = args.eval_every_steps if args.total_steps > 0 else max(1, args.eval_every * len(loader))

    t0 = time.perf_counter()
    r_tr, r_loss, s_tr, s_loss = [], [], [], []
    aux_losses, cons_losses = [], []
    _set_train_modes()
    for step in range(1, total_steps + 1):
        opt.zero_grad(set_to_none=True)
        w_real = float(args.real_loss_weight) if n_sb > 0 else 1.0
        w_synth = (1.0 - w_real) / float(max(n_sb, 1)) if n_sb > 0 else 0.0
        sync_r = ddp_model.no_sync() if (world > 1 and n_sb > 0) else contextlib.nullcontext()
        with sync_r:
            loss_r, st_r = _fwd_fp(next(real_it))
            (loss_r * w_real).backward()
        r_tr.append(st_r["fp_tani_tr"])
        r_loss.append(st_r["fp_loss"])
        if cfg.use_deep_fp_sup:
            aux_losses.append(st_r["aux_loss"])

        for si in range(n_sb):
            sync_s = ddp_model.no_sync() if (world > 1 and si < n_sb - 1) else contextlib.nullcontext()
            with sync_s:
                loss_s, st_s = _fwd_fp(next(synth_it), synth_sampler.num_pairs if paired else 0)
                (loss_s * w_synth).backward()
            s_tr.append(st_s["fp_tani_tr"])
            s_loss.append(st_s["fp_loss"])
            if cfg.use_deep_fp_sup:
                aux_losses.append(st_s["aux_loss"])
            if paired:
                cons_losses.append(st_s["cons_loss"])

        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        sched.step()

        ema_d = min(0.996, (1 + step) / (10 + step))
        with torch.no_grad():
            for (_, pe), (_, pm) in zip(
                ema_model.spec_encoder.named_parameters(), raw_m.spec_encoder.named_parameters()
            ):
                if pm.requires_grad:
                    pe.mul_(ema_d).add_(pm, alpha=1.0 - ema_d)

        if rank == 0 and (step % 250 == 0 or step == total_steps):
            s_info = f" | synth_loss={np.mean(s_loss[-250:]):.3f} synth_tani={np.mean(s_tr[-250:]):.4f}" if s_tr else ""
            if aux_losses:
                s_info += f" aux_loss={np.mean(aux_losses[-250:]):.3f}"
            if cons_losses:
                s_info += f" cons_loss={np.mean(cons_losses[-250:]):.6g}"
            print(
                f"[SpecFPLoRA Step {step:05d}/{total_steps} ({time.perf_counter()-t0:.0f}s)] "
                f"real_loss={np.mean(r_loss[-250:]):.3f} real_tani={np.mean(r_tr[-250:]):.4f}{s_info} lr={sched.get_last_lr()[0]:.2e}",
                flush=True,
            )

        if rank == 0 and (step % eval_interval == 0 or step == total_steps):
            _eval_and_save(f"step {step}", step)
            _set_train_modes()

    if rank == 0:
        best_ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        ema_model.load_state_dict(best_ck["model"], strict=True)
        # Freeze thresholds strictly on val_debug_500 BEFORE scoring held-out val_confirm_3k!
        dbg_k = evaluate_fp_bridge(ema_model, val_debug, device, known_formula=True)
        dbg_u = evaluate_fp_bridge(ema_model, val_debug, device, known_formula=False)
        ev3_k = evaluate_fp_bridge(ema_model, val_confirm, device, known_formula=True, fixed_thr=dbg_k["fp_best_thr"])
        ev3_u = evaluate_fp_bridge(ema_model, val_confirm, device, known_formula=False, fixed_thr=dbg_u["fp_best_thr"])
        out = {
            "val_debug_500_known_f": dbg_k,
            "val_debug_500_unk_f": dbg_u,
            "val_confirm_3k_known_f": ev3_k,
            "val_confirm_3k_unk_f": ev3_u,
        }
        print("[VAL confirm_3k SpecFPLoRA (frozen debug thresholds)]", json.dumps(out, indent=2), flush=True)
        save_json(out, run_dir / "eval_confirm_3k_fp.json")

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
