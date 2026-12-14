"""Controlled Spectral DPO Post-Training (Self-Verifying DPO vs Online Hard-Isomer DPO).

Direct apples-to-apples comparison against Spectral GRPO (`train_ar_grpo.py`) starting from the
same unified checkpoint (`unims3_sim_lora_dag3/best.pt`), supporting TWO clean scientific modes:

  1. `--mode selfver` (Pure Self-Verifying Best-vs-Worst Spectral DPO, ZERO GT SMILES):
     - Samples G=16 on-policy formula-exact rollouts (`top_p=1.0`, exact feasibility masks).
     - Scores rollouts strictly with UniMS's frozen internal bidirectional verifier
       (`RDKit valid + formula + Peak<->Atom MaxSim + DAG-3 Sim Cosine + FP Posterior`).
     - Forms up to 2 preference pairs per spectrum:
         (a) Best valid formula-exact rollout vs lowest-reward rollout (validity + formula + coarse alignment),
         (b) Best valid formula-exact rollout vs lowest-reward distinct valid isomer (fine isomer contrast).

  2. `--mode hard_isomer` (Online Hard-Negative Isomer DPO + Clean 5.68M Self-Bootstrapped Mix):
     - Draws queries from MassSpecGym train (1 - synth_prob) + clean 5.68M self-bootstrapped spectra
       (synth_prob, strictly zero val/test IK14 overlap) to prevent 20k-molecule memorization.
     - Mines the HARDEST on-policy wrong constitutional isomer (`IK14(y-) != IK14(m*)` with HIGHEST
       internal verifier score among valid formula-exact rollouts — the exact false-positive lookalike
       that fools our unified verifier at test time!) and contrasts `y+ = canonical SMILES(m*)` vs `y-`.

Objective (Length-Normalized DPO + RPO-NLL anchor on y+ + exact categorical forward KL on feasible support):
    Delta(y) = (1 / |y|) * sum_t (log pi_theta(y_t | y_<t) - log pi_ref(y_t | y_<t))
    L = -log sigmoid(beta_dpo * (Delta(y+) - Delta(y-)) - gamma_margin)
        + alpha_nll * (-avg_logp_theta(y+))
        + beta_kl   * KL_feasible(pi_theta || pi_ref)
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
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import Descriptors
from torch.nn.parallel import DistributedDataParallel as DDP

from unims_v2.chem import formula_to_vector, inchikey14, mol_formula, mol_from_smiles
from unims_v2.constants import (
    ADDUCT_CHARGE,
    ADDUCT_MASS_SHIFT,
    ADDUCTS,
    ADDUCT_TO_ID,
    ADDUCT_UNK_ID,
    CE_UNK_ID,
    DEFAULT_DATA_ROOT,
    DEFAULT_WORKSPACE,
    ELEMENT_TO_ID,
    INSTRUMENT_UNK_ID,
    N_ELEMENTS,
)
from unims_v2.data.datasets import augment_spectrum_peaks
from unims_v2.data.manifests import assert_zero_leakage, load_massspecgym_tsv, save_json
from unims_v2.models.ar_decoder import compute_vocab_paren_tables, compute_vocab_ring_tables
from unims_v2.models.mdlm import extract_active_fp_tokens
from unims_v2.models.mol_encoder import SharedChemTrunk
from unims_v2.models.unims import UniMS2, load_unims2_checkpoint
from unims_v2.scripts.eval_ar_multiband import _fit_train_active_bit_rule, _stratified_unique_rows
from unims_v2.scripts.train_ar_grpo import _encode_single_query_for_grpo, _score_group_rewards
from unims_v2.scripts.train_ar_lora_adapt import _quick_val_ar
from unims_v2.spectra import annotate_peaks_subformula, select_and_featurize_peaks
from unims_v2.tokenizer import SafeBPETokenizer

ID_TO_ADDUCT: Dict[int, str] = {i: a for i, a in enumerate(ADDUCTS)}


def _init_dist() -> Tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45))
        return rank, world, local_rank, torch.device(f"cuda:{local_rank}")
    return 0, 1, 0, torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CleanSynthSpectrumBank:
    """Memory-compact clean self-bootstrapped spectrum store with strict zero-leakage check."""

    def __init__(self, pt_paths: Sequence[str | Path], holdout_iks: set[str]):
        self.smiles: List[str] = []
        self.formulas: List[str] = []
        self.ik14s: List[str] = []
        mi_chunks, ad_chunks, in_chunks, ce_chunks, pr_chunks = [], [], [], [], []
        mz_chunks, int_chunks = [], []
        off_list: List[np.ndarray] = [np.array([0], dtype=np.int64)]
        mol_base = 0
        peak_base = 0

        for pt_path in pt_paths:
            payload = torch.load(pt_path, map_location="cpu", weights_only=False)
            sm = payload["smiles"]
            ik = payload["inchikey14"]
            fm = payload["formulas"]
            assert_zero_leakage(set(ik), holdout_iks, context=f"CleanSynthSpectrumBank({pt_path})")
            self.smiles.extend(sm)
            self.ik14s.extend(ik)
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

        self.mol_idx = np.concatenate(mi_chunks, axis=0)
        self.adduct_id = np.concatenate(ad_chunks, axis=0)
        self.inst_id = np.concatenate(in_chunks, axis=0)
        self.ce_bin = np.concatenate(ce_chunks, axis=0)
        self.precursor_mz = np.concatenate(pr_chunks, axis=0)
        self.peak_offsets = np.concatenate(off_list, axis=0)
        self.peak_mzs = np.concatenate(mz_chunks, axis=0)
        self.peak_ints = np.concatenate(int_chunks, axis=0)

    def __len__(self) -> int:
        return len(self.mol_idx)

    def encode_query(
        self,
        model: UniMS2,
        idx: int,
        device: torch.device,
        bit_a: float,
        bit_b: float,
        rng: np.random.Generator,
        known_formula: bool = True,
    ) -> Dict[str, object]:
        mi = int(self.mol_idx[idx])
        smi = self.smiles[mi]
        tf_str = self.formulas[mi] if known_formula else ""
        gt_ik = self.ik14s[mi]
        tmol = mol_from_smiles(smi)

        s0 = int(self.peak_offsets[idx])
        s1 = int(self.peak_offsets[idx + 1])
        mz = self.peak_mzs[s0:s1].astype(np.float64)
        it = self.peak_ints[s0:s1].astype(np.float64)
        prec = float(self.precursor_mz[idx])
        if len(mz) > 2:
            mz, it = augment_spectrum_peaks(
                mz, it, prec, drop_prob_range=(0.10, 0.28), int_jitter_sigma=0.30, mz_jitter_da=0.002
            )
        pf_np, pm_np = select_and_featurize_peaks(mz, it, prec)
        pf = torch.from_numpy(pf_np).unsqueeze(0).to(device)
        pm = torch.from_numpy(pm_np).unsqueeze(0).to(device)
        pk_m = torch.ones((1, len(pm_np)), dtype=torch.bool, device=device)

        ad_id = int(self.adduct_id[idx])
        ad_str = ID_TO_ADDUCT.get(ad_id, "[M+H]+")
        in_id = INSTRUMENT_UNK_ID if rng.random() < 0.15 else int(self.inst_id[idx])
        ce_id = CE_UNK_ID if rng.random() < 0.20 else int(self.ce_bin[idx])
        ad_t = torch.tensor([ad_id], device=device)
        in_t = torch.tensor([in_id], device=device)
        ce_t = torch.tensor([ce_id], device=device)

        if known_formula:
            fvec_np, _ = formula_to_vector(tf_str)
        else:
            fvec_np = np.zeros(N_ELEMENTS, dtype=np.int64)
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
                fp_probs = torch.sigmoid(so_fp["fp_logits"][0].float())
            else:
                fp_probs = torch.sigmoid(so["fp_logits"][0].float())
            fp_norm = float(fp_probs.norm().item())

        if known_formula:
            n_heavy = max(4, int(fvec_np.sum() - fvec_np[ELEMENT_TO_ID["H"]]))
            k_star = max(12, min(192, int(round(bit_a * n_heavy + bit_b))))
        else:
            k_star = max(12, min(160, int((fp_probs >= 0.22).sum().item())))

        if bool(rng.random() < 0.65):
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
            "gt_smiles": smi,
            "gt_ik14": gt_ik,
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


class UnlabeledGeMSSpectrumBank:
    """Rank-safe lazy HDF5 sampler for unlabeled experimental MS/MS spectra (GeMS-17.8M).

    Enforces zero holdout precursor-mass overlap by excluding any GeMS spectrum within
    `exclude_mz_da` of any MassSpecGym val/test precursor m/z!
    """

    def __init__(
        self,
        h5_path: str | Path,
        holdout_precursor_mzs: Sequence[float] = (),
        exclude_mz_da: float = 0.005,
        min_quality: float = 0.70,
        max_spectra: int = 500000,
        seed: int = 42,
    ):
        import h5py

        self.h5_path = str(h5_path)
        self._h5 = None
        with h5py.File(self.h5_path, "r") as h:
            p = np.asarray(h["precursor_mz"][:], dtype=np.float64)
            keep = (p >= 50.0) & (p <= 1005.0)
            if min_quality > 0.0 and "quality" in h:
                q = np.asarray(h["quality"][:], dtype=np.float32)
                keep &= (q >= min_quality)
            idx = np.flatnonzero(keep)
            if len(holdout_precursor_mzs) > 0 and exclude_mz_da >= 0.0 and len(idx) > 0:
                hmz = np.asarray(holdout_precursor_mzs, dtype=np.float64)
                hmz = np.sort(hmz[np.isfinite(hmz)])
                if len(hmz) > 0:
                    p_sub = p[idx]
                    pos = np.searchsorted(hmz, p_sub)
                    d_left = np.where(pos > 0, np.abs(p_sub - hmz[np.clip(pos - 1, 0, len(hmz) - 1)]), np.inf)
                    d_right = np.where(pos < len(hmz), np.abs(p_sub - hmz[np.clip(pos, 0, len(hmz) - 1)]), np.inf)
                    idx = idx[np.minimum(d_left, d_right) > float(exclude_mz_da)]
        if max_spectra > 0 and len(idx) > max_spectra:
            r = np.random.default_rng(seed)
            idx = np.sort(r.choice(idx, size=max_spectra, replace=False))
        self.indices = idx.astype(np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def _get_h5(self):
        if self._h5 is None:
            import h5py
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5

    def encode_query(
        self,
        model: UniMS2,
        idx: int,
        device: torch.device,
        rng: np.random.Generator,
    ) -> Dict[str, object]:
        h = self._get_h5()
        for off in range(64):
            ri = int(self.indices[(idx + off * 13) % len(self.indices)])
            mz = np.asarray(h["mz"][ri], dtype=np.float64)
            it = np.asarray(h["intensity"][ri], dtype=np.float64)
            prec = float(h["precursor_mz"][ri])
            if len(mz) >= 3:
                break

        pf_np, pm_np = select_and_featurize_peaks(mz, it, prec)
        pf = torch.from_numpy(pf_np).unsqueeze(0).to(device)
        pm = torch.from_numpy(pm_np).unsqueeze(0).to(device)
        pk_m = torch.ones((1, len(pm_np)), dtype=torch.bool, device=device)

        ad_str = "[M+H]+"
        ad_id = ADDUCT_TO_ID[ad_str]
        in_id = INSTRUMENT_UNK_ID
        ce_id = CE_UNK_ID
        ad_t = torch.tensor([ad_id], device=device)
        in_t = torch.tensor([in_id], device=device)
        ce_t = torch.tensor([ce_id], device=device)

        fvec_np = np.zeros(N_ELEMENTS, dtype=np.int64)
        fvec_t = torch.from_numpy(fvec_np).unsqueeze(0).to(device)
        hf_t = torch.tensor([False], dtype=torch.bool, device=device)

        use_amp = (device.type == "cuda")
        use_fp_lora = bool(getattr(model.cfg, "use_spec_fp_lora", False))
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            so = model.encode_spectrum(pf, pm, pk_m, ad_t, in_t, ce_t, formula_vec=None, has_formula=hf_t, subform_feats=None, for_fp=False)
            z_spec_ret = model.retrieval_head.project_spec(so["peak_emb"], pk_m)[0]
            if use_fp_lora:
                so_fp = model.encode_spectrum(pf, pm, pk_m, ad_t, in_t, ce_t, formula_vec=None, has_formula=hf_t, subform_feats=None, for_fp=True)
                fp_probs = torch.sigmoid(so_fp["fp_logits"][0].float())
            else:
                fp_probs = torch.sigmoid(so["fp_logits"][0].float())
            fp_norm = float(fp_probs.norm().item())

        k_star = max(12, min(160, int((fp_probs >= 0.22).sum().item())))
        if bool(rng.random() < 0.65):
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
            "tmol": None,
            "gt_smiles": "",
            "gt_ik14": "",
            "tf": "",
            "known_formula": False,
            "is_unlabeled_gems": True,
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


def _classify_rollouts(
    decoded: List[str],
    known_formula: bool,
    target_formula: str,
    require_ik: bool = False,
) -> Tuple[List[bool], List[str]]:
    """Return `(is_eligible, ik14_list)` for each rollout in a group."""
    eligible: List[bool] = []
    iks: List[str] = []
    for smi in decoded:
        m = mol_from_smiles(smi)
        if m is None or m.GetNumAtoms() == 0:
            eligible.append(False)
            iks.append("")
            continue
        ik = inchikey14(m)
        if not ik and not require_ik:
            ik = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        iks.append(ik or "")
        if not ik or (known_formula and mol_formula(m) != target_formula):
            eligible.append(False)
        else:
            eligible.append(True)
    return eligible, iks


def select_selfver_pairs(
    rew: np.ndarray,
    eligible: List[bool],
    iks: List[str],
    min_margin: float = 0.08,
    iso_min_margin: float = 0.03,
) -> List[Tuple[int, int, float]]:
    """Select up to 2 clean self-verifying preference pairs `(g_win, g_lose, weight)`.

    Pair 1: best eligible rollout vs lowest-reward rollout with different IK14 (enforces validity/formula + verifier).
    Pair 2: best eligible rollout vs lowest-reward distinct eligible isomer (sharpens isomer preference).
    """
    elig_idxs = [g for g, ok in enumerate(eligible) if ok]
    if not elig_idxs:
        return []
    g_win = max(elig_idxs, key=lambda g: float(rew[g]))
    win_ik = iks[g_win]
    win_r = float(rew[g_win])

    pairs: List[Tuple[int, int, float]] = []
    used_lose_idx: set[int] = set()
    used_lose_iks: set[str] = set()

    # Pair 1: strongest contrast overall (typically invalid / wrong-formula / lowest-verifier)
    other_all = [g for g in range(len(rew)) if g != g_win and (iks[g] == "" or iks[g] != win_ik)]
    if other_all:
        g_l1 = min(other_all, key=lambda g: float(rew[g]))
        if (win_r - float(rew[g_l1])) >= min_margin:
            pairs.append((g_win, g_l1, 1.0))
            used_lose_idx.add(g_l1)
            if iks[g_l1]:
                used_lose_iks.add(iks[g_l1])

    # Pair 2: distinct valid formula-exact isomer contrast (never repeating Pair 1's IK14!)
    other_iso = [
        g for g in elig_idxs
        if g != g_win and g not in used_lose_idx and iks[g] != win_ik and iks[g] not in used_lose_iks
    ]
    if other_iso:
        g_l2 = min(other_iso, key=lambda g: float(rew[g]))
        if (win_r - float(rew[g_l2])) >= iso_min_margin:
            pairs.append((g_win, g_l2, 1.0))

    return pairs


def select_hard_isomer_loser(
    rew: np.ndarray,
    eligible: List[bool],
    iks: List[str],
    gt_ik14: str,
) -> Tuple[Optional[int], bool]:
    """Mine only distinct, valid, formula-exact negatives. Empty groups contribute no pair."""
    if not gt_ik14:
        return None, False
    hard_isos = [g for g, ok in enumerate(eligible) if ok and iks[g] and iks[g] != gt_ik14]
    if hard_isos:
        return max(hard_isos, key=lambda g: float(rew[g])), True
    return None, False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=str, required=True)
    ap.add_argument("--run-name", type=str, default="unims3_ar_dpo_selfver")
    ap.add_argument("--mode", type=str, choices=["selfver", "hard_isomer"], default="selfver")
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--extra-train-tsv", nargs="*", default=[], help="Optional zero-leakage extra real train TSVs (e.g. gnps_hires_datasafe.tsv; 0 GT SMILES read in selfver mode!)")
    ap.add_argument("--unlabeled-gems-h5", type=str, default="", help="Optional unlabeled experimental MS/MS HDF5 (e.g. gemsb_dedup.hdf5) for pure selfver Unknown-F DPO")
    ap.add_argument("--gems-prob", type=float, default=0.0, help="Fraction of queries drawn from unlabeled GeMS HDF5 in selfver mode")
    ap.add_argument("--gems-min-quality", type=float, default=0.70)
    ap.add_argument("--gems-max-spectra", type=int, default=500000)
    ap.add_argument("--gems-exclude-mz-da", type=float, default=0.005, help="Exclude GeMS spectra within this Da of any MassSpecGym val/test precursor_mz")
    ap.add_argument("--bootstrapped-pt", nargs="*", default=[], help="Clean self-bootstrapped .pt shards (for hard_isomer anti-memorization)")
    ap.add_argument("--synth-prob", type=float, default=0.50, help="Fraction of clean synthetic queries in hard_isomer mode")
    ap.add_argument("--ring-track", action="store_true", help="Enable O(1) SMILES ring-closure & bracket tracking mask during rollouts and policy scoring")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--spectra-per-gpu", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=36)
    ap.add_argument("--temperature", type=float, default=0.90)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--beta-dpo", type=float, default=2.0, help="Inverse temperature on length-normalized DPO log-ratio difference")
    ap.add_argument("--gamma-margin", type=float, default=0.0, help="Optional SimPO-style target reward margin")
    ap.add_argument("--alpha-nll", type=float, default=0.10, help="RPO-style NLL anchor weight on y+ (prevents log-prob collapse)")
    ap.add_argument("--beta-kl", type=float, default=0.04, help="Exact categorical forward-KL penalty on feasible support")
    ap.add_argument("--min-margin", type=float, default=0.08)
    ap.add_argument("--dup-decay", type=float, default=0.50)
    ap.add_argument("--unknown-formula-prob", type=float, default=0.15)
    ap.add_argument("--eval-every", type=int, default=100)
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
    holdout_iks = set((cache_dir / "holdout_inchikey14.txt").read_text().splitlines())
    for etsv in (args.extra_train_tsv or []):
        if etsv:
            erows = load_massspecgym_tsv(Path(etsv))
            e_iks: set[str] = set()
            for r in erows:
                ik = (r.get("inchikey") or "").strip()[:14]
                if not ik:
                    ik = inchikey14((r.get("smiles") or "").strip()) or ""
                if not ik:
                    raise RuntimeError(f"train_ar_dpo.extra_train_tsv({etsv}) contains row with missing inchikey and unparseable SMILES!")
                e_iks.add(ik)
            assert_zero_leakage(e_iks, holdout_iks, context=f"train_ar_dpo.extra_train_tsv({etsv})")
            train_rows.extend(erows)
            if rank == 0:
                print(
                    f"[Spectral-DPO] Appended {len(erows):,} zero-leakage extra real spectra ({len(e_iks):,} uniq IKs) from {etsv}",
                    flush=True,
                )

    panels = json.loads((cache_dir / "val_panels.json").read_text())
    val_debug_84 = _stratified_unique_rows(
        [r for r in val_rows if r["identifier"].strip() in set(panels["val_debug_500"])],
        max_queries=84,
    )
    bit_a, bit_b = _fit_train_active_bit_rule([r for r in rows if r["fold"].strip() == "train"])

    gems_bank: Optional[UnlabeledGeMSSpectrumBank] = None
    if args.mode == "selfver" and args.unlabeled_gems_h5 and args.gems_prob > 0.0:
        # Exclude ALL observed val/test precursor m/z PLUS ALL positive-mode adducts of every val/test molecule!
        holdout_mzs: List[float] = []
        seen_hmol: set[str] = set()
        pos_adducts = ("[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M+H-H2O]+", "[M+2H]2+")
        for r in rows:
            if r["fold"].strip() in ("val", "test"):
                try:
                    pmz_v = float(r["precursor_mz"])
                    if math.isfinite(pmz_v):
                        holdout_mzs.append(pmz_v)
                except Exception:
                    pass
                smi_h = (r.get("smiles") or "").strip()
                if smi_h and smi_h not in seen_hmol:
                    seen_hmol.add(smi_h)
                    mh = mol_from_smiles(smi_h)
                    if mh is not None:
                        em = float(Descriptors.ExactMolWt(mh))
                        for ad_k in pos_adducts:
                            z_k = max(abs(ADDUCT_CHARGE.get(ad_k, 1)), 1)
                            holdout_mzs.append((em + ADDUCT_MASS_SHIFT[ad_k]) / float(z_k))
        gems_bank = UnlabeledGeMSSpectrumBank(
            args.unlabeled_gems_h5,
            holdout_precursor_mzs=holdout_mzs,
            exclude_mz_da=args.gems_exclude_mz_da,
            min_quality=args.gems_min_quality,
            max_spectra=args.gems_max_spectra,
            seed=args.seed,
        )
        if rank == 0:
            print(
                f"[Spectral-DPO] Loaded UnlabeledGeMSSpectrumBank: {len(gems_bank):,} mass-disjoint real unlabeled spectra "
                f"(exclude_mz_da={args.gems_exclude_mz_da}, gems_prob={args.gems_prob:.2f})",
                flush=True,
            )

    synth_bank: Optional[CleanSynthSpectrumBank] = None
    if args.mode == "hard_isomer" and args.bootstrapped_pt and args.synth_prob > 0.0:
        synth_bank = CleanSynthSpectrumBank(args.bootstrapped_pt, holdout_iks=holdout_iks)
        if rank == 0:
            print(
                f"[Spectral-DPO] Loaded CleanSynthSpectrumBank: {len(synth_bank):,} spectra across "
                f"{len(synth_bank.smiles):,} zero-overlap mols (synth_prob={args.synth_prob:.2f})",
                flush=True,
            )

    ik_counts = Counter((r.get("inchikey") or "").strip()[:14] or r["smiles"].strip() for r in train_rows)
    probs = np.array(
        [1.0 / math.sqrt(ik_counts[(r.get("inchikey") or "").strip()[:14] or r["smiles"].strip()]) for r in train_rows],
        dtype=np.float64,
    )
    probs /= probs.sum()

    model, ck = load_unims2_checkpoint(args.base_ckpt, device)
    assert model.ar_head is not None, "DPO requires a unified checkpoint with use_ar_decoder=True!"

    if bool(ck["cfg"].get("shared_trunk", False)) or (model.mol_trunk is model.trunk):
        iso_mol = SharedChemTrunk(
            dim=model.cfg.dim, n_layers=model.cfg.trunk_layers, n_heads=model.cfg.trunk_heads,
            dropout=model.cfg.dropout, enable_cross_attn=False,
        ).to(device)
        t_sd = model.trunk.state_dict()
        m_sd = iso_mol.state_dict()
        scale_lora = float(ck.get("lora_alpha", 64.0)) / float(ck.get("lora_rank", 32))
        merged_sd: Dict[str, torch.Tensor] = {}
        for k, v in t_sd.items():
            if k in m_sd and m_sd[k].shape == v.shape:
                merged_sd[k] = v
            elif k.endswith(".base.weight"):
                stem = k[:-len(".base.weight")]
                plain_k = stem + ".weight"
                if plain_k in m_sd and m_sd[plain_k].shape == v.shape:
                    la, lb = t_sd.get(stem + ".lora_a"), t_sd.get(stem + ".lora_b")
                    merged_sd[plain_k] = (
                        (v.float() + scale_lora * (lb.float() @ la.float())).to(v.dtype)
                        if (la is not None and lb is not None)
                        else v
                    )
        iso_mol.load_state_dict(merged_sd, strict=True)
        model.mol_trunk = iso_mol.eval()
        model.cfg.shared_trunk = False

    ref_trunk = copy.deepcopy(model.trunk).to(device=device, dtype=score_dtype).eval()
    ref_ar_head = copy.deepcopy(model.ar_head).to(device=device, dtype=score_dtype).eval()
    for p in list(ref_trunk.parameters()) + list(ref_ar_head.parameters()):
        p.requires_grad_(False)

    for p in model.parameters():
        p.requires_grad_(False)
    is_ar_lora = (ck.get("decoder") == "ar_lora")
    for layer in model.trunk.layers:
        for name, p in layer.named_parameters():
            if (not model.cfg.use_live_peaks) and name.startswith(("cn2", "cq2", "ckv2", "cq2_norm", "ck2_norm", "cproj2", "peak_gate")):
                continue
            if is_ar_lora:
                # Preserve frozen 20M prior weights during DPO; train LoRA adapters + Live-Peak cross-attention!
                if ("lora_" in name) or name.startswith(("cn2", "cq2", "ckv2", "cq2_norm", "ck2_norm", "cproj2", "peak_gate")):
                    p.requires_grad_(True)
            else:
                p.requires_grad_(True)
    if is_ar_lora:
        # Note: build_condition (fp_dense_proj / fp_enc / form_global_scale) is detached in DPO rollouts,
        # so only enable trunk LoRA + Live-Peak cross-attention params that receive gradients in ddp_model!
        for p in model.trunk.final_norm.parameters():
            p.requires_grad_(True)
    else:
        for p in model.trunk.final_norm.parameters():
            p.requires_grad_(True)
        model.ar_head.tok_emb.weight.requires_grad_(True)
        model.ar_head.form_global_scale.requires_grad_(True)
    train_params = [p for p in model.parameters() if p.requires_grad]

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=bool(is_ar_lora)) if world > 1 else model
    opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.98))
    warmup = min(40, max(10, args.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / max(warmup, 1)
        if s < warmup
        else 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(args.steps - warmup, 1))),
    )

    v_atoms = torch.from_numpy(tok.compute_vocab_heavy_atom_table()).to(device)
    pd_np, pm_np = compute_vocab_paren_tables(tok)
    p_delta = torch.from_numpy(pd_np).to(device)
    p_min = torch.from_numpy(pm_np).to(device)
    r_tabs = {k: torch.from_numpy(v).to(device) for k, v in compute_vocab_ring_tables(tok).items()} if args.ring_track else None

    if rank == 0:
        print(
            f"[Spectral-DPO:{args.mode}] Loaded {args.base_ckpt} | trainable={sum(p.numel() for p in train_params)/1e6:.2f}M | "
            f"steps={args.steps}, G={args.group_size}, specs/gpu={args.spectra_per_gpu}x{world}, "
            f"beta_dpo={args.beta_dpo}, alpha_nll={args.alpha_nll}, beta_kl={args.beta_kl}, temp={args.temperature}",
            flush=True,
        )

    rng = np.random.default_rng(args.seed + 7919 * rank)
    raw_m = ddp_model.module if world > 1 else ddp_model
    use_lp = bool(raw_m.cfg.use_live_peaks)
    best_score = -1.0
    opt_steps = 0
    t_start = time.perf_counter()
    log_buf: Dict[str, List[float]] = defaultdict(list)

    for step in range(1, args.steps + 1):
        raw_m.eval()
        pair_seq_w: List[torch.Tensor] = []
        pair_seq_l: List[torch.Tensor] = []
        pair_feas_w: List[torch.Tensor] = []
        pair_feas_l: List[torch.Tensor] = []
        pair_cond: List[torch.Tensor] = []
        pair_cmask: List[torch.Tensor] = []
        pair_pk: List[Optional[torch.Tensor]] = []
        pair_pmask: List[Optional[torch.Tensor]] = []
        pair_w: List[float] = []

        # Keep last query context as fallback dummy pair if a rank finds 0 pairs (DDP deadlock guard)
        fallback_bundle: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = None

        for _ in range(args.spectra_per_gpu):
            use_gems = (args.mode == "selfver" and gems_bank is not None and len(gems_bank) > 0 and rng.random() < args.gems_prob)
            if use_gems and gems_bank is not None:
                g_idx = int(rng.integers(0, len(gems_bank)))
                qinfo = gems_bank.encode_query(raw_m, g_idx, device, rng)
            else:
                kf = bool(rng.random() >= args.unknown_formula_prob)
                use_synth = (args.mode == "hard_isomer" and synth_bank is not None and rng.random() < args.synth_prob)
                if use_synth and synth_bank is not None:
                    s_idx = int(rng.integers(0, len(synth_bank)))
                    qinfo = synth_bank.encode_query(raw_m, s_idx, device, bit_a, bit_b, rng, known_formula=kf)
                else:
                    r_idx = int(rng.choice(len(train_rows), p=probs))
                    r = train_rows[r_idx]
                    qinfo = _encode_single_query_for_grpo(
                        raw_m, r, device, bit_a, bit_b, rng,
                        known_formula=kf, need_gt_mol=(args.mode == "hard_isomer"),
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

                seq_ids, _ = raw_m.ar_head.generate_formula_exact(
                    raw_m.trunk, c_ctx_g, c_msk_g,
                    peak_ctx=pk_ctx_g, peak_mask=pk_msk_g,
                    max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=1.0,
                    formula_vec=fv_g, has_formula=hf_g,
                    vocab_heavy_atoms=v_atoms, vocab_paren_delta=p_delta, vocab_paren_min=p_min,
                    vocab_ring_tables=r_tabs,
                )
                feas_g = raw_m.ar_head.build_prefix_feasibility_masks(
                    seq_ids, formula_vec=fv_g, has_formula=hf_g,
                    vocab_heavy_atoms=v_atoms, vocab_paren_delta=p_delta, vocab_paren_min=p_min,
                    vocab_ring_tables=r_tabs,
                    max_new_tokens=args.max_new_tokens,
                )

            decoded = [tok.decode(seq_ids[g].tolist()) for g in range(args.group_size)]
            # Always use dup_decay=1.0 for DPO pair selection so duplicate order never distorts verifier rankings!
            rew, st = _score_group_rewards(
                raw_m, qinfo, decoded, device,
                dup_decay=1.0, gt_tani_weight=0.0,
            )
            for k, v in st.items():
                log_buf[k].append(v)

            pk_1 = qinfo["peak_emb"].detach() if use_lp else None
            pm_1 = qinfo["peak_mask"].detach() if use_lp else None
            fallback_bundle = (seq_ids[0:1], feas_g[0:1], c_ctx.detach(), c_msk.detach(), pk_1, pm_1)

            if args.mode == "selfver":
                eligible, iks = _classify_rollouts(decoded, bool(qinfo["known_formula"]), str(qinfo["tf"]))
                chosen_pairs = select_selfver_pairs(rew, eligible, iks, min_margin=args.min_margin)
                for g_w, g_l, pw in chosen_pairs:
                    pair_seq_w.append(seq_ids[g_w : g_w + 1])
                    pair_seq_l.append(seq_ids[g_l : g_l + 1])
                    pair_feas_w.append(feas_g[g_w : g_w + 1])
                    pair_feas_l.append(feas_g[g_l : g_l + 1])
                    pair_cond.append(c_ctx.detach())
                    pair_cmask.append(c_msk.detach())
                    pair_pk.append(pk_1)
                    pair_pmask.append(pm_1)
                    pair_w.append(pw)
            else:
                # Online Hard-Isomer DPO: y+ = true canonical SMILES, y- = hardest wrong on-policy decoy
                tmol = qinfo["tmol"]
                if tmol is None:
                    continue
                gt_csmi = Chem.MolToSmiles(tmol, canonical=True, isomericSmiles=False)
                gt_ik = inchikey14(tmol)
                gt_formula = mol_formula(tmol)
                if not gt_ik or not gt_formula:
                    continue
                # Mine against the true formula even when the policy's formula input is masked.
                eligible_hi, iks = _classify_rollouts(decoded, True, gt_formula, require_ik=True)
                g_l, is_hard_iso = select_hard_isomer_loser(rew, eligible_hi, iks, gt_ik)
                log_buf["valid_hard_iso_rate"].append(float(is_hard_iso))
                if g_l is None:
                    continue
                gt_ids_list = tok.encode(gt_csmi, add_special=True)
                if (
                    len(gt_ids_list) < 3
                    or len(gt_ids_list) > args.max_new_tokens + 1
                    or tok.unk_id in gt_ids_list
                ):
                    continue
                gt_seq = torch.tensor([gt_ids_list], dtype=torch.long, device=device)
                # Strict feasibility check: reject GT pair if any target token falls outside rollout support!
                gt_feas = raw_m.ar_head.build_prefix_feasibility_masks(
                    gt_seq, formula_vec=qinfo["fvec_t"], has_formula=qinfo["hf_t"],
                    vocab_heavy_atoms=v_atoms, vocab_paren_delta=p_delta, vocab_paren_min=p_min,
                    vocab_ring_tables=r_tabs,
                    max_new_tokens=args.max_new_tokens, allow_target_override=False,
                )
                gt_tgt = gt_seq[:, 1:]
                gt_tmask = gt_tgt != tok.pad_id
                gt_allowed = gt_feas.gather(-1, gt_tgt.unsqueeze(-1)).squeeze(-1)
                if not bool(gt_allowed[gt_tmask].all().item()):
                    continue
                pair_seq_w.append(gt_seq)
                pair_seq_l.append(seq_ids[g_l : g_l + 1])
                pair_feas_w.append(gt_feas)
                pair_feas_l.append(feas_g[g_l : g_l + 1])
                pair_cond.append(c_ctx.detach())
                pair_cmask.append(c_msk.detach())
                pair_pk.append(pk_1)
                pair_pmask.append(pm_1)
                pair_w.append(1.0)

        if not pair_w:
            assert fallback_bundle is not None
            fs, ff, fc, fcm, fpk, fpm = fallback_bundle
            pair_seq_w.append(fs)
            pair_seq_l.append(fs)
            pair_feas_w.append(ff)
            pair_feas_l.append(ff)
            pair_cond.append(fc)
            pair_cmask.append(fcm)
            pair_pk.append(fpk)
            pair_pmask.append(fpm)
            pair_w.append(0.0)

        P = len(pair_w)
        N_tot = 2 * P
        V = raw_m.ar_head.vocab_size
        D = pair_cond[0].shape[-1]
        max_L = max(max(s.shape[1] for s in pair_seq_w), max(s.shape[1] for s in pair_seq_l))
        max_C = max(c.shape[1] for c in pair_cond)

        seq_batch = torch.full((N_tot, max_L), tok.pad_id, dtype=torch.long, device=device)
        feas_batch = torch.zeros((N_tot, max_L - 1, V), dtype=torch.bool, device=device)
        feas_batch[..., raw_m.ar_head.eos_id] = True
        cond_batch = torch.zeros((N_tot, max_C, D), dtype=score_dtype, device=device)
        cmask_batch = torch.zeros((N_tot, max_C), dtype=torch.bool, device=device)
        pw_batch = torch.tensor(pair_w, dtype=torch.float32, device=device)

        if use_lp:
            max_P = max(p.shape[1] for p in pair_pk if p is not None)
            pk_batch = torch.zeros((N_tot, max_P, D), dtype=score_dtype, device=device)
            pmask_batch = torch.zeros((N_tot, max_P), dtype=torch.bool, device=device)
        else:
            pk_batch = pmask_batch = None

        for i in range(P):
            sw, sl = pair_seq_w[i], pair_seq_l[i]
            fw, fl = pair_feas_w[i], pair_feas_l[i]
            c_t, cm_t = pair_cond[i], pair_cmask[i]
            idx_w, idx_l = 2 * i, 2 * i + 1

            seq_batch[idx_w, : sw.shape[1]] = sw[0]
            seq_batch[idx_l, : sl.shape[1]] = sl[0]
            feas_batch[idx_w, : fw.shape[1], :] = fw[0]
            feas_batch[idx_l, : fl.shape[1], :] = fl[0]
            cond_batch[idx_w, : c_t.shape[1]] = c_t[0].to(score_dtype)
            cond_batch[idx_l, : c_t.shape[1]] = c_t[0].to(score_dtype)
            cmask_batch[idx_w, : cm_t.shape[1]] = cm_t[0]
            cmask_batch[idx_l, : cm_t.shape[1]] = cm_t[0]
            if use_lp and pk_batch is not None and pmask_batch is not None:
                p_t, pm_t = pair_pk[i], pair_pmask[i]
                assert p_t is not None and pm_t is not None
                pk_batch[idx_w, : p_t.shape[1]] = p_t[0].to(score_dtype)
                pk_batch[idx_l, : p_t.shape[1]] = p_t[0].to(score_dtype)
                pmask_batch[idx_w, : pm_t.shape[1]] = pm_t[0]
                pmask_batch[idx_l, : pm_t.shape[1]] = pm_t[0]

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            ref_lp, _, _, ref_full_lp = ref_ar_head.sequence_token_logprobs(
                ref_trunk, seq_batch, cond_batch, cmask_batch,
                peak_ctx=pk_batch, peak_mask=pmask_batch,
                feas_mask=feas_batch, temperature=args.temperature, return_full_logprobs=True,
            )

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
        cur_avg_lp = (cur_lp * mask_f).sum(dim=-1) / tok_cnt
        ref_avg_lp = (ref_lp.detach() * mask_f).sum(dim=-1) / tok_cnt
        delta = cur_avg_lp - ref_avg_lp  # [2*P]

        delta_w = delta[0::2]
        delta_l = delta[1::2]
        margin_raw = delta_w - delta_l
        dpo_vec = -F.logsigmoid(args.beta_dpo * margin_raw - args.gamma_margin)
        nll_w_vec = -cur_avg_lp[0::2]

        assert cur_full_lp is not None and ref_full_lp is not None
        p_cur = cur_full_lp.exp() * feas_batch.float()
        kl_tok = (p_cur * (cur_full_lp - ref_full_lp.detach())).masked_fill(~feas_batch, 0.0).sum(dim=-1)
        kl_seq = (kl_tok * mask_f).sum(dim=-1) / tok_cnt
        kl_pair = 0.5 * (kl_seq[0::2] + kl_seq[1::2])

        # Exact global pair-weight reduction across DDP ranks (equal weight per valid pair; skip step if global_w == 0!)
        local_w_sum = pw_batch.sum()
        if world > 1:
            global_w_t = local_w_sum.detach().clone()
            dist.all_reduce(global_w_t, op=dist.ReduceOp.SUM)
            global_w = float(global_w_t.item())
        else:
            global_w = float(local_w_sum.item())

        if global_w > 0.0:
            scale_ddp = float(world) / global_w
            loss_dpo = (dpo_vec * pw_batch).sum() * scale_ddp
            loss_nll = (nll_w_vec * pw_batch).sum() * scale_ddp
            loss_kl = (kl_pair * pw_batch).sum() * scale_ddp
            loss = loss_dpo + args.alpha_nll * loss_nll + args.beta_kl * loss_kl

            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            sched.step()
            opt_steps += 1

            ema_d = min(0.99, (1 + opt_steps) / (10 + opt_steps))
            with torch.no_grad():
                for pe, pm in zip(ema_model.trunk.parameters(), raw_m.trunk.parameters()):
                    if pm.requires_grad:
                        pe.mul_(ema_d).add_(pm, alpha=1.0 - ema_d)
                for pe, pm in zip(ema_model.ar_head.parameters(), raw_m.ar_head.parameters()):
                    if pm.requires_grad:
                        pe.mul_(ema_d).add_(pm, alpha=1.0 - ema_d)
        else:
            # Finish the reducer iteration even when ALL ranks had only zero-weight
            # padding. Never step AdamW (including weight decay), LR or EMA here.
            if world > 1:
                (cur_lp.sum() * 0.0).backward()

        active_pairs = float(local_w_sum.item())
        w_den = local_w_sum.clamp(min=1.0)
        log_buf["pairs"].append(global_w / max(float(world), 1.0))
        if active_pairs > 0:
            log_buf["loss_dpo"].append(float(((dpo_vec * pw_batch).sum() / w_den).item()))
            log_buf["loss_nll"].append(float(((nll_w_vec * pw_batch).sum() / w_den).item()))
            log_buf["kl"].append(float(((kl_pair * pw_batch).sum() / w_den).item()))
            log_buf["pref_acc"].append(float((((delta_w > delta_l).float() * pw_batch).sum() / w_den).item()))
            log_buf["margin"].append(float(((margin_raw * pw_batch).sum() / w_den).item()))
            log_buf["ent"].append(float((tok_ent.sum(dim=-1) / tok_cnt).mean().item()))

        if step % 25 == 0 or step == 1 or step == args.steps:
            extra = ""
            if args.mode == "hard_isomer":
                # Always use explicit float32 so NCCL collective dtypes match even if hits is empty on a rank!
                hits = log_buf["valid_hard_iso_rate"]
                counts = torch.tensor([float(sum(hits)), float(len(hits))], dtype=torch.float32, device=device)
                if world > 1:
                    dist.all_reduce(counts, op=dist.ReduceOp.SUM)
                valid, attempts = counts.tolist()
                extra = (
                    f" HardIso={100 * valid / max(attempts, 1):.1f}%"
                    f" valid_hard_iso_rate={valid / max(attempts, 1):.4f}"
                    f" skipped_no_hard_iso_rate={(attempts - valid) / max(attempts, 1):.4f}"
                )
            if rank == 0:
                kf_rate = 100.0 * np.mean(log_buf["known_form_rate"]) if log_buf["known_form_rate"] else 0.0
                pacc = 100.0 * np.mean(log_buf["pref_acc"]) if log_buf["pref_acc"] else 0.0
                mrg = np.mean(log_buf["margin"]) if log_buf["margin"] else 0.0
                ldpo = np.mean(log_buf["loss_dpo"]) if log_buf["loss_dpo"] else 0.0
                lnll = np.mean(log_buf["loss_nll"]) if log_buf["loss_nll"] else 0.0
                lkl = np.mean(log_buf["kl"]) if log_buf["kl"] else 0.0
                print(
                    f"[DPO:{args.mode} Step {step:04d}/{args.steps} (opt={opt_steps}, {(time.perf_counter()-t_start)/60:.1f}m)] "
                    f"Pairs/rank={np.mean(log_buf['pairs']):.1f} DPO={ldpo:.3f} "
                    f"NLL+={lnll:.3f} PrefAcc={pacc:.1f}% Marg={mrg:+.4f}{extra} "
                    f"| Valid={100*np.mean(log_buf['valid_rate']):.1f}% KnownForm={kf_rate:.1f}% "
                    f"| KL={lkl:.4f} Ent={np.mean(log_buf['ent'] or [0.0]):.3f} lr={sched.get_last_lr()[0]:.2e}",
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
                save_json({"step": step, "opt_steps": opt_steps, "score": sc, "val_debug_ar32": val_m}, run_dir / f"val_step{step}.json")
                payload = dict(ck)
                payload["cfg"] = raw_m.cfg.__dict__
                payload["model"] = ema_model.state_dict()
                payload["dpo_step"] = step
                payload["dpo_opt_steps"] = opt_steps
                payload["dpo_args"] = vars(args)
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
