"""Official MassSpecGym v1.5 spectral preprocessing, 0.01 Da binning, metrics, and peak featurization.

Strict parity with pluskal-lab/MassSpecGym commit f259fe3780d5bd227fc6ece36ce6f397c2eef716.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from .constants import BIN_SIZE, MAX_PEAKS, MZ_MAX, N_BINS, SIM_REF_MZ_MAX, SIM_REF_MZ_MIN

# Mass-tolerant Fourier periods: fine fractional mass-defect periods + coarse nominal-mass periods
MZ_INT_PERIODS: Tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0)
MZ_FRAC_PERIODS: Tuple[float, ...] = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
NL_PERIODS: Tuple[float, ...] = (18.0106, 17.0265, 27.9949, 43.9898, 2.0157, 1.0, 4.0, 16.0, 64.0, 256.0)
INT_PERIODS: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)

PEAK_FEAT_DIM: int = (
    2 * len(MZ_INT_PERIODS)
    + 2 * len(MZ_FRAC_PERIODS)
    + 2 * len(NL_PERIODS)
    + 2 * len(INT_PERIODS)
    + 5  # [mz/1005, mz_frac, log1p(100*i)/log1p(100), sqrt(i), is_precursor_token]
)


def parse_peak_csv(mzs_str: str, ints_str: str) -> Tuple[np.ndarray, np.ndarray]:
    if not mzs_str or not ints_str:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    mzs = np.fromstring(mzs_str, sep=",", dtype=np.float64)
    ints = np.fromstring(ints_str, sep=",", dtype=np.float64)
    if mzs.shape != ints.shape:
        raise ValueError(f"Mismatched peak lengths: {len(mzs)} vs {len(ints)}")
    return mzs, ints


def simulation_reference_peaks(mz: np.ndarray, intensity: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pinned MassSpecGym SpecToMzsInts reference preprocessing (10 <= m/z <= 1000, unit-max, float32)."""
    mz = np.asarray(mz, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)
    if mz.ndim != 1 or mz.shape != intensity.shape:
        raise ValueError("Simulation reference arrays must be aligned 1D arrays")
    if not np.isfinite(mz).all() or not np.isfinite(intensity).all():
        raise ValueError("Non-finite peak values")
    if (mz < 0).any() or (intensity < 0).any():
        raise ValueError("Negative peak values")
    keep = (mz >= SIM_REF_MZ_MIN) & (mz <= SIM_REF_MZ_MAX)
    mz, intensity = mz[keep], intensity[keep]
    if len(intensity) and intensity.max() > 0:
        intensity = intensity / intensity.max()
    return mz.astype(np.float32), intensity.astype(np.float32)


@lru_cache(maxsize=8)
def official_bin_edges(max_mz: float = MZ_MAX, bin_size: float = BIN_SIZE) -> torch.Tensor:
    return torch.arange(bin_size, max_mz + bin_size, step=bin_size, dtype=torch.float32)


@lru_cache(maxsize=8)
def official_bin_edges_np(max_mz: float = MZ_MAX, bin_size: float = BIN_SIZE) -> np.ndarray:
    return official_bin_edges(max_mz, bin_size).numpy()


def official_bin_indices(mz: np.ndarray, max_mz: float = MZ_MAX, bin_size: float = BIN_SIZE) -> np.ndarray:
    x = np.asarray(mz, dtype=np.float32)
    return np.searchsorted(official_bin_edges_np(max_mz, bin_size), x, side="right")


def binned_spectrum(
    mz: np.ndarray,
    intensity: np.ndarray,
    precursor_mz: Optional[float] = None,
    remove_precursor: bool = False,
    max_mz: float = MZ_MAX,
    bin_size: float = BIN_SIZE,
) -> np.ndarray:
    mz_f32 = np.asarray(mz, dtype=np.float32)
    intensity = np.asarray(intensity, dtype=np.float64)
    if mz_f32.ndim != 1 or mz_f32.shape != intensity.shape:
        raise ValueError("Spectrum arrays must be aligned 1D arrays")
    if not np.isfinite(mz_f32).all() or not np.isfinite(intensity).all():
        raise ValueError("Non-finite spectrum values")
    if (mz_f32 < 0).any() or (intensity < 0).any():
        raise ValueError("Negative m/z or intensity")
    if (mz_f32 >= np.float32(max_mz)).any():
        raise ValueError("Out-of-range m/z >= max_mz (in float32) must not be clipped")

    edges = official_bin_edges(max_mz, bin_size)
    out = np.zeros(len(edges), dtype=np.float64)
    if len(mz_f32):
        idx = official_bin_indices(mz_f32, max_mz, bin_size)
        np.add.at(out, idx, intensity)
    if remove_precursor:
        if precursor_mz is None or not np.isfinite(precursor_mz) or not (0.0 <= np.float32(precursor_mz) < np.float32(max_mz)):
            raise ValueError("Precursor-bin removal requires valid precursor_mz in [0, max_mz)")
        pbin = int(official_bin_indices(np.array([precursor_mz], dtype=np.float32), max_mz, bin_size)[0])
        out[pbin] = 0.0
    return out


def sparse_binned_spectrum(
    mz: np.ndarray,
    intensity: np.ndarray,
    precursor_mz: Optional[float] = None,
    remove_precursor: bool = False,
    max_mz: float = MZ_MAX,
    bin_size: float = BIN_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast sparse representation (unique sorted bin indices, summed float64 intensities)."""
    mz_f32 = np.asarray(mz, dtype=np.float32)
    intensity = np.asarray(intensity, dtype=np.float64)
    if len(mz_f32) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    if not np.isfinite(mz_f32).all() or not np.isfinite(intensity).all():
        raise ValueError("Non-finite spectrum values")
    if (mz_f32 < 0).any() or (intensity < 0).any() or (mz_f32 >= np.float32(max_mz)).any():
        raise ValueError("Out-of-range m/z (in float32) or negative intensity")

    idx = official_bin_indices(mz_f32, max_mz, bin_size).astype(np.int64)
    uniq, inv = np.unique(idx, return_inverse=True)
    vals = np.zeros(len(uniq), dtype=np.float64)
    np.add.at(vals, inv, intensity)
    if remove_precursor and precursor_mz is not None and 0.0 <= np.float32(precursor_mz) < np.float32(max_mz):
        pbin = int(official_bin_indices(np.array([precursor_mz], dtype=np.float32), max_mz, bin_size)[0])
        vals[uniq == pbin] = 0.0
    keep = vals > 0.0
    return uniq[keep], vals[keep]


def sparse_cosine_and_js(
    idx_a: np.ndarray,
    val_a: np.ndarray,
    idx_b: np.ndarray,
    val_b: np.ndarray,
) -> Tuple[float, float]:
    """Exact cosine & Jensen-Shannon similarity on sparse nonnegative binned spectra (O(|A|+|B|))."""
    sum_a = float(val_a.sum()) if len(val_a) else 0.0
    sum_b = float(val_b.sum()) if len(val_b) else 0.0
    if sum_a <= 0.0 or sum_b <= 0.0:
        return 0.0, 0.0

    # Two-pointer / searchsorted intersection
    common, ia, ib = np.intersect1d(idx_a, idx_b, assume_unique=True, return_indices=True)
    if len(common) == 0:
        return 0.0, 0.0

    dot = float(np.dot(val_a[ia], val_b[ib]))
    norm_a = float(np.linalg.norm(val_a))
    norm_b = float(np.linalg.norm(val_b))
    cosine = float(np.clip(dot / max(norm_a * norm_b, 1e-18), 0.0, 1.0))

    # Exact JS divergence using normalized probability distributions p, q:
    # KL(p || m) = sum_{i in A\B} p_i * log(2) + sum_{i in A∩B} p_i * log(2 p_i / (p_i + q_i))
    p = val_a / sum_a
    q = val_b / sum_b
    p_c = p[ia]
    q_c = q[ib]
    m_c = 0.5 * (p_c + q_c)

    log2 = math.log(2.0)
    kl_p = float((1.0 - p_c.sum()) * log2 + np.sum(p_c * np.log(p_c / m_c)))
    kl_q = float((1.0 - q_c.sum()) * log2 + np.sum(q_c * np.log(q_c / m_c)))
    js = float(np.clip(1.0 - (kl_p + kl_q) / (2.0 * log2), 0.0, 1.0))
    return cosine, js


def simulation_spectrum_metrics(
    mz_pred: np.ndarray,
    int_pred: np.ndarray,
    mz_true: np.ndarray,
    int_true: np.ndarray,
    precursor_mz: Optional[float] = None,
    remove_precursor: bool = False,
) -> Dict[str, float | bool]:
    """Official simulation metric kernel (strictly rejects invalid out-of-range predicted peaks)."""
    ref_mz, ref_int = simulation_reference_peaks(mz_true, int_true)
    mz_pred = np.asarray(mz_pred, dtype=np.float32)
    int_pred = np.asarray(int_pred, dtype=np.float64)
    if len(mz_pred):
        if not np.isfinite(mz_pred).all() or not np.isfinite(int_pred).all():
            raise ValueError("Non-finite predicted peak values")
        if (mz_pred < 0).any() or (mz_pred >= np.float32(MZ_MAX)).any() or (int_pred < 0).any():
            raise ValueError("Predicted peaks out of valid [0, MZ_MAX) / nonnegative intensity range")
        pos = int_pred > 0.0
        mz_pred, int_pred = mz_pred[pos], int_pred[pos]
    ia, va = sparse_binned_spectrum(mz_pred, int_pred, precursor_mz, remove_precursor)
    ib, vb = sparse_binned_spectrum(ref_mz, ref_int, precursor_mz, remove_precursor)
    empty_pred = len(va) == 0
    empty_true = len(vb) == 0
    if empty_pred or empty_true:
        return {
            "cosine": 0.0,
            "js_similarity": 0.0,
            "empty_prediction": empty_pred,
            "empty_target": empty_true,
        }
    cos, js = sparse_cosine_and_js(ia, va, ib, vb)
    return {
        "cosine": cos,
        "js_similarity": js,
        "empty_prediction": False,
        "empty_target": False,
    }


def select_and_featurize_peaks(
    mz: np.ndarray,
    intensity: np.ndarray,
    precursor_mz: float,
    max_peaks: int = MAX_PEAKS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select top-(max_peaks-1) peaks by intensity, prepend precursor token, compute DreaMS-style features.

    Returns:
      feats: [P, PEAK_FEAT_DIM] float32 (token 0 is always the precursor token)
      mzs:   [P] float32 (exact m/z per token, token 0 = precursor_mz)
    """
    mz = np.asarray(mz, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)
    valid = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0.0) & (mz < MZ_MAX) & (intensity > 0.0)
    mz, intensity = mz[valid], intensity[valid]

    if len(intensity):
        max_i = intensity.max()
        if max_i > 0:
            intensity = intensity / max_i
        if len(mz) > max_peaks - 1:
            top = np.argpartition(intensity, -(max_peaks - 1))[-(max_peaks - 1) :]
            mz, intensity = mz[top], intensity[top]
        order = np.argsort(mz)
        mz, intensity = mz[order], intensity[order]

    # Prepend dedicated precursor token (DreaMS convention, artificial intensity=1.1)
    prec = float(precursor_mz) if (precursor_mz is not None and np.isfinite(precursor_mz) and precursor_mz > 0) else 0.0
    all_mz = np.concatenate([[prec], mz])
    all_int = np.concatenate([[1.0], intensity])
    is_prec = np.zeros(len(all_mz), dtype=np.float32)
    is_prec[0] = 1.0

    mz_int = np.floor(all_mz)
    mz_frac = all_mz - mz_int
    nl = np.clip(prec - all_mz, -50.0, MZ_MAX)
    log_int = np.log1p(100.0 * np.clip(all_int, 0.0, 2.0)) / math.log1p(100.0)
    sqrt_int = np.sqrt(np.clip(all_int, 0.0, 2.0))

    def _fourier(vals: np.ndarray, periods: Tuple[float, ...]) -> np.ndarray:
        ang = 2.0 * math.pi * vals[:, None] / np.asarray(periods, dtype=np.float64)[None, :]
        return np.concatenate([np.sin(ang), np.cos(ang)], axis=-1)

    feats = np.concatenate(
        [
            _fourier(mz_int, MZ_INT_PERIODS),
            _fourier(mz_frac, MZ_FRAC_PERIODS),
            _fourier(nl, NL_PERIODS),
            _fourier(log_int, INT_PERIODS),
            np.stack(
                [all_mz / MZ_MAX, mz_frac, log_int, sqrt_int, is_prec],
                axis=-1,
            ),
        ],
        axis=-1,
    ).astype(np.float32)
    return feats, all_mz.astype(np.float32)


SUBFORMULA_ELEMENTS: Tuple[str, ...] = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")
SUBFORMULA_NORM: np.ndarray = np.array([30.0, 60.0, 10.0, 15.0, 4.0, 4.0, 6.0, 4.0, 4.0, 4.0], dtype=np.float32)
SUBFORMULA_FEAT_DIM: int = 2 * len(SUBFORMULA_ELEMENTS) + 4  # 10 subform + 10 neutral-loss + [has, sf_rdbe, nl_rdbe, ppm]


def annotate_peaks_subformula(
    peak_mzs: np.ndarray,                 # [P] float (token 0 = precursor)
    parent_formula_vec: Optional[np.ndarray],  # [N_ELEMENTS] int64
    adduct: str = "[M+H]+",
    ppm_tol: float = 20.0,
    min_da_tol: float = 0.006,
) -> np.ndarray:
    """Fast 100%-internal (zero-SIRIUS!) exact-mass subformula & neutral-loss peak annotator.

    For each peak `p`, finds the closest chemically valid subformula `F' <= parent_formula` matching
    `peak_mzs[p]` within `max(min_da_tol, peak_mz * ppm_tol * 1e-6)` and emits 24 normalized features:
      [subform_counts(10), neutral_loss_counts(10), has_subform, sf_rdbe/15, nl_rdbe/15, ppm_err/20].
    Strictly returns all zeros when `parent_formula_vec is None` (zero leakage on Unknown/Mass tracks!).
    """
    from .constants import ADDUCT_MASS_SHIFT, ELEMENT_TO_ID, MONOISOTOPIC_MASS, PROTON_MASS

    P = len(peak_mzs)
    out = np.zeros((P, SUBFORMULA_FEAT_DIM), dtype=np.float32)
    if parent_formula_vec is None or P == 0:
        return out

    par = np.array([int(parent_formula_vec[ELEMENT_TO_ID[e]]) for e in SUBFORMULA_ELEMENTS], dtype=np.int64)
    if par.sum() <= 0:
        return out

    # Precursor token (index 0) ALWAYS gets exact parent formula & 0 neutral loss!
    par_rdbe = float(par[0] - 0.5 * (par[1] + par[6] + par[7] + par[8] + par[9]) + 0.5 * (par[2] + par[4]) + 1.0)
    out[0, :10] = par.astype(np.float32) / SUBFORMULA_NORM
    out[0, 20] = 1.0
    out[0, 21] = np.clip(par_rdbe / 15.0, -0.5, 2.5)
    if P == 1:
        return out

    # Enumerate heteroatom combinations (N, O, P, S, F, Cl, Br, I) <= parent (sorted by ascending count so rare
    # heteroatoms like P/S/Cl/Br are never truncated before high-count O/N; capped at 1024 tuples for <0.4ms speed!)
    het_idx = [2, 3, 4, 5, 6, 7, 8, 9]
    active_het = sorted(
        [(k, int(par[k]), MONOISOTOPIC_MASS[SUBFORMULA_ELEMENTS[k]]) for k in het_idx if par[k] > 0],
        key=lambda t: t[1],
    )
    het_counts = np.zeros((1, 8), dtype=np.int64)
    het_masses = np.zeros((1,), dtype=np.float64)
    for _, (k, max_v, mass_e) in enumerate(active_het):
        col_i = k - 2
        vals = np.arange(max_v + 1, dtype=np.int64)
        # Keep total product bounded at <= 1024 combinations
        if len(het_masses) * len(vals) > 1024:
            vals = vals[: max(2, 1024 // max(len(het_masses), 1))]
        n_cur = len(het_masses)
        n_v = len(vals)
        new_c = np.repeat(het_counts, n_v, axis=0)
        new_c[:, col_i] = np.tile(vals, n_cur)
        new_m = np.repeat(het_masses, n_v) + np.tile(vals * mass_e, n_cur)
        het_counts, het_masses = new_c, new_m

    prim_shift = float(ADDUCT_MASS_SHIFT.get(adduct, PROTON_MASS))
    # For positive-ion non-proton adducts (e.g. [M+Na]+), fragments can be EITHER [F+Na]+ OR protonated [F+H]+!
    cand_shifts = (prim_shift, float(PROTON_MASS)) if prim_shift > float(PROTON_MASS) + 0.5 else (prim_shift,)
    m_c = MONOISOTOPIC_MASS["C"]
    m_h = MONOISOTOPIC_MASS["H"]
    m_ch2 = m_c + 2.0 * m_h
    max_c = int(par[0])
    max_h = int(par[1]) + 1  # allow +1 H transfer in fragmentation

    # Precompute heteroatom RDBE contribution: +0.5*(N+P) - 0.5*(F+Cl+Br+I) + 1.0
    het_rdbe_base = (
        0.5 * (het_counts[:, 0] + het_counts[:, 2])
        - 0.5 * (het_counts[:, 4] + het_counts[:, 5] + het_counts[:, 6] + het_counts[:, 7])
        + 1.0
    )

    for p in range(1, P):
        mz = float(peak_mzs[p])
        if mz <= 2.0:
            continue
        tol = max(min_da_tol, mz * ppm_tol * 1e-6)
        best_score = tol + 1.0
        best_err = tol + 1.0
        best_vec = None
        best_rdbe = 0.0

        for s_idx, shift in enumerate(cand_shifts):
            if mz <= shift + 1.0:
                continue
            tgt = mz - shift
            rem_ch = tgt - het_masses  # [M]
            valid_h = rem_ch >= -tol
            if not valid_h.any():
                continue
            rem_v = rem_ch[valid_h]
            hc_v = het_counts[valid_h]
            hr_v = het_rdbe_base[valid_h]

            # Exact feasible C range from H <= 2*C + N + P + 3: covers ALL heavy fragments (>400-1000 Da)!
            c_hi = np.minimum(max_c, np.floor((rem_v + tol) / m_c).astype(np.int64))
            c_lo = np.maximum(
                0,
                np.ceil((rem_v - (hc_v[:, 0] + hc_v[:, 2] + 3.0) * m_h - tol) / m_ch2).astype(np.int64),
            )
            max_dc = int(np.max(c_hi - c_lo)) + 1 if len(c_hi) else 0
            max_dc = max(0, min(max_dc, 32))
            shift_pen = 0.0 if s_idx == 0 else 0.0002

            for dc in range(max_dc):
                c_try = c_hi - dc
                ok_c = c_try >= c_lo
                if not ok_c.any():
                    continue
                rem_h = rem_v - c_try * m_c
                h_try = np.rint(rem_h / m_h).astype(np.int64)
                err = np.abs(rem_h - h_try * m_h)
                rdbe = c_try - 0.5 * h_try + hr_v
                ok = ok_c & (h_try >= 0) & (h_try <= max_h) & (h_try <= 2 * c_try + hc_v[:, 0] + hc_v[:, 2] + 3) & (rdbe >= -0.5) & (err <= tol)
                if not ok.any():
                    continue
                # Prefer smallest mass error (tie-break gently by integer RDBE / even-electron ion & primary adduct)
                ok_idx = np.flatnonzero(ok)
                score = err[ok_idx] + shift_pen + 0.0005 * (np.abs(rdbe[ok_idx] - np.rint(rdbe[ok_idx])) > 0.1)
                j_rel = int(np.argmin(score))
                sc_j = float(score[j_rel])
                if sc_j < best_score:
                    j = ok_idx[j_rel]
                    best_score = sc_j
                    best_err = float(err[j])
                    v10 = np.zeros(10, dtype=np.int64)
                    v10[0] = int(c_try[j])
                    v10[1] = int(min(h_try[j], par[1]))
                    v10[2:] = hc_v[j]
                    best_vec = v10
                    best_rdbe = float(rdbe[j])

        if best_vec is not None:
            nl_vec = np.maximum(par - best_vec, 0)
            nl_rdbe = float(nl_vec[0] - 0.5 * (nl_vec[1] + nl_vec[6] + nl_vec[7] + nl_vec[8] + nl_vec[9]) + 0.5 * (nl_vec[2] + nl_vec[4]) + 1.0)
            out[p, :10] = best_vec.astype(np.float32) / SUBFORMULA_NORM
            out[p, 10:20] = nl_vec.astype(np.float32) / SUBFORMULA_NORM
            out[p, 20] = 1.0
            out[p, 21] = np.clip(best_rdbe / 15.0, -0.5, 2.5)
            out[p, 22] = np.clip(nl_rdbe / 15.0, -0.5, 2.5)
            out[p, 23] = float(best_err / max(mz * 1e-6, 1e-3)) / 20.0
    return out
