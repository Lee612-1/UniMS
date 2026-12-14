"""Candidate-only features and a permutation-equivariant residual AR reranker."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
from rdkit import DataStructs
from torch import nn

from unims_v2.chem import morgan_fp

FEATURE_SCHEMA_VERSION = 1
_RET = ("s_ret", "maxsim_mean", "maxsim_cov")
_SIM = (
    "s_sim", "sim_cos", "sim_js", "sim_noprec_cos", "sim_noprec_js",
    "explained_exp_int", "unexplained_exp_int", "missing_pred_int",
)
_BASE = (
    "logp", "norm_logp", "log_count", "view_hits", "is_beam", "exact_formula",
    "fp_tani", "fp_cos", "fp_bce", "s_fp", *_RET, *_SIM, "formula_prior_logp",
)
_RELATIVE = tuple(k for k in _BASE if k not in ("is_beam", "exact_formula"))
FEATURE_NAMES = (
    _BASE + ("has_sim_score", "has_ret_score")
    + tuple(k + suffix for k in _RELATIVE for suffix in ("_z", "_delta", "_percentile"))
    + ("tani_to_ar_top1", "ar_weighted_mean_tani", "is_mna", "has_ce", "precursor_mz",
       "log_n_total_cands", "known_formula", "top1_top2_logp_margin")
)
FEATURE_DIM = len(FEATURE_NAMES)


def _number(x, default=0.0):
    try:
        v = float(x)
    except (ValueError, TypeError, OverflowError):
        return default
    return v if math.isfinite(v) else default


def ranker_shortlist(candidates, max_cands=32):
    """Use the same Round-1 AR pool and permutation-invariant tie order for fitting and evaluation."""
    items = sorted(
        (x for x in candidates if not x.get("is_refined")),
        key=lambda x: (bool(x.get("exact_formula")), _number(x.get("logp")), str(x.get("smiles") or "")),
        reverse=True,
    )
    n_exact = sum(bool(x.get("exact_formula")) for x in items)
    # When exact-formula candidates exist, rank up to max_cands of them; otherwise consistently
    # rank up to max_cands top valid fallback candidates in BOTH training and native inference!
    n = min(max_cands, n_exact if n_exact > 0 else len(items))
    return items[:n], items[n:]


@lru_cache(maxsize=8192)
def ecfp4(smiles):
    return morgan_fp(smiles, n_bits=2048, radius=2, as_numpy=False)


def _consensus(smiles, lp):
    fps = [ecfp4(s) for s in smiles]
    valid = [i for i, fp in enumerate(fps) if fp is not None]
    sim = np.zeros((len(lp), len(lp)))
    vectors = [fps[i] for i in valid]
    for i in valid:
        sim[i, valid] = DataStructs.BulkTanimotoSimilarity(fps[i], vectors)
    # Resolve AR ties independently of input position. Normalize after excluding
    # self, so a dominant candidate still gets a well-defined neighbor average.
    top = min(range(len(lp)), key=lambda i: (-lp[i], smiles[i]))
    weights = np.broadcast_to(lp, sim.shape).copy()
    np.fill_diagonal(weights, -np.inf)
    if len(lp) > 1:
        weights = np.exp(weights - weights.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
    else:
        weights.fill(0.)
    return sim[:, top], (weights * sim).sum(axis=1)


def build_ranker_features(query_meta, candidates, max_cands=32):
    """Return padded CPU (features, standardized AR, mask) in shortlist input order.

    Only the five spectrum/context fields below are read from the query. No
    supervision, exported ranks or target-dependent counts enter these tensors.
    """
    if not 1 <= max_cands <= 32:
        raise ValueError("max_cands must be in [1, 32]")
    rows = candidates[:max_cands]
    n = len(rows)
    out = np.zeros((max_cands, FEATURE_DIM), dtype=np.float32)
    mask = torch.arange(max_cands) < n
    if n:
        values = []
        for c in rows:
            v = {k: _number(c.get(k), np.nan) for k in _BASE}
            v["log_count"] = math.log1p(max(0., _number(c.get("count"))))
            v["view_hits"] = _number(c.get("view_hits", c.get("n_views")))
            v["s_fp"] = _number(c.get("s_fp", c.get("fp_cos")), np.nan)
            v["formula_prior_logp"] = _number(c.get("formula_prior_logp"))
            # Old archives use zero as the verifier placeholder outside the pool.
            scored = c.get("in_shortlist", True)
            for fields, legacy, status in (
                (_SIM, "sim_cosine", "has_sim_score"),
                (_RET, "ret_score", "has_ret_score"),
            ):
                key, fallback = fields[:2]
                v[key] = _number(c.get(key, c.get(legacy, c.get(fallback))), np.nan)
                if not scored or not c.get(status, True):
                    for field in fields:
                        v[field] = np.nan
            values.append([v[k] for k in _BASE])

        raw = np.array(values, dtype=np.float64)
        data = dict(zip(_BASE, raw.T))
        cols = [np.nan_to_num(raw), np.isfinite(data["s_sim"]), np.isfinite(data["s_ret"])]
        for k in _RELATIVE:
            observed = np.isfinite(data[k])
            a = data[k][observed]
            rel = np.zeros((n, 3))
            if len(a) > 1:
                sd = a.std()
                # Midranks keep ties equivariant under arbitrary permutations.
                ordered = np.sort(a)
                ranks = (ordered.searchsorted(a) + ordered.searchsorted(a, "right") - 1) / 2
                rel[observed, 0] = (a - a.mean()) / sd if sd > 1e-8 else 0.
                rel[observed, 1] = a - a.max()
                rel[observed, 2] = ranks / (len(a) - 1)
            cols.append(rel)

        lp = np.nan_to_num(data["logp"])
        cols.extend(_consensus([c.get("smiles") or "" for c in rows], lp))
        top = np.sort(lp)
        ctx = [
            str(query_meta.get("adduct", "")).strip() == "[M+Na]+",
            _number(query_meta.get("collision_energy"), None) is not None,
            _number(query_meta.get("precursor_mz")) / 1000.,
            math.log1p(max(0., _number(query_meta.get("n_total_cands", len(candidates))))) / 6.,
            _number(query_meta.get("known_formula")),
            top[-1] - top[-2] if n > 1 else 0.,
        ]
        cols.append(np.broadcast_to(ctx, (n, len(ctx))))
        out[:n] = np.column_stack(cols)
    x = torch.from_numpy(out)
    return x, x[:, FEATURE_NAMES.index("logp_z")].clone(), mask


class UnifiedIsomerRanker(nn.Module):
    FEATURE_DIM = FEATURE_DIM

    def __init__(self, in_dim=FEATURE_DIM, d_model=128, n_layers=2, n_heads=4, dropout=0.15):
        super().__init__()
        if in_dim != FEATURE_DIM:
            raise ValueError(f"Ranker feature dimension {in_dim} != schema dimension {FEATURE_DIM}")
        self.register_buffer("feature_schema_version", torch.tensor(FEATURE_SCHEMA_VERSION))
        self.proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, 4 * d_model, dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, n_layers, norm=nn.LayerNorm(d_model),
                                             enable_nested_tensor=False)
        self.gate_mlp = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1))
        self.delta_head = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, 1))
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.constant_(self.gate_mlp[-1].bias, -math.log(3.))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        version = state_dict.get(prefix + "feature_schema_version")
        if version is None or version.item() != FEATURE_SCHEMA_VERSION:
            raise RuntimeError(f"Incompatible ranker feature schema (expected {FEATURE_SCHEMA_VERSION})")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, features, ar_base_score, valid_mask):
        """Accept [K,F] or [B,K,F]. Padding retains its base score and must be masked in the loss."""
        single = features.ndim == 2
        if single:
            features, ar_base_score, valid_mask = (t.unsqueeze(0) for t in (features, ar_base_score, valid_mask))
        if features.shape[1] == 0:
            scores = ar_base_score.clone()
            return scores[0] if single else scores
        # Expose one dummy key for empty lists to avoid fully masked attention.
        padding = ~valid_mask
        padding[:, 0] &= valid_mask.any(dim=1)
        h = self.encoder(self.proj(features), src_key_padding_mask=padding)
        h = h.masked_fill(~valid_mask.unsqueeze(-1), 0.)
        pool = h.sum(dim=1) / valid_mask.sum(dim=1, keepdim=True).clamp_min(1)
        gate = 2. * torch.sigmoid(self.gate_mlp(pool))
        delta = self.delta_head(h).squeeze(-1).masked_fill(~valid_mask, 0.)
        scores = ar_base_score + gate * delta
        return scores[0] if single else scores
