"""High-resolution Peak-Set Spectral Encoder + Internal Compositional Bridge & Formula/Length Heads.

Design principles (learned from DreaMS + old UniMS post-mortem):
- Preserves FULL per-peak contextualized tokens H_spec [B, P, D] (never crushes into 8 slots!).
- Pairwise |m/z_i - m/z_j| neutral-loss attention bias with strict key-padding masking (-inf).
- Bias-free QKV/FFN + trailing LayerNorm on in_proj + LayerScale (1e-2) -> zero encoder collapse.
- Built-in Compositional Bridge head (4096-bit ECFP4), Formula count head, and SAFE length head.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import copy
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import (
    ADDUCT_UNK_ID,
    ELEMENT_TO_ID,
    FORMULA_MAX_COUNT,
    INSTRUMENT_UNK_ID,
    N_CE_BINS,
    N_ELEMENTS,
)
from ..spectra import PEAK_FEAT_DIM, SUBFORMULA_FEAT_DIM


_SPEC_FP_LORA_ACTIVE: ContextVar[bool] = ContextVar("_SPEC_FP_LORA_ACTIVE", default=False)


@contextmanager
def spec_fp_lora_context(enabled: bool):
    """Token-restored ContextVar toggle for SpecFPLoRA (zero interference with MaxSim retrieval!)."""
    tok = _SPEC_FP_LORA_ACTIVE.set(bool(enabled))
    try:
        yield
    finally:
        _SPEC_FP_LORA_ACTIVE.reset(tok)


class SubformDAGBias(nn.Module):
    """Exact Mathematical Dual of Fragment-DAG Bias on the Spectrum Side!

    Given per-peak normalized subformula counts `subform_feats[..., :10]` and `has_subform` flag
    `subform_feats[..., 20]`, computes pairwise exact-mass subformula DAG relations:
      [is_subformula(j ⊂ i), is_superformula(i ⊂ j), has_both, (F_i - F_j) across 10 elements]
    projected to per-head attention bias `[B, H, P, P]`. Zero-initialized output & strictly gated
    to 0 when `has_formula=False` (zero leakage on Mass / Unknown tracks!).
    """

    def __init__(self, n_heads: int, hidden: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(13, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_heads),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        subform_feats: torch.Tensor,   # [B, P, SUBFORMULA_FEAT_DIM]
        has_formula: torch.Tensor,     # [B] bool
    ) -> torch.Tensor:
        # Unnormalized element counts aren't needed for <= comparisons since SUBFORMULA_NORM > 0 per element!
        sf = subform_feats[..., :10].float()       # [B, P, 10]
        valid = (subform_feats[..., 20].float() > 0.5) & has_formula.bool()[:, None]  # [B, P]
        both = (valid[:, :, None] & valid[:, None, :]).float()  # [B, P, P]
        diff = sf[:, :, None, :] - sf[:, None, :, :]            # [B, P, P, 10] = F_i - F_j
        # Exact subformula containment: F_j <= F_i (j is child of i) and F_i <= F_j (i is child of j)
        j_sub_i = (diff >= -1e-4).all(dim=-1).float() * both
        i_sub_j = (diff <= 1e-4).all(dim=-1).float() * both
        feat = torch.cat(
            [j_sub_i.unsqueeze(-1), i_sub_j.unsqueeze(-1), both.unsqueeze(-1), diff * both.unsqueeze(-1)],
            dim=-1,
        )
        out = self.mlp(feat.to(self.mlp[0].weight.dtype)) * both.unsqueeze(-1).to(self.mlp[0].weight.dtype)
        return out.permute(0, 3, 1, 2).contiguous()


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class MassDiffBias(nn.Module):
    """Per-head attention bias from pairwise |mz_i - mz_j| (captures neutral losses directly)."""

    PERIODS = (18.0106, 17.0265, 27.9949, 43.9898, 2.0157, 1.0, 4.0, 16.0, 64.0, 256.0)

    def __init__(self, n_heads: int, hidden: int = 64):
        super().__init__()
        self.register_buffer("periods", torch.tensor(self.PERIODS, dtype=torch.float32), persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(2 * len(self.PERIODS) + 1, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_heads),
        )

    def forward(self, mz: torch.Tensor) -> torch.Tensor:
        # mz: [B, P] -> [B, n_heads, P, P]
        d = (mz[:, :, None] - mz[:, None, :]).abs()
        ang = 2.0 * math.pi * d[..., None] / self.periods
        feat = torch.cat([ang.sin(), ang.cos(), (d / 1005.0)[..., None]], dim=-1)
        return self.mlp(feat).permute(0, 3, 1, 2).contiguous()


class BiasedPeakBlock(nn.Module):
    """Pre-RMSNorm Transformer block with QK-Norm, pairwise mass bias, and LayerScale."""

    def __init__(self, dim: int, n_heads: int, dropout: float = 0.1, layerscale_init: float = 1e-2):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.dropout = dropout

        self.n1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out = nn.Linear(dim, dim, bias=False)
        self.ls1 = nn.Parameter(torch.full((dim,), layerscale_init))

        self.n2 = RMSNorm(dim)
        ff_hidden = int(round(dim * 8 / 3 / 64) * 64)
        self.w12 = nn.Linear(dim, 2 * ff_hidden, bias=False)
        self.w3 = nn.Linear(ff_hidden, dim, bias=False)
        self.ls2 = nn.Parameter(torch.full((dim,), layerscale_init))

    def forward(
        self,
        x: torch.Tensor,            # [B, P, D]
        bias: torch.Tensor,         # [B, H, P, P]
        peak_mask: torch.Tensor,    # [B, P] True = valid peak
    ) -> torch.Tensor:
        B, P, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, P, self.n_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k.view(B, P, self.n_heads, self.head_dim).transpose(1, 2))
        v = v.view(B, P, self.n_heads, self.head_dim).transpose(1, 2)

        # Strict additive key-padding mask (-inf on padded keys; NEVER finite +1 like MIST bug!)
        attn_bias = bias.to(q.dtype)
        pad_keys = (~peak_mask.bool())[:, None, None, :]  # [B, 1, 1, P]
        attn_bias = attn_bias.masked_fill(pad_keys, torch.finfo(q.dtype).min)

        o = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_bias,
            dropout_p=self.dropout if self.training else 0.0,
        )
        o = self.out(o.transpose(1, 2).reshape(B, P, D))
        x = x + self.ls1 * o

        h2 = self.n2(x)
        g, u = self.w12(h2).chunk(2, dim=-1)
        x = x + self.ls2 * self.w3(F.silu(g) * u)
        # Zero out padded positions strictly so batch padding cannot leak across downstream ops
        return x * peak_mask.unsqueeze(-1).to(x.dtype)


class SpectrumEncoder(nn.Module):
    """High-res Peak-Set Encoder outputting per-peak tokens + Compositional Bridge predictions."""

    def __init__(
        self,
        enc_dim: int = 512,
        out_dim: int = 768,
        n_layers: int = 6,
        n_heads: int = 8,
        dropout: float = 0.1,
        fp_dim: int = 4096,
        use_subform: bool = False,
        use_spec_fp_lora: bool = False,
        spec_fp_lora_rank: int = 32,
        spec_fp_lora_alpha: float = 64.0,
        use_deep_fp_sup: bool = False,
        separate_fp_bridge: bool = False,
    ):
        super().__init__()
        self.enc_dim = enc_dim
        self.out_dim = out_dim
        self.fp_dim = fp_dim
        self.use_subform = use_subform
        self.use_spec_fp_lora = bool(use_spec_fp_lora)
        self.use_deep_fp_sup = use_deep_fp_sup
        self.separate_fp_bridge = separate_fp_bridge
        if separate_fp_bridge and not use_spec_fp_lora:
            raise ValueError("separate_fp_bridge requires use_spec_fp_lora")
        if use_deep_fp_sup and (not use_spec_fp_lora or n_layers < 2):
            raise ValueError("use_deep_fp_sup requires use_spec_fp_lora and at least two blocks")

        self.in_proj = nn.Sequential(
            nn.Linear(PEAK_FEAT_DIM, enc_dim),
            nn.GELU(),
            nn.Linear(enc_dim, enc_dim),
            nn.LayerNorm(enc_dim),  # unit scale entering residual stream
        )
        # Acquisition metadata embeddings (added to every valid peak token + precursor token)
        self.adduct_emb = nn.Embedding(ADDUCT_UNK_ID + 1, enc_dim)
        self.inst_emb = nn.Embedding(INSTRUMENT_UNK_ID + 1, enc_dim)
        self.ce_emb = nn.Embedding(N_CE_BINS, enc_dim)
        self.meta_scale = nn.Parameter(torch.tensor(0.2))

        # Optional Dual-Mode Parent Formula + RDBE Conditioning (strictly gated by has_formula!).
        # When has_formula=False (Mass Retrieval / Unknown-Formula De Novo), uses unk_formula_emb
        # with ZERO dependence on formula_vec (verified by unit test!).
        self.form_elem_proj = nn.Sequential(
            nn.Linear(N_ELEMENTS + 6, enc_dim),  # log1p(counts) + [RDBE/20, H/C, O/C, N/C, heavy/60, has_hetero]
            nn.GELU(),
            nn.Linear(enc_dim, enc_dim),
            nn.LayerNorm(enc_dim),
        )
        self.unk_formula_emb = nn.Parameter(torch.zeros(1, enc_dim))
        self.form_scale = nn.Parameter(torch.tensor(0.3))
        self.form_out_proj = nn.Linear(enc_dim, out_dim, bias=False)
        # Optional per-peak internal exact-mass subformula & neutral-loss projection (strictly gated by has_formula!)
        if use_subform:
            self.subform_proj = nn.Sequential(
                nn.Linear(SUBFORMULA_FEAT_DIM, enc_dim),
                nn.GELU(),
                nn.Linear(enc_dim, enc_dim),
                nn.LayerNorm(enc_dim),
            )
            self.subform_scale = nn.Parameter(torch.tensor(0.35))
        else:
            self.subform_proj = None
            self.subform_scale = None

        self.mass_bias = MassDiffBias(n_heads=n_heads, hidden=64)
        self.subform_dag_bias = SubformDAGBias(n_heads=n_heads, hidden=64) if self.use_spec_fp_lora else None
        self.blocks = nn.ModuleList(
            [BiasedPeakBlock(enc_dim, n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        if self.use_spec_fp_lora:
            from .mol_encoder import DualModeLoRALinear, register_lora_context
            register_lora_context("spec_fp", _SPEC_FP_LORA_ACTIVE)
            for blk in self.blocks:
                blk.qkv = DualModeLoRALinear(blk.qkv, rank=spec_fp_lora_rank, alpha=spec_fp_lora_alpha, dropout=min(0.1, dropout), ctx_name="spec_fp")
                blk.out = DualModeLoRALinear(blk.out, rank=spec_fp_lora_rank, alpha=spec_fp_lora_alpha, dropout=min(0.1, dropout), ctx_name="spec_fp")
                blk.w12 = DualModeLoRALinear(blk.w12, rank=spec_fp_lora_rank, alpha=spec_fp_lora_alpha, dropout=min(0.1, dropout), ctx_name="spec_fp")
                blk.w3 = DualModeLoRALinear(blk.w3, rank=spec_fp_lora_rank, alpha=spec_fp_lora_alpha, dropout=min(0.1, dropout), ctx_name="spec_fp")
        self.final_norm = RMSNorm(enc_dim)
        self.to_out = nn.Linear(enc_dim, out_dim, bias=False)

        # Internal Compositional Bridge Head (replaces external MIST!)
        # Uses 4-head learned peak attention pooling + masked max pooling + precursor token
        # (noise-invariant across synthetic 15-peak and real 128-peak spectra!)
        self.fp_att_queries = nn.Linear(out_dim, 4, bias=False)
        self.fp_fuse = nn.Sequential(
            RMSNorm(out_dim * 7),  # [h_prec, h_max, h_att(4x), h_form_cond]
            nn.Linear(out_dim * 7, out_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            RMSNorm(out_dim * 2),
        )
        self.fp_res = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim * 2, out_dim * 2),
        )
        self.fp_head = nn.Linear(out_dim * 2, fp_dim)
        # The legacy bridge also emits retrieval fp_logits. Keep those weights
        # frozen even after P3 optimization, including consistency-only runs.
        if separate_fp_bridge:
            self.fp_bridge = nn.ModuleDict({
                name: copy.deepcopy(getattr(self, name))
                for name in ("fp_att_queries", "form_out_proj", "fp_fuse", "fp_res", "fp_head")
            })
        # Internal Formula Count Head (predicts continuous soft counts + presence per element)
        self.formula_count_head = nn.Sequential(
            RMSNorm(out_dim),
            nn.Linear(out_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, N_ELEMENTS),
        )
        # Internal SAFE length predictor (mean, log_std)
        self.length_head = nn.Sequential(
            RMSNorm(out_dim),
            nn.Linear(out_dim, out_dim // 2),
            nn.GELU(),
            nn.Linear(out_dim // 2, 2),
        )
        if use_deep_fp_sup:
            l1 = max(0, n_layers // 3 - 1)
            l2 = max(l1 + 1, (2 * n_layers) // 3 - 1)
            self.fp_tap_layers = (l1, l2)
            # Preserve the initialization of all downstream UniMS2 modules.
            with torch.random.fork_rng(devices=[]):
                self.aux_fp_heads = nn.ModuleList(
                    nn.Sequential(RMSNorm(enc_dim), nn.Linear(enc_dim, fp_dim))
                    for _ in self.fp_tap_layers
                )
                self.deep_fp_skip = nn.Linear(enc_dim * 2, out_dim * 2)
                nn.init.zeros_(self.deep_fp_skip.weight)
                nn.init.zeros_(self.deep_fp_skip.bias)

    def _encode_formula_cond(
        self,
        B: int,
        device: torch.device,
        dtype: torch.dtype,
        formula_vec: Optional[torch.Tensor],
        has_formula: Optional[torch.Tensor],
    ) -> torch.Tensor:
        unk = self.unk_formula_emb.to(dtype).expand(B, -1)
        if formula_vec is None or has_formula is None:
            return unk
        hf = has_formula.bool()
        if not hf.any():
            return unk
        # Mask formula_vec to zero on rows where has_formula=False BEFORE any math (zero leakage!)
        fv = formula_vec.float() * hf.unsqueeze(-1).float()  # [B, N_ELEMENTS]
        c = fv[:, ELEMENT_TO_ID["C"]]
        h = fv[:, ELEMENT_TO_ID["H"]]
        n = fv[:, ELEMENT_TO_ID["N"]]
        o = fv[:, ELEMENT_TO_ID["O"]]
        p = fv[:, ELEMENT_TO_ID["P"]]
        hal = fv[:, ELEMENT_TO_ID["F"]] + fv[:, ELEMENT_TO_ID["Cl"]] + fv[:, ELEMENT_TO_ID["Br"]] + fv[:, ELEMENT_TO_ID["I"]]
        rdbe = c - 0.5 * (h + hal) + 0.5 * (n + p) + 1.0
        heavy = fv.sum(dim=-1) - h
        c_safe = c.clamp(min=1.0)
        scalars = torch.stack(
            [
                rdbe / 20.0,
                (h / c_safe).clamp(0.0, 4.0) / 4.0,
                (o / c_safe).clamp(0.0, 2.0) / 2.0,
                (n / c_safe).clamp(0.0, 2.0) / 2.0,
                heavy / 60.0,
                ((fv[:, ELEMENT_TO_ID["S"]] + p + hal) > 0.5).float(),
            ],
            dim=-1,
        )
        feat = torch.cat([torch.log1p(fv.clamp(min=0.0)) / 4.0, scalars], dim=-1).to(dtype)
        f_emb = self.form_elem_proj(feat).to(dtype)
        return torch.where(hf.unsqueeze(-1), f_emb, unk)

    def forward(
        self,
        peak_feats: torch.Tensor,   # [B, P, PEAK_FEAT_DIM]
        peak_mz: torch.Tensor,      # [B, P]
        peak_mask: torch.Tensor,    # [B, P] bool, True = valid peak (token 0 = precursor)
        adduct_id: torch.Tensor,    # [B] long
        inst_id: torch.Tensor,      # [B] long
        ce_bin: torch.Tensor,       # [B] long
        formula_vec: Optional[torch.Tensor] = None,   # [B, N_ELEMENTS] optional known formula
        has_formula: Optional[torch.Tensor] = None,   # [B] bool (STRICTLY False on Mass / Unknown tracks!)
        subform_feats: Optional[torch.Tensor] = None, # [B, P, SUBFORMULA_FEAT_DIM] optional per-peak exact subformulas
    ) -> Dict[str, torch.Tensor | list[torch.Tensor]]:
        B = peak_feats.shape[0]
        meta = (
            self.adduct_emb(adduct_id)
            + self.inst_emb(inst_id)
            + self.ce_emb(ce_bin)
        )  # [B, enc_dim]
        f_cond = self._encode_formula_cond(B, peak_feats.device, meta.dtype, formula_vec, has_formula)
        x = self.in_proj(peak_feats) + self.meta_scale * meta.unsqueeze(1) + self.form_scale * f_cond.unsqueeze(1)
        if self.subform_proj is not None and subform_feats is not None and has_formula is not None:
            hf_gate = has_formula.bool()[:, None, None].to(x.dtype)
            # Zero out subform_feats BEFORE projection on rows where has_formula=False (exact 0.0 leakage!)
            sf_clean = subform_feats.to(x.dtype) * hf_gate
            x = x + self.subform_scale * self.subform_proj(sf_clean).to(x.dtype) * hf_gate
        x = x * peak_mask.unsqueeze(-1).to(x.dtype)

        bias = self.mass_bias(peak_mz)
        if (
            self.subform_dag_bias is not None
            and _SPEC_FP_LORA_ACTIVE.get()
            and subform_feats is not None
            and has_formula is not None
            and bool(has_formula.any().item())
        ):
            bias = bias + self.subform_dag_bias(subform_feats, has_formula).to(bias.dtype)
        deep = self.use_deep_fp_sup and _SPEC_FP_LORA_ACTIVE.get()
        if deep:
            pools = []
            mask = peak_mask.unsqueeze(-1)
            count = mask.sum(1).clamp_min(1)
        for i, blk in enumerate(self.blocks):
            x = blk(x, bias, peak_mask)
            if deep and i in self.fp_tap_layers:
                pools.append((x * mask).sum(1) / count)

        h_enc = self.final_norm(x)
        h_peaks = self.to_out(h_enc) * peak_mask.unsqueeze(-1).to(x.dtype)  # [B, P, out_dim]

        # Global summary: precursor token (index 0) + mean over valid peaks
        denom = peak_mask.sum(dim=1, keepdim=True).clamp(min=1).to(h_peaks.dtype)
        h_mean = h_peaks.sum(dim=1) / denom
        h_global = 0.5 * (h_peaks[:, 0, :] + h_mean)

        # Noise-invariant 4-head attention + masked max pooling + formula condition for Compositional FP Bridge
        bridge = self.fp_bridge if self.separate_fp_bridge and _SPEC_FP_LORA_ACTIVE.get() else self
        att_logits = bridge.fp_att_queries(h_peaks).float()  # [B, P, 4]
        att_logits = att_logits.masked_fill(~peak_mask.unsqueeze(-1), -1e4)
        att_w = F.softmax(att_logits, dim=1).to(h_peaks.dtype)  # [B, P, 4]
        h_att = torch.einsum("bpk,bpd->bkd", att_w, h_peaks).reshape(B, -1)  # [B, 4*D]
        h_max = h_peaks.float().masked_fill(~peak_mask.unsqueeze(-1), -1e4).max(dim=1).values.to(h_peaks.dtype)
        h_form_out = bridge.form_out_proj(f_cond.to(h_peaks.dtype))
        fp_in = torch.cat([h_peaks[:, 0, :], h_max, h_att, h_form_out], dim=-1)  # [B, 7*D]
        fp_h = bridge.fp_fuse(fp_in)
        if deep:
            fp_h = fp_h + self.deep_fp_skip(torch.cat(pools, dim=-1))
        fp_h = fp_h + bridge.fp_res(fp_h)
        fp_logits = bridge.fp_head(fp_h)                    # [B, fp_dim]
        formula_pred = F.softplus(self.formula_count_head(h_global))  # [B, N_ELEMENTS]
        len_params = self.length_head(h_global)             # [B, 2]

        out = {
            "peak_emb": h_peaks,
            "global_emb": h_global,
            "fp_logits": fp_logits,
            "formula_pred": formula_pred,
            "length_mean": F.softplus(len_params[:, 0]),
            "length_log_std": len_params[:, 1].clamp(-2.0, 4.0),
        }
        if deep and self.training:
            out["aux_fp_logits"] = [head(p) for head, p in zip(self.aux_fp_heads, pools)]
        return out


ExactMassPeakTransformer = SpectrumEncoder
