"""Unified Molecular Backbone & Observed Molecule Atom Encoder (strictly spectrum-blind!).

Supports:
- 2D molecular graph featurization (atom features + shortest-path distance + bond-type bias).
- Shared Bidirectional Transformer Trunk (`SharedChemTrunk`) used by BOTH observed molecule
  encoding (Retrieval + Simulation) AND SAFE MDLM generation (controlled `--shared-trunk` flag
  enables the decisive Shared vs Unshared ablation in Phase 3!).
- Strictly zero-masks padded atoms so batch-size-1 == mixed-length batch numerically!
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem

from ..constants import ADDUCT_UNK_ID, INSTRUMENT_UNK_ID, N_CE_BINS
from .spec_encoder import RMSNorm

MAX_ATOMIC_NUM = 100
MAX_SPD = 8  # shortest-path distances clipped to 0..8, 9 = unreachable/disconnected
N_BOND_TYPES = 6  # 0=none, 1=single, 2=double, 3=triple, 4=aromatic, 5=other

ATOM_FEAT_DIM = 22  # continuous/binary atom features (excluding atomic_num embedding)


def featurize_mol_graph(mol: Chem.Mol) -> Dict[str, np.ndarray]:
    """Extract deterministic, SMILES-spelling-invariant 2D molecular graph features.

    Canonicalizes connectivity-only SMILES and reparses before extracting atom features so
    equivalent spellings (e.g. `CCO` vs `[CH3][CH2][OH]`) yield bit-identical feature tensors!
    """
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Empty molecule")
    # Strict connectivity-only canonicalization eliminates SMILES-spelling & atom-order shortcuts!
    canon_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    cmol = Chem.MolFromSmiles(canon_smi)
    if cmol is not None and cmol.GetNumAtoms() > 0:
        mol = cmol
    n = mol.GetNumAtoms()
    if n == 0:
        raise ValueError("Empty molecule")

    atomic_nums = np.zeros(n, dtype=np.int64)
    atom_feats = np.zeros((n, ATOM_FEAT_DIM), dtype=np.float32)
    ring_info = mol.GetRingInfo()

    hyb_map = {
        Chem.rdchem.HybridizationType.SP: 0,
        Chem.rdchem.HybridizationType.SP2: 1,
        Chem.rdchem.HybridizationType.SP3: 2,
        Chem.rdchem.HybridizationType.SP3D: 3,
        Chem.rdchem.HybridizationType.SP3D2: 4,
    }

    for i, atom in enumerate(mol.GetAtoms()):
        z = min(atom.GetAtomicNum(), MAX_ATOMIC_NUM - 1)
        atomic_nums[i] = z
        deg = min(atom.GetTotalDegree(), 6)
        fc = np.clip(atom.GetFormalCharge(), -2, 2)
        nh = min(atom.GetTotalNumHs(), 4)
        hyb = hyb_map.get(atom.GetHybridization(), 5)

        f = atom_feats[i]
        f[0] = deg / 6.0
        f[1] = fc / 2.0
        f[2] = nh / 4.0
        f[3] = 1.0 if atom.GetIsAromatic() else 0.0
        f[4] = 1.0 if atom.IsInRing() else 0.0
        f[5 + hyb] = 1.0  # indices 5..10 (6 dims)
        for k, rsize in enumerate((3, 4, 5, 6, 7, 8)):
            f[11 + k] = 1.0 if ring_info.IsAtomInRingOfSize(i, rsize) else 0.0
        f[17] = atom.GetMass() / 127.0
        f[18] = float(atom.GetNumRadicalElectrons())
        f[19] = 1.0 if (z in (7, 8, 9, 15, 16, 17, 35, 53)) else 0.0  # heteroatom flag
        # Use strictly spelling-invariant TotalNumHs & TotalValence (NEVER implicit/explicit valence!)
        f[20] = 1.0 if atom.GetTotalNumHs() > 0 else 0.0
        f[21] = min(atom.GetTotalValence(), 6) / 6.0

    # Shortest-path distance matrix (RDKit C++ Floyd-Warshall — microseconds!)
    dm = Chem.GetDistanceMatrix(mol)
    spd = np.full((n, n), MAX_SPD + 1, dtype=np.int64)
    finite = dm < 1e6
    spd[finite] = np.minimum(dm[finite].astype(np.int64), MAX_SPD)

    # Bond-type adjacency matrix
    bond_mat = np.zeros((n, n), dtype=np.int64)
    bt_map = {
        Chem.rdchem.BondType.SINGLE: 1,
        Chem.rdchem.BondType.DOUBLE: 2,
        Chem.rdchem.BondType.TRIPLE: 3,
        Chem.rdchem.BondType.AROMATIC: 4,
    }
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bt = bt_map.get(bond.GetBondType(), 5)
        bond_mat[u, v] = bt
        bond_mat[v, u] = bt

    return {
        "atomic_nums": atomic_nums,
        "atom_feats": atom_feats,
        "spd": spd,
        "bond_mat": bond_mat,
    }


def collate_mol_graphs(graphs: list[Dict[str, np.ndarray]]) -> Dict[str, torch.Tensor]:
    B = len(graphs)
    max_a = max(len(g["atomic_nums"]) for g in graphs)
    atomic_nums = torch.zeros((B, max_a), dtype=torch.long)
    atom_feats = torch.zeros((B, max_a, ATOM_FEAT_DIM), dtype=torch.float32)
    spd = torch.full((B, max_a, max_a), MAX_SPD + 1, dtype=torch.long)
    bond_mat = torch.zeros((B, max_a, max_a), dtype=torch.long)
    atom_mask = torch.zeros((B, max_a), dtype=torch.bool)

    for i, g in enumerate(graphs):
        n = len(g["atomic_nums"])
        atomic_nums[i, :n] = torch.from_numpy(g["atomic_nums"])
        atom_feats[i, :n] = torch.from_numpy(g["atom_feats"])
        spd[i, :n, :n] = torch.from_numpy(g["spd"])
        bond_mat[i, :n, :n] = torch.from_numpy(g["bond_mat"])
        atom_mask[i, :n] = True

    return {
        "atomic_nums": atomic_nums,
        "atom_feats": atom_feats,
        "spd": spd,
        "bond_mat": bond_mat,
        "atom_mask": atom_mask,
    }


class SharedTransformerLayer(nn.Module):
    """Bidirectional Transformer layer supporting optional graph attention bias & optional cross-attention."""

    def __init__(self, dim: int, n_heads: int, dropout: float = 0.1, enable_cross_attn: bool = False):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.dropout = dropout
        self.enable_cross_attn = enable_cross_attn

        self.n1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim, bias=False)

        if enable_cross_attn:
            # Branch 1: Compositional conditioning (Formula + Substructure Bridge)
            self.cn1 = RMSNorm(dim)
            self.cq1 = nn.Linear(dim, dim, bias=False)
            self.ckv1 = nn.Linear(dim, 2 * dim, bias=False)
            self.cq1_norm = RMSNorm(self.head_dim)
            self.ck1_norm = RMSNorm(self.head_dim)
            self.cproj1 = nn.Linear(dim, dim, bias=False)

            # Branch 2: Zero-initialized gated live per-peak spectral cross-attention!
            self.cn2 = RMSNorm(dim)
            self.cq2 = nn.Linear(dim, dim, bias=False)
            self.ckv2 = nn.Linear(dim, 2 * dim, bias=False)
            self.cq2_norm = RMSNorm(self.head_dim)
            self.ck2_norm = RMSNorm(self.head_dim)
            self.cproj2 = nn.Linear(dim, dim, bias=False)
            self.peak_gate = nn.Parameter(torch.zeros(1))

        self.n2 = RMSNorm(dim)
        ff_hidden = int(round(dim * 8 / 3 / 64) * 64)
        self.w12 = nn.Linear(dim, 2 * ff_hidden, bias=False)
        self.w3 = nn.Linear(ff_hidden, dim, bias=False)

    def _cross_attn(
        self,
        x: torch.Tensor,
        ctx: torch.Tensor,
        ctx_mask: torch.Tensor,
        norm: nn.Module,
        q_lin: nn.Module,
        kv_lin: nn.Module,
        q_norm: nn.Module,
        k_norm: nn.Module,
        out_lin: nn.Module,
    ) -> torch.Tensor:
        B, L, D = x.shape
        C = ctx.shape[1]
        q = q_norm(q_lin(norm(x)).view(B, L, self.n_heads, self.head_dim).transpose(1, 2))
        k, v = kv_lin(ctx).chunk(2, dim=-1)
        k = k_norm(k.view(B, C, self.n_heads, self.head_dim).transpose(1, 2))
        v = v.view(B, C, self.n_heads, self.head_dim).transpose(1, 2)

        # Safe key-padding mask (if any row has 0 valid ctx tokens, unmask col 0 and zero output)
        has_any = ctx_mask.any(dim=1)  # [B]
        safe_mask = ctx_mask.clone()
        safe_mask[~has_any, 0] = True
        attn_bias = torch.zeros((B, 1, 1, C), dtype=q.dtype, device=q.device)
        attn_bias = attn_bias.masked_fill(~safe_mask[:, None, None, :], torch.finfo(q.dtype).min)

        o = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_bias,
            dropout_p=self.dropout if self.training else 0.0,
        )
        o = out_lin(o.transpose(1, 2).reshape(B, L, D))
        return o * has_any[:, None, None].to(o.dtype)

    def forward(
        self,
        x: torch.Tensor,                               # [B, L, D]
        token_mask: torch.Tensor,                      # [B, L] bool, True = valid
        attn_bias: Optional[torch.Tensor] = None,      # [B, H, L, L] optional (e.g. graph bias)
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        cond_ctx: Optional[torch.Tensor] = None,       # [B, C1, D] formula+bridge
        cond_mask: Optional[torch.Tensor] = None,      # [B, C1] bool
        peak_ctx: Optional[torch.Tensor] = None,       # [B, P, D] live per-peak tokens
        peak_mask: Optional[torch.Tensor] = None,      # [B, P] bool
        causal: bool = False,                          # True for Causal Autoregressive SMILES decoding
    ) -> torch.Tensor:
        B, L, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2))
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        if rope_cos is not None and rope_sin is not None:
            q = _apply_rope(q, rope_cos, rope_sin)
            k = _apply_rope(k, rope_cos, rope_sin)

        pad_keys = (~token_mask.bool())[:, None, None, :]  # [B, 1, 1, L]
        if attn_bias is not None:
            bias = attn_bias.to(q.dtype).masked_fill(pad_keys, torch.finfo(q.dtype).min)
        else:
            bias = torch.zeros((B, 1, 1, L), dtype=q.dtype, device=q.device)
            bias = bias.masked_fill(pad_keys, torch.finfo(q.dtype).min)
        if causal:
            c_mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=q.device), diagonal=1)
            bias = bias.masked_fill(c_mask[None, None, :, :], torch.finfo(q.dtype).min)

        o = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=bias,
            dropout_p=self.dropout if self.training else 0.0,
        )
        x = x + self.proj(o.transpose(1, 2).reshape(B, L, D))

        if self.enable_cross_attn and cond_ctx is not None and cond_mask is not None:
            x = x + self._cross_attn(
                x, cond_ctx, cond_mask,
                self.cn1, self.cq1, self.ckv1, self.cq1_norm, self.ck1_norm, self.cproj1,
            )
        if self.enable_cross_attn and peak_ctx is not None and peak_mask is not None:
            gate = torch.tanh(self.peak_gate)
            x = x + gate * self._cross_attn(
                x, peak_ctx, peak_mask,
                self.cn2, self.cq2, self.ckv2, self.cq2_norm, self.ck2_norm, self.cproj2,
            )

        h2 = self.n2(x)
        g, u = self.w12(h2).chunk(2, dim=-1)
        x = x + self.w3(F.silu(g) * u)
        return x * token_mask.unsqueeze(-1).to(x.dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, Dh], cos/sin: [1, 1, L, Dh//2]
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack([out1, out2], dim=-1).flatten(-2)


class SharedChemTrunk(nn.Module):
    """Unified Transformer Trunk shared between Graph Atom Encoding and SAFE MDLM Decoding."""

    def __init__(
        self,
        dim: int = 768,
        n_layers: int = 12,
        n_heads: int = 12,
        dropout: float = 0.1,
        enable_cross_attn: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.layers = nn.ModuleList(
            [SharedTransformerLayer(dim, n_heads, dropout=dropout, enable_cross_attn=enable_cross_attn)
             for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(dim)

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        attn_bias: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        cond_ctx: Optional[torch.Tensor] = None,
        cond_mask: Optional[torch.Tensor] = None,
        peak_ctx: Optional[torch.Tensor] = None,
        peak_mask: Optional[torch.Tensor] = None,
        causal: bool = False,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(
                x, token_mask,
                attn_bias=attn_bias,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                cond_ctx=cond_ctx,
                cond_mask=cond_mask,
                peak_ctx=peak_ctx,
                peak_mask=peak_mask,
                causal=causal,
            )
        return self.final_norm(x) * token_mask.unsqueeze(-1).to(x.dtype)

    @torch.no_grad()
    def prepare_kv_cache(
        self,
        batch_size: int,
        max_seq_len: int,
        cond_ctx: Optional[torch.Tensor] = None,
        cond_mask: Optional[torch.Tensor] = None,
        peak_ctx: Optional[torch.Tensor] = None,
        peak_mask: Optional[torch.Tensor] = None,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> Dict[str, object]:
        """Pre-allocate self-attention KV cache and precompute static Cross-Attention K/V projections once!

        Supports broadcastable batch-size-1 `cond_ctx` or `peak_ctx` (expanded zero-copy per step).
        """
        dev = device if device is not None else next(self.parameters()).device
        if dtype is None:
            if dev.type == "cuda" and torch.is_autocast_enabled():
                dtype = torch.get_autocast_dtype("cuda")
            elif cond_ctx is not None:
                dtype = cond_ctx.dtype
            else:
                dtype = next(self.parameters()).dtype
        H = self.n_heads
        Dh = self.dim // H
        L_n = len(self.layers)

        self_k = torch.zeros((L_n, batch_size, H, max_seq_len, Dh), dtype=dtype, device=dev)
        self_v = torch.zeros((L_n, batch_size, H, max_seq_len, Dh), dtype=dtype, device=dev)
        self_valid = torch.zeros((batch_size, max_seq_len), dtype=torch.bool, device=dev)

        def _precompute_cross(ctx: torch.Tensor, mask: torch.Tensor, attr_kv: str, attr_kn: str):
            Bc, C, _ = ctx.shape
            if C == 0:
                return None
            has_any = mask.any(dim=1)  # [Bc]
            safe_mask = mask.clone()
            safe_mask[~has_any, 0] = True
            attn_bias = torch.zeros((Bc, 1, 1, C), dtype=dtype, device=dev)
            attn_bias = attn_bias.masked_fill(~safe_mask[:, None, None, :], torch.finfo(dtype).min)
            ha_scale = has_any[:, None, None].to(dtype)
            per_layer = []
            for layer in self.layers:
                if not layer.enable_cross_attn:
                    per_layer.append(None)
                    continue
                kv_lin = getattr(layer, attr_kv)
                k_norm = getattr(layer, attr_kn)
                k, v = kv_lin(ctx).chunk(2, dim=-1)
                k = k_norm(k.view(Bc, C, H, Dh).transpose(1, 2)).to(dtype)
                v = v.view(Bc, C, H, Dh).transpose(1, 2).to(dtype)
                per_layer.append((k, v, attn_bias, ha_scale))
            return per_layer

        c1 = _precompute_cross(cond_ctx, cond_mask, "ckv1", "ck1_norm") if (cond_ctx is not None and cond_mask is not None) else None
        c2 = _precompute_cross(peak_ctx, peak_mask, "ckv2", "ck2_norm") if (peak_ctx is not None and peak_mask is not None) else None
        return {
            "self_k": self_k,
            "self_v": self_v,
            "self_valid": self_valid,
            "c1": c1,
            "c2": c2,
        }

    @torch.no_grad()
    def reorder_kv_cache(self, cache: Dict[str, object], beam_idx: torch.Tensor) -> None:
        """Reorder (or expand `1 -> K`) self-attention KV cache along batch dimension for beam search."""
        cache["self_k"] = cache["self_k"][:, beam_idx].contiguous()
        cache["self_v"] = cache["self_v"][:, beam_idx].contiguous()
        cache["self_valid"] = cache["self_valid"][beam_idx].contiguous()
        # Cross-attn caches stay broadcastable if Bc==1; reorder only if Bc > 1
        for key in ("c1", "c2"):
            lst = cache.get(key)
            if lst is not None:
                new_lst = []
                for item in lst:
                    if item is None:
                        new_lst.append(None)
                    else:
                        k, v, b, ha = item
                        new_lst.append((
                            k[beam_idx] if k.shape[0] > 1 else k,
                            v[beam_idx] if v.shape[0] > 1 else v,
                            b[beam_idx] if b.shape[0] > 1 else b,
                            ha[beam_idx] if ha.shape[0] > 1 else ha,
                        ))
                cache[key] = new_lst

    @torch.no_grad()
    def forward_step(
        self,
        x_step: torch.Tensor,          # [B, 1, D]
        step_valid: torch.Tensor,      # [B] bool
        pos: int,
        rope_cos_pos: torch.Tensor,    # [1, 1, 1, Dh//2]
        rope_sin_pos: torch.Tensor,    # [1, 1, 1, Dh//2]
        cache: Dict[str, object],
    ) -> torch.Tensor:
        """Single-token cached causal step mathematically identical to `forward(..., causal=True)[:, pos:pos+1]`."""
        B, _, D = x_step.shape
        H = self.n_heads
        Dh = self.dim // H
        x = x_step

        self_valid: torch.Tensor = cache["self_valid"]
        self_valid[:, pos] = step_valid
        valid_pref = self_valid[:, : pos + 1]  # [B, pos+1]
        pad_keys = (~valid_pref)[:, None, None, :]
        # Guard against hypothetical all-False prefix (never happens with BOS at pos=0, still safe!)
        has_pref = valid_pref.any(dim=1)
        if not bool(has_pref.all().item()):
            pad_keys = pad_keys.clone()
            pad_keys[~has_pref, :, :, 0] = False
        self_bias = torch.zeros((B, 1, 1, pos + 1), dtype=x.dtype, device=x.device)
        self_bias = self_bias.masked_fill(pad_keys, torch.finfo(x.dtype).min)

        self_k: torch.Tensor = cache["self_k"]
        self_v: torch.Tensor = cache["self_v"]
        c1 = cache["c1"]
        c2 = cache["c2"]
        sv_f = step_valid[:, None, None].to(x.dtype)

        for li, layer in enumerate(self.layers):
            h = layer.n1(x)
            q, k, v = layer.qkv(h).chunk(3, dim=-1)
            q = layer.q_norm(q.view(B, 1, H, Dh).transpose(1, 2))
            k = layer.k_norm(k.view(B, 1, H, Dh).transpose(1, 2))
            v = v.view(B, 1, H, Dh).transpose(1, 2)

            q = _apply_rope(q, rope_cos_pos, rope_sin_pos)
            k = _apply_rope(k, rope_cos_pos, rope_sin_pos)

            self_k[li, :, :, pos : pos + 1, :] = k.to(self_k.dtype)
            self_v[li, :, :, pos : pos + 1, :] = v.to(self_v.dtype)

            k_all = self_k[li, :, :, : pos + 1, :].to(q.dtype)
            v_all = self_v[li, :, :, : pos + 1, :].to(q.dtype)
            o = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=self_bias.to(q.dtype), dropout_p=0.0)
            x = x + layer.proj(o.transpose(1, 2).reshape(B, 1, D))

            if layer.enable_cross_attn and c1 is not None and c1[li] is not None:
                k1, v1, b1, ha1 = c1[li]
                bc1 = k1.shape[0]
                if bc1 == 1 and B > 1 and b1.shape[0] == 1:
                    q1 = layer.cq1_norm(layer.cq1(layer.cn1(x)).view(1, B, H, Dh).transpose(1, 2))
                    o1 = F.scaled_dot_product_attention(q1, k1.to(q1.dtype), v1.to(q1.dtype), attn_mask=b1.to(q1.dtype), dropout_p=0.0)
                    o1 = o1.transpose(1, 2).reshape(B, 1, D)
                    ha1_eff = ha1.expand(B, -1, -1).to(x.dtype)
                elif bc1 < B and (B % bc1 == 0) and b1.shape[0] == bc1:
                    g1 = B // bc1
                    q1 = layer.cq1_norm(layer.cq1(layer.cn1(x)).view(bc1, g1, H, Dh).transpose(1, 2))
                    o1 = F.scaled_dot_product_attention(q1, k1.to(q1.dtype), v1.to(q1.dtype), attn_mask=b1.to(q1.dtype), dropout_p=0.0)
                    o1 = o1.transpose(1, 2).reshape(B, 1, D)
                    ha1_eff = (ha1.repeat_interleave(g1, dim=0) if ha1.shape[0] == bc1 else ha1).to(x.dtype)
                else:
                    if bc1 == 1 and B > 1:
                        k1 = k1.expand(B, -1, -1, -1)
                        v1 = v1.expand(B, -1, -1, -1)
                    if b1.shape[0] == 1 and B > 1:
                        b1 = b1.expand(B, -1, -1, -1)
                    ha1_eff = (ha1.expand(B, -1, -1) if ha1.shape[0] == 1 and B > 1 else ha1).to(x.dtype)
                    q1 = layer.cq1_norm(layer.cq1(layer.cn1(x)).view(B, 1, H, Dh).transpose(1, 2))
                    o1 = F.scaled_dot_product_attention(q1, k1.to(q1.dtype), v1.to(q1.dtype), attn_mask=b1.to(q1.dtype), dropout_p=0.0)
                    o1 = o1.transpose(1, 2).reshape(B, 1, D)
                x = x + layer.cproj1(o1) * ha1_eff

            if layer.enable_cross_attn and c2 is not None and c2[li] is not None:
                k2, v2, b2, ha2 = c2[li]
                bc2 = k2.shape[0]
                if bc2 == 1 and B > 1 and b2.shape[0] == 1:
                    q2 = layer.cq2_norm(layer.cq2(layer.cn2(x)).view(1, B, H, Dh).transpose(1, 2))
                    o2 = F.scaled_dot_product_attention(q2, k2.to(q2.dtype), v2.to(q2.dtype), attn_mask=b2.to(q2.dtype), dropout_p=0.0)
                    o2 = o2.transpose(1, 2).reshape(B, 1, D)
                    ha2_eff = ha2.expand(B, -1, -1).to(x.dtype)
                elif bc2 < B and (B % bc2 == 0) and b2.shape[0] == bc2:
                    g2 = B // bc2
                    q2 = layer.cq2_norm(layer.cq2(layer.cn2(x)).view(bc2, g2, H, Dh).transpose(1, 2))
                    o2 = F.scaled_dot_product_attention(q2, k2.to(q2.dtype), v2.to(q2.dtype), attn_mask=b2.to(q2.dtype), dropout_p=0.0)
                    o2 = o2.transpose(1, 2).reshape(B, 1, D)
                    ha2_eff = (ha2.repeat_interleave(g2, dim=0) if ha2.shape[0] == bc2 else ha2).to(x.dtype)
                else:
                    if bc2 == 1 and B > 1:
                        k2 = k2.expand(B, -1, -1, -1)
                        v2 = v2.expand(B, -1, -1, -1)
                    if b2.shape[0] == 1 and B > 1:
                        b2 = b2.expand(B, -1, -1, -1)
                    ha2_eff = (ha2.expand(B, -1, -1) if ha2.shape[0] == 1 and B > 1 else ha2).to(x.dtype)
                    q2 = layer.cq2_norm(layer.cq2(layer.cn2(x)).view(B, 1, H, Dh).transpose(1, 2))
                    o2 = F.scaled_dot_product_attention(q2, k2.to(q2.dtype), v2.to(q2.dtype), attn_mask=b2.to(q2.dtype), dropout_p=0.0)
                    o2 = o2.transpose(1, 2).reshape(B, 1, D)
                x = x + torch.tanh(layer.peak_gate) * (layer.cproj2(o2) * ha2_eff)

            h2 = layer.n2(x)
            g, u = layer.w12(h2).chunk(2, dim=-1)
            x = x + layer.w3(F.silu(g) * u)
            x = x * sv_f

        return self.final_norm(x) * sv_f


class MolGraphAdapter(nn.Module):
    """2D Graph Adapter (atom + bond + shortest-path bias) feeding into SharedChemTrunk.

    Strictly molecule-only during Retrieval (cond=None); optionally takes acquisition condition
    (adduct, instrument, CE) during Spectrum Simulation!
    """

    def __init__(self, dim: int = 768, n_heads: int = 12):
        super().__init__()
        self.atom_num_emb = nn.Embedding(MAX_ATOMIC_NUM, dim)
        self.atom_feat_proj = nn.Linear(ATOM_FEAT_DIM, dim, bias=False)
        self.in_norm = nn.LayerNorm(dim)

        self.spd_bias = nn.Embedding(MAX_SPD + 2, n_heads)
        self.bond_bias = nn.Embedding(N_BOND_TYPES, n_heads)

        # Optional acquisition metadata conditioning (used ONLY for Simulation, never Retrieval!)
        self.adduct_emb = nn.Embedding(ADDUCT_UNK_ID + 1, dim)
        self.inst_emb = nn.Embedding(INSTRUMENT_UNK_ID + 1, dim)
        self.ce_emb = nn.Embedding(N_CE_BINS, dim)
        self.cond_scale = nn.Parameter(torch.tensor(0.2))

    def encode(
        self,
        trunk: SharedChemTrunk,
        atomic_nums: torch.Tensor,     # [B, A]
        atom_feats: torch.Tensor,      # [B, A, ATOM_FEAT_DIM]
        spd: torch.Tensor,             # [B, A, A]
        bond_mat: torch.Tensor,        # [B, A, A]
        atom_mask: torch.Tensor,       # [B, A] bool
        adduct_id: Optional[torch.Tensor] = None,
        inst_id: Optional[torch.Tensor] = None,
        ce_bin: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (atom_emb [B, A, D], global_mol_emb [B, D])."""
        x = self.in_norm(self.atom_num_emb(atomic_nums) + self.atom_feat_proj(atom_feats))
        if adduct_id is not None and inst_id is not None and ce_bin is not None:
            cond = self.adduct_emb(adduct_id) + self.inst_emb(inst_id) + self.ce_emb(ce_bin)
            x = x + self.cond_scale * cond.unsqueeze(1)
        x = x * atom_mask.unsqueeze(-1).to(x.dtype)

        bias = (self.spd_bias(spd) + self.bond_bias(bond_mat)).permute(0, 3, 1, 2).contiguous()
        h = trunk(x, atom_mask, attn_bias=bias)  # [B, A, D]

        denom = atom_mask.sum(dim=1, keepdim=True).clamp(min=1).to(h.dtype)
        h_global = h.sum(dim=1) / denom
        return h, h_global


_SIM_LORA_ACTIVE: ContextVar[bool] = ContextVar("_SIM_LORA_ACTIVE", default=False)
_LORA_CTX_REGISTRY: Dict[str, ContextVar[bool]] = {"sim": _SIM_LORA_ACTIVE}


def register_lora_context(name: str, ctx_var: ContextVar[bool]) -> None:
    _LORA_CTX_REGISTRY[name] = ctx_var


class DualModeLoRALinear(nn.Module):
    """Task-toggleable LoRA wrapper for zero-interference bidirectional task specialization.

    Stores ONLY a pickle/deepcopy-safe `ctx_name` key looking up a thread/async-safe `ContextVar`.
    When inactive, returns `self.base(x)` BIT-FOR-BIT identically to the unwrapped layer.
    """

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 32,
        alpha: float = 64.0,
        dropout: float = 0.05,
        ctx_name: str = "sim",
    ):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(rank)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.ctx_name = str(ctx_name)
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        ctx = _LORA_CTX_REGISTRY.get(self.ctx_name)
        if ctx is None or not ctx.get():
            return out
        delta = F.linear(F.linear(self.drop(x), self.lora_a.to(x.dtype)), self.lora_b.to(x.dtype))
        return out + self.scale * delta


def inject_sim_lora_into_mol_trunk(
    mol_trunk: SharedChemTrunk,
    rank: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.05,
    adapt_ffn: bool = True,
) -> int:
    """Wrap `mol_trunk` attention (+ optional FFN) linears with toggleable DualModeLoRALinear."""
    n_wrapped = 0
    for layer in mol_trunk.layers:
        if not isinstance(layer.qkv, DualModeLoRALinear):
            layer.qkv = DualModeLoRALinear(layer.qkv, rank=rank, alpha=alpha, dropout=dropout)
            n_wrapped += 1
        if not isinstance(layer.proj, DualModeLoRALinear):
            layer.proj = DualModeLoRALinear(layer.proj, rank=rank, alpha=alpha, dropout=dropout)
            n_wrapped += 1
        if adapt_ffn:
            if not isinstance(layer.w12, DualModeLoRALinear):
                layer.w12 = DualModeLoRALinear(layer.w12, rank=rank, alpha=alpha, dropout=dropout)
                n_wrapped += 1
            if not isinstance(layer.w3, DualModeLoRALinear):
                layer.w3 = DualModeLoRALinear(layer.w3, rank=rank, alpha=alpha, dropout=dropout)
                n_wrapped += 1
    return n_wrapped


@contextmanager
def sim_lora_context(mol_trunk: Optional[nn.Module], enabled: bool):
    """Token-restored ContextVar toggle for DualModeLoRALinear (safe across nested/overlapping calls)."""
    tok = _SIM_LORA_ACTIVE.set(bool(enabled))
    try:
        yield
    finally:
        _SIM_LORA_ACTIVE.reset(tok)
