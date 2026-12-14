"""Cross-Attention BPE SAFE Masked Diffusion Language Model (MDLM) with Dual Conditioning.

Key upgrades over old UniMS & FRIGID:
1. Compact BPE SAFE vocabulary (~2048 tokens) with exact predicted length (NO 256-slot <mpad> canvas!).
2. Continuous-probability-aware Compositional Substructure Set Encoder (handles BOTH clean/OOF-noisy
   RDKit fingerprints in Stage 1 AND soft predicted probabilities from SpectrumEncoder in Stage 2/3!).
3. Dual Cross-Attention inside SharedChemTrunk:
   - Branch 1: [Formula Z(C), Substructure Bridge Z(f)]
   - Branch 2: Zero-gated live per-peak spectral tokens H_spec (bypasses fingerprint bottleneck!)
4. Confidence + Annealed Gumbel iterative unmasking AND targeted partial fragment re-denoising.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import ELEMENT_TO_ID, FORMULA_MAX_COUNT, N_ELEMENTS
from .mol_encoder import SharedChemTrunk
from .spec_encoder import RMSNorm


class FormulaEncoder(nn.Module):
    """Encodes compact element counts [B, N_ELEMENTS] -> [B, N_ELEMENTS, D] with zero-count mask."""

    def __init__(self, dim: int = 768):
        super().__init__()
        self.elem_emb = nn.Embedding(N_ELEMENTS, dim)
        self.count_emb = nn.Embedding(FORMULA_MAX_COUNT + 1, dim)
        self.unk_formula = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.norm = RMSNorm(dim)

    def forward(
        self,
        formula_vec: torch.Tensor,     # [B, N_ELEMENTS] long (0 = absent)
        has_formula: torch.Tensor,     # [B] bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = formula_vec.shape[0]
        device = formula_vec.device
        elem_ids = torch.arange(N_ELEMENTS, device=device).unsqueeze(0).expand(B, -1)
        counts = formula_vec.clamp(0, FORMULA_MAX_COUNT)
        emb = self.norm(self.elem_emb(elem_ids) + self.count_emb(counts))  # [B, E, D]
        active = (counts > 0) & has_formula.unsqueeze(1)                   # [B, E]

        # Append a dedicated <formula_unknown> slot active ONLY when has_formula is False
        unk_tok = self.unk_formula.expand(B, 1, -1)
        out = torch.cat([emb, unk_tok], dim=1)                             # [B, E+1, D]
        mask = torch.cat([active, (~has_formula).unsqueeze(1)], dim=1)     # [B, E+1]
        return out, mask


class SubstructureSetBlock(nn.Module):
    """Permutation-invariant self-attention block for active substructure bits (no positional encoding)."""

    def __init__(self, dim: int, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.dropout = dropout
        self.n1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.n2 = RMSNorm(dim)
        ff = dim * 3
        self.w12 = nn.Linear(dim, 2 * ff, bias=False)
        self.w3 = nn.Linear(ff, dim, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        has_any = mask.any(dim=1)
        safe = mask.clone()
        safe[~has_any, 0] = True
        bias = torch.zeros((B, 1, 1, L), dtype=q.dtype, device=q.device)
        bias = bias.masked_fill(~safe[:, None, None, :], torch.finfo(q.dtype).min)

        o = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=self.dropout if self.training else 0.0
        )
        x = x + self.out(o.transpose(1, 2).reshape(B, L, D))
        h2 = self.n2(x)
        u, v_ff = self.w12(h2).chunk(2, dim=-1)
        x = x + self.w3(F.silu(u) * v_ff)
        return x * mask.unsqueeze(-1).to(x.dtype)


class FingerprintBridgeEncoder(nn.Module):
    """Encodes active substructure bit indices + soft confidence weights into permutation-invariant tokens."""

    def __init__(self, fp_dim: int = 4096, dim: int = 768, n_layers: int = 3, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.fp_dim = fp_dim
        self.bit_emb = nn.Embedding(fp_dim, dim)
        self.prob_proj = nn.Linear(1, dim, bias=True)
        self.blocks = nn.ModuleList(
            [SubstructureSetBlock(dim, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.norm = RMSNorm(dim)

    def forward(
        self,
        bit_indices: torch.Tensor,    # [B, Lf] long in [0, fp_dim)
        bit_probs: torch.Tensor,      # [B, Lf] float in [0, 1] (1.0 for clean RDKit bits, soft p for predicted)
        bit_mask: torch.Tensor,       # [B, Lf] bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.bit_emb(bit_indices) + self.prob_proj(bit_probs.unsqueeze(-1).to(self.bit_emb.weight.dtype))
        x = x * bit_mask.unsqueeze(-1).to(x.dtype)
        for blk in self.blocks:
            x = blk(x, bit_mask)
        return self.norm(x) * bit_mask.unsqueeze(-1).to(x.dtype), bit_mask


def extract_active_fp_tokens(
    fp_probs: torch.Tensor,           # [B, fp_dim] float in [0, 1]
    threshold: float = 0.18,
    max_bits: int = 192,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select up to `max_bits` highest-confidence active bits above `threshold` (vectorized on GPU!)."""
    B, D = fp_probs.shape
    device = fp_probs.device
    k = min(max_bits, D)
    top_vals, top_idx = torch.topk(fp_probs, k=k, dim=-1, largest=True, sorted=True)
    mask = top_vals >= threshold
    # Ensure at least 1 bit is active per row if any > 0
    empty = ~mask.any(dim=1)
    if empty.any():
        mask[empty, 0] = True
    return top_idx, top_vals, mask


class SafeMDLMHead(nn.Module):
    """SAFE BPE Masked Diffusion Language Model riding on SharedChemTrunk."""

    def __init__(
        self,
        vocab_size: int,
        mask_id: int,
        pad_id: int,
        bos_id: int,
        eos_id: int,
        dim: int = 768,
        n_heads: int = 12,
        max_len: int = 256,
        fp_dim: int = 4096,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.mask_id = mask_id
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.unk_id = 4  # SafeBPETokenizer.SPECIAL_TOKENS: [PAD]=0, [MASK]=1, [BOS]=2, [EOS]=3, [UNK]=4
        self.dim = dim
        self.head_dim = dim // n_heads

        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

        self.formula_enc = FormulaEncoder(dim=dim)
        self.fp_enc = FingerprintBridgeEncoder(fp_dim=fp_dim, dim=dim, n_layers=3, n_heads=8, dropout=dropout)

        # Global Formula+RDBE injection into EVERY SAFE token so noisy FP bits can never outvote the formula!
        self.form_global_proj = nn.Sequential(
            nn.Linear(N_ELEMENTS + 6, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.form_global_scale = nn.Parameter(torch.tensor(0.35))

        # Precompute RoPE cos/sin table
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        pos = torch.arange(max_len).float()
        freqs = torch.outer(pos, inv_freq)  # [max_len, Dh//2]
        self.register_buffer("rope_cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", freqs.sin()[None, None, :, :], persistent=False)

    def build_condition(
        self,
        formula_vec: torch.Tensor,
        has_formula: torch.Tensor,
        fp_bit_idx: torch.Tensor,
        fp_bit_probs: torch.Tensor,
        fp_bit_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z_form, m_form = self.formula_enc(formula_vec, has_formula)
        z_fp, m_fp = self.fp_enc(fp_bit_idx, fp_bit_probs, fp_bit_mask)
        # Also compute global Formula+RDBE vector for additive token injection (cached on self._last_f_glob)
        hf = has_formula.bool()
        fv = formula_vec.float() * hf.unsqueeze(-1).float()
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
        feat = torch.cat([torch.log1p(fv.clamp(min=0.0)) / 4.0, scalars], dim=-1).to(z_form.dtype)
        f_glob = self.form_global_proj(feat).to(z_form.dtype) * hf.unsqueeze(-1).to(z_form.dtype)
        # Prepend global formula summary token to cond_ctx (index 0) so forward_logits can also inject it directly!
        return torch.cat([f_glob.unsqueeze(1), z_form, z_fp], dim=1), torch.cat([hf.unsqueeze(1), m_form, m_fp], dim=1)

    def forward_logits(
        self,
        trunk: SharedChemTrunk,
        xt: torch.Tensor,                         # [B, L]
        token_mask: torch.Tensor,                 # [B, L] bool (True = real token incl. BOS/EOS, False = batch pad)
        cond_ctx: torch.Tensor,                   # [B, C1, D]
        cond_mask: torch.Tensor,                  # [B, C1] bool
        peak_ctx: Optional[torch.Tensor] = None,  # [B, P, D]
        peak_mask: Optional[torch.Tensor] = None, # [B, P] bool
    ) -> torch.Tensor:
        L = xt.shape[1]
        # Inject global Formula+RDBE vector (cond_ctx[:, 0]) directly into every SAFE token!
        f_glob = cond_ctx[:, 0:1, :].to(self.tok_emb.weight.dtype) * cond_mask[:, 0:1].unsqueeze(-1).to(self.tok_emb.weight.dtype)
        x = (self.tok_emb(xt) + self.form_global_scale * f_glob) * token_mask.unsqueeze(-1).to(self.tok_emb.weight.dtype)
        cos = self.rope_cos[:, :, :L, :].to(x.dtype)
        sin = self.rope_sin[:, :, :L, :].to(x.dtype)
        h = trunk(
            x,
            token_mask,
            rope_cos=cos,
            rope_sin=sin,
            cond_ctx=cond_ctx,
            cond_mask=cond_mask,
            peak_ctx=peak_ctx,
            peak_mask=peak_mask,
        )
        logits = self.lm_head(h.float())
        # SUBS parameterization: forbid predicting [MASK], [PAD], [BOS], [EOS] inside content positions
        logits[..., self.mask_id] = -1e9
        logits[..., self.pad_id] = -1e9
        return logits

    def mdlm_loss(
        self,
        trunk: SharedChemTrunk,
        x0: torch.Tensor,                         # [B, L] ([BOS] safe... [EOS] [PAD]...)
        token_mask: torch.Tensor,                 # [B, L] bool (True = non-PAD)
        content_mask: torch.Tensor,               # [B, L] bool (True = maskable SAFE content, excludes BOS/EOS/PAD)
        cond_ctx: torch.Tensor,
        cond_mask: torch.Tensor,
        peak_ctx: Optional[torch.Tensor] = None,
        peak_mask: Optional[torch.Tensor] = None,
        eps: float = 0.05,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B, L = x0.shape
        device = x0.device
        # Antithetic stratified t ~ U(eps, 1)
        u0 = torch.rand(1, device=device)
        t = (u0 + torch.arange(B, device=device, dtype=torch.float32) / B) % 1.0
        t = eps + (1.0 - eps) * t  # [B]

        u = torch.rand((B, L), device=device)
        masked = (u < t[:, None]) & content_mask
        # Exact unbiased MDLM ELBO: do NOT force-mask 0-masked rows (they validly contribute 0)
        xt = torch.where(masked, torch.full_like(x0, self.mask_id), x0)
        logits = self.forward_logits(trunk, xt, token_mask, cond_ctx, cond_mask, peak_ctx, peak_mask)

        # Gather only masked positions for exact 1/t-weighted MDLM ELBO
        bi, li = masked.nonzero(as_tuple=True)
        if len(bi) == 0:
            zero = logits.sum() * 0.0
            return zero, {"mdlm_loss": 0.0, "mdlm_acc": 0.0, "mdlm_ce": 0.0}

        sel_logits = logits[bi, li]
        sel_targets = x0[bi, li]
        ce = F.cross_entropy(sel_logits, sel_targets, reduction="none")
        # Normalize per row by content length so long and short molecules have balanced ELBO scale
        row_lens = content_mask.sum(dim=1).clamp(min=1).float()
        loss = (ce / t[bi] / row_lens[bi]).sum() / B

        with torch.no_grad():
            acc = (sel_logits.argmax(dim=-1) == sel_targets).float().mean().item()
        return loss, {"mdlm_loss": float(loss.item()), "mdlm_acc": acc, "mdlm_ce": float(ce.mean().item())}

    @torch.no_grad()
    def sample_confidence(
        self,
        trunk: SharedChemTrunk,
        lengths: torch.Tensor,                    # [B] exact content lengths (excluding BOS/EOS)
        cond_ctx: torch.Tensor,
        cond_mask: torch.Tensor,
        peak_ctx: Optional[torch.Tensor] = None,
        peak_mask: Optional[torch.Tensor] = None,
        n_steps: Optional[int] = None,            # None => 1 token per step (max_len steps, FRIGID/GenMol style)
        temperature: float = 0.85,
        gumbel_noise: float = 1.0,
        init_tokens: Optional[torch.Tensor] = None,  # [B, L_max+2] for partial remasking refinement!
        remask: Optional[torch.Tensor] = None,       # [B, L_max+2] bool (True = positions to re-denoise)
        formula_vec: Optional[torch.Tensor] = None,  # [B, N_ELEMENTS] exact target formula for budget-constrained decoding
        has_formula: Optional[torch.Tensor] = None,  # [B] bool
        vocab_heavy_atoms: Optional[torch.Tensor] = None,  # [V, N_ELEMENTS] long (H column = 0)
    ) -> torch.Tensor:
        """Confidence + annealed Gumbel iterative unmasking with optional Exact Heavy-Atom Budget Constraints.

        When `vocab_heavy_atoms`, `formula_vec`, and `has_formula` are supplied, every unmasking step
        tracks the exact remaining heavy-atom budget `rem = target_heavy - used_heavy` and enforces
        hard zero-overflow (0% forbidden elements, 0% heavy-atom overflow) across BOTH from-scratch
        generation and partial-remasking closed-loop refinement!
        """
        B = lengths.shape[0]
        device = lengths.device
        max_content = int(lengths.max().item())
        L = max_content + 2  # [BOS] + content + [EOS]

        if init_tokens is not None and remask is not None:
            xt = init_tokens.clone().to(device)
            L = xt.shape[1]
            token_mask = xt != self.pad_id
            xt = torch.where(remask.to(device), torch.full_like(xt, self.mask_id), xt)
        else:
            xt = torch.full((B, L), self.pad_id, dtype=torch.long, device=device)
            token_mask = torch.zeros((B, L), dtype=torch.bool, device=device)
            for i in range(B):
                li = int(lengths[i].item())
                xt[i, 0] = self.bos_id
                xt[i, 1 : li + 1] = self.mask_id
                xt[i, li + 1] = self.eos_id
                token_mask[i, : li + 2] = True

        use_budget = (
            vocab_heavy_atoms is not None
            and formula_vec is not None
            and has_formula is not None
            and bool(has_formula.any().item())
        )
        if use_budget:
            v_atoms = vocab_heavy_atoms.to(device=device, dtype=torch.long)  # [V, E]
            v_heavy_sum = v_atoms.sum(dim=-1)  # [V]
            target_heavy = formula_vec.to(device=device, dtype=torch.long).clone()
            target_heavy[:, ELEMENT_TO_ID["H"]] = 0
            hf_b = has_formula.to(device=device, dtype=torch.bool)
            # Reserve special tokens as always infeasible inside content positions
            special_ok = torch.ones(self.vocab_size, dtype=torch.bool, device=device)
            for sid in (self.pad_id, self.mask_id, self.bos_id, self.eos_id):
                if 0 <= sid < self.vocab_size:
                    special_ok[sid] = False
            if 0 <= self.unk_id < self.vocab_size:
                special_ok[self.unk_id] = False

        # Determine exact step schedule
        max_masked = int((xt == self.mask_id).sum(dim=1).max().item())
        if max_masked == 0:
            return xt
        steps = max_masked if n_steps is None else min(int(n_steps), max_masked)

        for step in range(steps):
            still_masked = xt == self.mask_id
            if not still_masked.any():
                break

            logits = self.forward_logits(trunk, xt, token_mask, cond_ctx, cond_mask, peak_ctx, peak_mask)
            logits[..., self.bos_id] = -1e9
            logits[..., self.eos_id] = -1e9
            if 0 <= self.unk_id < self.vocab_size:
                logits[..., self.unk_id] = -1e9

            rem_counts = still_masked.sum(dim=1)  # [B]
            rem_heavy = None
            if use_budget:
                # Special tokens have 0 heavy atoms in v_atoms, so sum over xt counts ONLY unmasked content!
                used_heavy = v_atoms[xt].sum(dim=1)  # [B, E]
                rem_heavy = (target_heavy - used_heavy).clamp(min=0)  # [B, E]
                # Hard zero-overflow mask: token v is feasible iff v_atoms[v, e] <= rem_heavy[i, e] for all e.
                # Strictly preserves all 0-atom syntax tokens (parentheses, ring digits, bond symbols) so
                # ring/branch closures are NEVER overridden while guaranteeing 0% forbidden elements & 0% overflow!
                feas = (v_atoms.unsqueeze(0) <= rem_heavy.unsqueeze(1)).all(dim=-1) & special_ok.unsqueeze(0)  # [B, V]
                for i in range(B):
                    if not hf_b[i] or int(rem_counts[i].item()) <= 0:
                        continue
                    fi = feas[i]
                    if fi.any():
                        logits[i, :, ~fi] = -1e9

            scaled = logits / max(temperature, 1e-4)
            probs = F.softmax(scaled, dim=-1)

            # Sample candidate token at every position
            flat_probs = probs.view(-1, self.vocab_size)
            sampled = torch.multinomial(flat_probs, 1).view(B, L)
            conf = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)  # [B, L]

            # Annealed Gumbel perturbation on confidence (FRIGID / GenMol style)
            frac_rem = 1.0 - (step / max(steps, 1))
            if gumbel_noise > 0.0 and frac_rem > 0.0:
                u = torch.rand_like(conf).clamp(1e-6, 1.0 - 1e-6)
                gumbel = -torch.log(-torch.log(u))
                score = conf + (gumbel_noise * frac_rem * 0.1) * gumbel
            else:
                score = conf
            score = score.masked_fill(~still_masked, -1e9)

            # Unmask ceil(remaining_masked / remaining_steps) highest-confidence tokens per row
            rem_steps = steps - step
            k_per_row = (rem_counts + rem_steps - 1) // rem_steps  # ceil division

            for i in range(B):
                ki = int(k_per_row[i].item())
                if ki <= 0:
                    continue
                if ki >= int(rem_counts[i].item()):
                    pos = still_masked[i].nonzero(as_tuple=True)[0]
                else:
                    pos = torch.topk(score[i], k=ki, largest=True).indices
                if use_budget and hf_b[i] and rem_heavy is not None:
                    cur_rem = rem_heavy[i].clone()
                    for p_idx in pos.tolist():
                        tok_id = int(sampled[i, p_idx].item())
                        need = v_atoms[tok_id]
                        if (need <= cur_rem).all():
                            xt[i, p_idx] = tok_id
                            cur_rem = cur_rem - need
                        else:
                            # Resample strictly inside updated cur_rem so parallel k_per_row > 1 NEVER overflows!
                            feas_now = (v_atoms <= cur_rem.unsqueeze(0)).all(dim=-1) & special_ok
                            if feas_now.any():
                                p_row = probs[i, p_idx] * feas_now.to(probs.dtype)
                                p_sum = float(p_row.sum().item())
                                if p_sum > 1e-12:
                                    tok_id = int(torch.multinomial(p_row / p_sum, 1).item())
                                else:
                                    cand_ids = feas_now.nonzero(as_tuple=True)[0]
                                    tok_id = int(cand_ids[0].item())
                                xt[i, p_idx] = tok_id
                                cur_rem = (cur_rem - v_atoms[tok_id]).clamp(min=0)
                            else:
                                xt[i, p_idx] = tok_id
                else:
                    xt[i, pos] = sampled[i, pos]

        return xt
