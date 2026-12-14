"""Formula-Exact Autoregressive Canonical 2D SMILES BPE Decoder + Prior-Preserving LoRA (UniMS 2.5).

Key advantages over non-sequential MDLM for compact p50=7-token Canonical 2D SMILES:
  1. Zero length-guessing error: generates left-to-right from [BOS] and gates [EOS] strictly on
     exact heavy-atom exhaustion (`rem_heavy.sum() == 0`) AND balanced parentheses (`open_parens == 0`)!
  2. Dual Fingerprint Conditioning: receives BOTH dense continuous 4096-d posterior vector
     (`Linear(4096 -> D)` -> 4 dense latent query tokens) AND active FP bit tokens + Formula/RDBE
     tokens + optional zero-initialized gated live spectrum peaks (`peak_ctx`)!
  3. 100% token efficiency during pretraining (next-token CE on every token) + exact sequence
     log-probabilities `log P(m | S, F)` for 5-signal Unified Bayesian Reranking!
  4. Lightweight rank-32 LoRA injection onto query-reading attention pathways for Stage B posterior
     adaptation without destroying the 2.84M-molecule pretrained chemical prior!
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import ELEMENT_TO_ID, N_ELEMENTS
from .mdlm import FingerprintBridgeEncoder, FormulaEncoder
from .mol_encoder import SharedChemTrunk


def compute_vocab_paren_tables(tok) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute exact [V] parenthesis delta and minimum running prefix balance for every BPE token.

    Enables O(1) online parenthesis-balance masking during causal generation:
      - Mask token v whenever `open_parens + min_prefix[v] < 0` (prevents unmatched ')')
      - Mask [EOS] whenever `open_parens > 0` (prevents unclosed '(')
    """
    V = tok.vocab_size
    delta = np.zeros(V, dtype=np.int64)
    min_pref = np.zeros(V, dtype=np.int64)
    special = {tok.pad_id, tok.mask_id, tok.bos_id, tok.eos_id, tok.unk_id}
    for tid in range(V):
        if tid in special:
            continue
        s = tok.tok.id_to_token(tid)
        if not s:
            continue
        bal = 0
        mn = 0
        for ch in s:
            if ch == "(":
                bal += 1
            elif ch == ")":
                bal -= 1
                if bal < mn:
                    mn = bal
        delta[tid] = bal
        min_pref[tid] = mn
    return delta, min_pref


def compute_vocab_ring_tables(tok) -> Dict[str, np.ndarray]:
    """Precompute exact [V] SMILES ring-closure XOR & bracket state-transition tables for every BPE token.

    Enables O(1) online ring-closure & bracket-balance masking during causal SMILES generation:
      - Tracks `(in_bracket, open_rings_bitmask[1..9])` across arbitrary split BPE tokens (e.g. `[N` + `H2+]`).
      - Bans `[EOS]` whenever `open_rings != 0` or `in_bracket == True` (eliminating unclosed-ring crashes!).
      - When heavy-atom budget hits 0 (`rem_heavy == 0`), forbids opening any brand-new ring digit!
    """
    V = tok.vocab_size
    r_xor_out = np.zeros(V, dtype=np.int64)
    r_xor_in = np.zeros(V, dtype=np.int64)
    end_brk_out = np.zeros(V, dtype=np.bool_)
    end_brk_in = np.ones(V, dtype=np.bool_)
    brk_ok_out = np.ones(V, dtype=np.bool_)
    brk_ok_in = np.ones(V, dtype=np.bool_)
    special = {tok.pad_id, tok.mask_id, tok.bos_id, tok.eos_id, tok.unk_id}

    for tid in range(V):
        if tid in special:
            continue
        s = tok.tok.id_to_token(tid)
        if not s:
            continue
        for init_brk in (False, True):
            brk = init_brk
            ok = True
            xmask = 0
            i = 0
            n = len(s)
            while i < n:
                ch = s[i]
                if ch == "[":
                    if brk:
                        ok = False
                    brk = True
                elif ch == "]":
                    if not brk:
                        ok = False
                    brk = False
                elif (not brk) and ("1" <= ch <= "9"):
                    xmask ^= (1 << (ord(ch) - ord("1")))
                elif (not brk) and ch == "%" and i + 2 < n and s[i + 1].isdigit() and s[i + 2].isdigit():
                    # Rare 2-digit ring closure %10..%19 -> map into bits 9..18
                    rnum = int(s[i + 1 : i + 3])
                    if 10 <= rnum <= 25:
                        xmask ^= (1 << (rnum - 1))
                    i += 2
                i += 1
            if not init_brk:
                r_xor_out[tid] = xmask
                end_brk_out[tid] = brk
                brk_ok_out[tid] = ok
            else:
                r_xor_in[tid] = xmask
                end_brk_in[tid] = brk
                brk_ok_in[tid] = ok

    return {
        "ring_xor_out": r_xor_out,
        "ring_xor_in": r_xor_in,
        "end_brk_out": end_brk_out,
        "end_brk_in": end_brk_in,
        "brk_ok_out": brk_ok_out,
        "brk_ok_in": brk_ok_in,
    }


class LoRALinear(nn.Module):
    """Drop-in rank-r LoRA wrapper freezing the base nn.Linear weights while adapting query pathways."""

    def __init__(self, base: nn.Linear, rank: int = 32, alpha: float = 64.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scale = alpha / float(rank)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_a.to(x.dtype)), self.lora_b.to(x.dtype))
        return out + self.scale * delta


def inject_lora_into_trunk(
    trunk: SharedChemTrunk,
    rank: int = 32,
    alpha: float = 64.0,
    dropout: float = 0.05,
    adapt_self_attn: bool = True,
    adapt_cross_attn: bool = True,
    train_peak_branch: bool = True,
) -> int:
    """Freeze trunk FFN & base weights; inject LoRA into attention pathways + optionally unfreeze live-peak branch."""
    for p in trunk.parameters():
        p.requires_grad_(False)

    n_wrapped = 0
    for layer in trunk.layers:
        if adapt_self_attn:
            layer.qkv = LoRALinear(layer.qkv, rank=rank, alpha=alpha, dropout=dropout)
            layer.proj = LoRALinear(layer.proj, rank=rank, alpha=alpha, dropout=dropout)
            n_wrapped += 2
        if adapt_cross_attn and layer.enable_cross_attn:
            layer.cq1 = LoRALinear(layer.cq1, rank=rank, alpha=alpha, dropout=dropout)
            layer.ckv1 = LoRALinear(layer.ckv1, rank=rank, alpha=alpha, dropout=dropout)
            layer.cproj1 = LoRALinear(layer.cproj1, rank=rank, alpha=alpha, dropout=dropout)
            n_wrapped += 3
        if train_peak_branch and layer.enable_cross_attn:
            for mod_name in ("cn2", "cq2", "ckv2", "cq2_norm", "ck2_norm", "cproj2"):
                for p in getattr(layer, mod_name).parameters():
                    p.requires_grad_(True)
            layer.peak_gate.requires_grad_(True)
    return n_wrapped


class FormulaExactARHead(nn.Module):
    """Causal Autoregressive Canonical 2D SMILES BPE Head operating on SharedChemTrunk(causal=True)."""

    def __init__(
        self,
        vocab_size: int = 2048,
        pad_id: int = 0,
        mask_id: int = 1,
        bos_id: int = 2,
        eos_id: int = 3,
        unk_id: int = 4,
        dim: int = 768,
        n_heads: int = 12,
        fp_dim: int = 4096,
        n_fp_dense_tokens: int = 4,
        max_len: int = 256,
        dropout: float = 0.1,
        use_edit_adapter: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.mask_id = mask_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.unk_id = unk_id
        self.dim = dim
        self.head_dim = dim // n_heads
        self.fp_dim = fp_dim
        self.n_fp_dense_tokens = n_fp_dense_tokens
        self.max_len = max_len
        self.use_edit_adapter = bool(use_edit_adapter)

        self.tok_emb = nn.Embedding(vocab_size, dim, padding_idx=pad_id)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.tok_emb.weight[pad_id].zero_()
        self.emb_drop = nn.Dropout(dropout)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying with std=0.02 init!

        self.formula_enc = FormulaEncoder(dim=dim)
        self.fp_enc = FingerprintBridgeEncoder(fp_dim=fp_dim, dim=dim)

        # Continuous 4096-d FP vector -> n_fp_dense_tokens rich latent condition tokens!
        # Preserves full soft posterior probabilities without hard-threshold information loss.
        self.fp_dense_proj = nn.Sequential(
            nn.Linear(fp_dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, n_fp_dense_tokens * dim),
            nn.LayerNorm(n_fp_dense_tokens * dim),
        )

        self.form_global_proj = nn.Sequential(
            nn.Linear(N_ELEMENTS + 6, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.form_global_scale = nn.Parameter(torch.tensor(0.35))

        if self.use_edit_adapter:
            # Attribution-Guided Editable-Token Adapter (UniMS EvoEdit):
            # Dedicated cross-attention residual gated on OUTPUT (`h + tanh(draft_gate) * xattn(h, draft_tokens)`).
            # At `draft_gate == 0`, output logits are BIT-FOR-BIT identical with or without a draft,
            # while receiving exact non-zero gradient on `draft_gate` from step 0!
            self.draft_n_heads = n_heads
            self.draft_atom_proj = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
            )
            self.draft_support_mlp = nn.Sequential(
                nn.Linear(3, dim // 2),
                nn.GELU(),
                nn.Linear(dim // 2, dim),
            )
            self.draft_action_emb = nn.Embedding(2, dim)  # 0=DEL/EDIT, 1=KEEP
            self.draft_mem_norm = nn.LayerNorm(dim)
            self.draft_q_norm = nn.LayerNorm(dim)
            self.draft_q_proj = nn.Linear(dim, dim, bias=False)
            self.draft_kv_proj = nn.Linear(dim, 2 * dim, bias=False)
            self.draft_out_proj = nn.Linear(dim, dim, bias=False)
            self.draft_gate = nn.Parameter(torch.zeros(1))
        else:
            self.draft_n_heads = n_heads
            self.draft_atom_proj = None
            self.draft_support_mlp = None
            self.draft_action_emb = None
            self.draft_mem_norm = None
            self.draft_q_norm = None
            self.draft_q_proj = None
            self.draft_kv_proj = None
            self.draft_out_proj = None
            self.draft_gate = None

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        pos = torch.arange(max_len).float()
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("rope_cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", freqs.sin()[None, None, :, :], persistent=False)

    def encode_draft_memory(
        self,
        draft_atom_emb: torch.Tensor,          # [B, A, D]
        draft_atom_mask: torch.Tensor,         # [B, A] bool
        draft_atom_support: Optional[torch.Tensor] = None,  # [B, A] in [-1, 1]
        draft_keep_mask: Optional[torch.Tensor] = None,     # [B, A] bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.use_edit_adapter and self.draft_atom_proj is not None
        assert self.draft_support_mlp is not None and self.draft_action_emb is not None and self.draft_mem_norm is not None
        B, A, _ = draft_atom_emb.shape
        device = draft_atom_emb.device
        dt = draft_atom_emb.dtype
        sup = torch.zeros((B, A), dtype=torch.float32, device=device) if draft_atom_support is None else draft_atom_support.float().clamp(-1.0, 1.0)
        keep_b = (sup >= 0.0) if draft_keep_mask is None else draft_keep_mask.bool()
        sup_feat = torch.stack([sup, sup * sup, keep_b.float()], dim=-1).to(dt)
        mem = self.draft_atom_proj(draft_atom_emb) + self.draft_support_mlp(sup_feat) + self.draft_action_emb(keep_b.long()).to(dt)
        mem = self.draft_mem_norm(mem) * draft_atom_mask.unsqueeze(-1).to(dt)
        return mem, draft_atom_mask.bool()

    def _apply_draft_cross_attn(
        self,
        h: torch.Tensor,            # [B, L, D]
        token_mask: torch.Tensor,   # [B, L] bool
        draft_mem: torch.Tensor,    # [B, A, D]
        draft_mask: torch.Tensor,   # [B, A] bool
    ) -> torch.Tensor:
        assert self.draft_q_norm is not None and self.draft_q_proj is not None
        assert self.draft_kv_proj is not None and self.draft_out_proj is not None and self.draft_gate is not None
        B, L, D = h.shape
        A = draft_mem.shape[1]
        H = self.draft_n_heads
        hd = D // H
        dt = h.dtype
        q = self.draft_q_proj(self.draft_q_norm(h)).view(B, L, H, hd).transpose(1, 2)
        k, v = self.draft_kv_proj(draft_mem.to(dt)).chunk(2, dim=-1)
        k = k.view(B, A, H, hd).transpose(1, 2)
        v = v.view(B, A, H, hd).transpose(1, 2)

        has_any = draft_mask.any(dim=1)  # [B]
        safe_mask = draft_mask.clone()
        safe_mask[~has_any, 0] = True
        attn_bias = torch.zeros((B, 1, 1, A), dtype=dt, device=h.device)
        attn_bias = attn_bias.masked_fill(~safe_mask[:, None, None, :], torch.finfo(dt).min)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=0.0)
        o = self.draft_out_proj(o.transpose(1, 2).reshape(B, L, D))
        o = o * has_any[:, None, None].to(dt) * token_mask.unsqueeze(-1).to(dt)
        return h + torch.tanh(self.draft_gate).to(dt) * o

    def build_condition(
        self,
        formula_vec: torch.Tensor,         # [B, N_ELEMENTS]
        has_formula: torch.Tensor,         # [B] bool
        fp_bit_idx: torch.Tensor,          # [B, K]
        fp_bit_probs: torch.Tensor,        # [B, K]
        fp_bit_mask: torch.Tensor,         # [B, K] bool
        fp_dense: Optional[torch.Tensor] = None,  # [B, 4096] continuous posterior probs in [0, 1]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = formula_vec.shape[0]
        device = formula_vec.device
        z_form, m_form = self.formula_enc(formula_vec, has_formula)
        z_fp, m_fp = self.fp_enc(fp_bit_idx, fp_bit_probs, fp_bit_mask)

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

        if fp_dense is not None:
            has_dense = (fp_dense.abs().sum(dim=-1) > 1e-6)  # [B]
            z_dense = self.fp_dense_proj(fp_dense.to(z_form.dtype)).view(B, self.n_fp_dense_tokens, self.dim)
            z_dense = z_dense * has_dense[:, None, None].to(z_form.dtype)
            m_dense = has_dense[:, None].expand(B, self.n_fp_dense_tokens)
        else:
            z_dense = torch.zeros((B, self.n_fp_dense_tokens, self.dim), dtype=z_form.dtype, device=device)
            m_dense = torch.zeros((B, self.n_fp_dense_tokens), dtype=torch.bool, device=device)

        ctx = torch.cat([f_glob.unsqueeze(1), z_dense, z_form, z_fp], dim=1)
        msk = torch.cat([hf.unsqueeze(1), m_dense, m_form, m_fp], dim=1)
        return ctx, msk

    def forward_logits(
        self,
        trunk: SharedChemTrunk,
        inp_ids: torch.Tensor,              # [B, L]
        token_mask: torch.Tensor,           # [B, L] bool
        cond_ctx: torch.Tensor,             # [B, C, D]
        cond_mask: torch.Tensor,            # [B, C] bool
        peak_ctx: Optional[torch.Tensor] = None,
        peak_mask: Optional[torch.Tensor] = None,
        draft_mem: Optional[torch.Tensor] = None,
        draft_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        L = inp_ids.shape[1]
        x = self.emb_drop(self.tok_emb(inp_ids))
        if cond_ctx is not None and cond_ctx.shape[1] > 0:
            x = x + self.form_global_scale.to(x.dtype) * cond_ctx[:, 0:1, :].to(x.dtype)
        cos = self.rope_cos[:, :, :L, :].to(x.dtype)
        sin = self.rope_sin[:, :, :L, :].to(x.dtype)
        h = trunk(
            x, token_mask,
            rope_cos=cos, rope_sin=sin,
            cond_ctx=cond_ctx, cond_mask=cond_mask,
            peak_ctx=peak_ctx, peak_mask=peak_mask,
            causal=True,
        )
        if self.use_edit_adapter and draft_mem is not None and draft_mask is not None:
            h = self._apply_draft_cross_attn(h, token_mask, draft_mem, draft_mask)
        return self.lm_head(h)

    @torch.no_grad()
    def forward_logits_step(
        self,
        trunk: SharedChemTrunk,
        cur_tok: torch.Tensor,              # [B, 1]
        pos: int,
        cond_ctx_0: Optional[torch.Tensor], # [B_or_1, 1, D]
        cache: Dict[str, object],
    ) -> torch.Tensor:
        """Single-token KV-cached decode step mathematically identical to `forward_logits(...)[:, -1, :]`."""
        x = self.emb_drop(self.tok_emb(cur_tok))
        if cond_ctx_0 is not None:
            x = x + self.form_global_scale.to(x.dtype) * cond_ctx_0.to(x.dtype)
        cos = self.rope_cos[:, :, pos : pos + 1, :].to(x.dtype)
        sin = self.rope_sin[:, :, pos : pos + 1, :].to(x.dtype)
        step_valid = (cur_tok[:, 0] != self.pad_id)
        h = trunk.forward_step(x, step_valid, pos, cos, sin, cache)
        return self.lm_head(h)[:, 0, :]

    def ar_loss(
        self,
        trunk: SharedChemTrunk,
        x0: torch.Tensor,                   # [B, L] = [BOS, t1, ..., tK, EOS, PAD...]
        token_mask: torch.Tensor,           # [B, L] bool
        cond_ctx: torch.Tensor,
        cond_mask: torch.Tensor,
        peak_ctx: Optional[torch.Tensor] = None,
        peak_mask: Optional[torch.Tensor] = None,
        draft_mem: Optional[torch.Tensor] = None,
        draft_mask: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Standard causal next-token cross-entropy over 100% of content + [EOS] positions."""
        inp = x0[:, :-1]
        tgt = x0[:, 1:]
        inp_mask = token_mask[:, :-1]
        tgt_mask = token_mask[:, 1:]  # True on all content tokens + [EOS], False on [PAD]

        logits = self.forward_logits(
            trunk, inp, inp_mask, cond_ctx, cond_mask, peak_ctx, peak_mask,
            draft_mem=draft_mem, draft_mask=draft_mask,
        )
        sel_logits = logits[tgt_mask].float()
        sel_tgt = tgt[tgt_mask]
        loss = F.cross_entropy(sel_logits, sel_tgt, label_smoothing=label_smoothing)
        with torch.no_grad():
            acc = (sel_logits.argmax(dim=-1) == sel_tgt).float().mean().item()
        return loss, {"ar_loss": float(loss.item()), "ar_acc": acc, "n_valid_tokens": int(tgt_mask.sum().item())}

    def build_prefix_feasibility_masks(
        self,
        seq_ids: torch.Tensor,                             # [B, L] = [BOS, t1, ..., EOS, PAD...]
        formula_vec: Optional[torch.Tensor] = None,        # [B, N_ELEMENTS]
        has_formula: Optional[torch.Tensor] = None,        # [B] bool
        vocab_heavy_atoms: Optional[torch.Tensor] = None,  # [V, N_ELEMENTS] long (H=0)
        vocab_paren_delta: Optional[torch.Tensor] = None,  # [V] long
        vocab_paren_min: Optional[torch.Tensor] = None,    # [V] long
        vocab_ring_tables: Optional[Dict[str, torch.Tensor]] = None,
        max_new_tokens: int = 36,
        allow_target_override: bool = True,
    ) -> torch.Tensor:
        """Exact per-step `[B, L-1, V]` feasibility masks matching `generate_formula_exact` step-for-step!"""
        B, L = seq_ids.shape
        T = L - 1
        V = self.vocab_size
        device = seq_ids.device

        base_ok = torch.ones(V, dtype=torch.bool, device=device)
        for sid in (self.pad_id, self.mask_id, self.bos_id, self.unk_id):
            if 0 <= sid < V:
                base_ok[sid] = False

        use_budget = (
            vocab_heavy_atoms is not None
            and formula_vec is not None
            and has_formula is not None
            and bool(has_formula.any().item())
        )
        if use_budget:
            v_atoms = vocab_heavy_atoms.to(device=device, dtype=torch.long)
            rem_heavy = formula_vec.to(device=device, dtype=torch.long).clone()
            rem_heavy[:, ELEMENT_TO_ID["H"]] = 0
            hf_b = has_formula.to(device=device, dtype=torch.bool)
        else:
            v_atoms = rem_heavy = hf_b = None

        use_paren = (vocab_paren_delta is not None and vocab_paren_min is not None)
        if use_paren:
            p_delta = vocab_paren_delta.to(device=device, dtype=torch.long)
            p_min = vocab_paren_min.to(device=device, dtype=torch.long)
            open_parens = torch.zeros(B, dtype=torch.long, device=device)
        else:
            p_delta = p_min = open_parens = None

        use_ring = (vocab_ring_tables is not None)
        if use_ring:
            r_xor_out = vocab_ring_tables["ring_xor_out"].to(device=device, dtype=torch.long)
            r_xor_in = vocab_ring_tables["ring_xor_in"].to(device=device, dtype=torch.long)
            end_brk_out = vocab_ring_tables["end_brk_out"].to(device=device, dtype=torch.bool)
            end_brk_in = vocab_ring_tables["end_brk_in"].to(device=device, dtype=torch.bool)
            brk_ok_out = vocab_ring_tables["brk_ok_out"].to(device=device, dtype=torch.bool)
            brk_ok_in = vocab_ring_tables["brk_ok_in"].to(device=device, dtype=torch.bool)
            open_rings = torch.zeros(B, dtype=torch.long, device=device)
            in_bracket = torch.zeros(B, dtype=torch.bool, device=device)
        else:
            r_xor_out = r_xor_in = end_brk_out = end_brk_in = brk_ok_out = brk_ok_in = open_rings = in_bracket = None

        feas_all = torch.zeros((B, T, V), dtype=torch.bool, device=device)
        for step in range(T):
            feas = base_ok.unsqueeze(0).expand(B, V).clone()
            rem_sum = None
            if use_budget and v_atoms is not None and rem_heavy is not None and hf_b is not None:
                no_over = (v_atoms.unsqueeze(0) <= rem_heavy.unsqueeze(1)).all(dim=-1)
                feas = torch.where(hf_b.unsqueeze(1), feas & no_over, feas)
                rem_sum = rem_heavy.sum(dim=-1)
                if step < max_new_tokens - 1:
                    feas[hf_b & (rem_sum > 0), self.eos_id] = False
                if step == 0:
                    feas[:, self.eos_id] = False
            elif step == 0:
                feas[:, self.eos_id] = False

            if use_paren and p_min is not None and open_parens is not None:
                feas = feas & ((open_parens.unsqueeze(1) + p_min.unsqueeze(0)) >= 0)
                if step < max_new_tokens - 1:
                    feas[open_parens > 0, self.eos_id] = False

            if use_ring and open_rings is not None and in_bracket is not None:
                cur_brk_ok = torch.where(in_bracket.unsqueeze(1), brk_ok_in.unsqueeze(0), brk_ok_out.unsqueeze(0))
                feas = feas & cur_brk_ok
                if step < max_new_tokens - 1:
                    feas[(open_rings != 0) | in_bracket, self.eos_id] = False
                if use_budget and rem_sum is not None and hf_b is not None:
                    zero_rem = hf_b & (rem_sum == 0)
                    if zero_rem.any():
                        cur_xor = torch.where(in_bracket.unsqueeze(1), r_xor_in.unsqueeze(0), r_xor_out.unsqueeze(0))
                        opens_new = (cur_xor & (~open_rings.unsqueeze(1))) != 0
                        feas = torch.where(zero_rem.unsqueeze(1), feas & (~opens_new), feas)

            no_feas = ~feas.any(dim=-1)
            if no_feas.any():
                feas[no_feas, self.eos_id] = True

            # Guarantee chosen valid target token is feasible unless strict rollout-support mode is requested
            tok_t = seq_ids[:, step + 1]
            valid_t = (tok_t != self.pad_id) & (tok_t >= 0) & (tok_t < V)
            if allow_target_override and valid_t.any():
                feas[valid_t, tok_t[valid_t]] = True

            feas_all[:, step, :] = feas

            # Advance state identically to generate_formula_exact
            active = valid_t & (tok_t != self.eos_id)
            if use_budget and v_atoms is not None and rem_heavy is not None and hf_b is not None:
                upd = active & hf_b
                if upd.any():
                    rem_heavy[upd] = (rem_heavy[upd] - v_atoms[tok_t[upd]]).clamp(min=0)
            if use_paren and p_delta is not None and open_parens is not None:
                if active.any():
                    open_parens[active] = (open_parens[active] + p_delta[tok_t[active]]).clamp(min=0)
            if use_ring and open_rings is not None and in_bracket is not None:
                if active.any():
                    at = tok_t[active]
                    ab = in_bracket[active]
                    ax = torch.where(ab, r_xor_in[at], r_xor_out[at])
                    open_rings[active] = open_rings[active] ^ ax
                    in_bracket[active] = torch.where(ab, end_brk_in[at], end_brk_out[at])

        return feas_all

    def sequence_token_logprobs(
        self,
        trunk: SharedChemTrunk,
        seq_ids: torch.Tensor,              # [B, L] = [BOS, t1, ..., EOS, PAD...]
        cond_ctx: torch.Tensor,
        cond_mask: torch.Tensor,
        peak_ctx: Optional[torch.Tensor] = None,
        peak_mask: Optional[torch.Tensor] = None,
        feas_mask: Optional[torch.Tensor] = None,   # [B, L-1, V] bool exact rollout feasibility mask
        temperature: float = 1.0,
        return_full_logprobs: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Differentiable per-token log-probabilities on the EXACT masked+temperature rollout policy!

        Returns `(tok_logp, tgt_mask, tok_ent, full_logp_or_None)`.
        """
        inp = seq_ids[:, :-1]
        tgt = seq_ids[:, 1:]
        inp_mask = inp != self.pad_id
        tgt_mask = tgt != self.pad_id
        logits = self.forward_logits(trunk, inp, inp_mask, cond_ctx, cond_mask, peak_ctx, peak_mask).float()
        logits = logits / max(float(temperature), 1e-4)
        if feas_mask is not None:
            logits = logits.masked_fill(~feas_mask, -1e9)
        log_probs = F.log_softmax(logits, dim=-1)
        safe_tgt = tgt.clamp(min=0, max=self.vocab_size - 1)
        tok_logp = log_probs.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1) * tgt_mask.float()
        with torch.no_grad():
            probs = log_probs.exp()
            if feas_mask is not None:
                probs = probs * feas_mask.float()
            tok_ent = -(probs * log_probs.clamp(min=-1e4)).sum(dim=-1) * tgt_mask.float()
        return tok_logp, tgt_mask, tok_ent, (log_probs if return_full_logprobs else None)

    @torch.no_grad()
    def generate_formula_exact(
        self,
        trunk: SharedChemTrunk,
        cond_ctx: torch.Tensor,             # [B, C, D]
        cond_mask: torch.Tensor,            # [B, C] bool
        peak_ctx: Optional[torch.Tensor] = None,
        peak_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 36,
        temperature: float = 0.85,
        top_p: float = 0.95,
        formula_vec: Optional[torch.Tensor] = None,        # [B, N_ELEMENTS]
        has_formula: Optional[torch.Tensor] = None,        # [B] bool
        vocab_heavy_atoms: Optional[torch.Tensor] = None,  # [V, N_ELEMENTS] long (H=0)
        vocab_paren_delta: Optional[torch.Tensor] = None,  # [V] long
        vocab_paren_min: Optional[torch.Tensor] = None,    # [V] long
        vocab_ring_tables: Optional[Dict[str, torch.Tensor]] = None,
        draft_mem: Optional[torch.Tensor] = None,          # [B, A, D] optional EvoEdit draft memory
        draft_mask: Optional[torch.Tensor] = None,         # [B, A] bool
        temp_vec: Optional[torch.Tensor] = None,           # [B] optional per-row temperature for single-batch multi-T!
        use_kv_cache: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Batched Formula-Exact + Parenthesis-Balanced Causal Canonical 2D SMILES Generation!

        Returns:
          - `seq_ids`: [B, T] generated token sequences starting with [BOS] and ending with [EOS]/[PAD]
          - `seq_logprob`: [B] sum of token log-probabilities (under unmasked model distribution)
        """
        B = int(formula_vec.shape[0]) if (formula_vec is not None and formula_vec.shape[0] > cond_ctx.shape[0]) else int(cond_ctx.shape[0])
        if temp_vec is not None and temp_vec.shape[0] > B:
            B = int(temp_vec.shape[0])
        device = cond_ctx.device
        V = self.vocab_size
        max_new_tokens = min(int(max_new_tokens), int(self.rope_cos.shape[2]))

        seq = torch.full((B, 1), self.bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        seq_logprob = torch.zeros(B, dtype=torch.float32, device=device)

        can_cache = bool(use_kv_cache) and (not (self.use_edit_adapter and draft_mem is not None and draft_mask is not None))
        kv_cache = None
        if cond_ctx is not None and cond_ctx.shape[1] > 0:
            c0 = cond_ctx[:, 0:1, :]
            if c0.shape[0] < B and B % c0.shape[0] == 0:
                cond_ctx_0 = c0.repeat_interleave(B // c0.shape[0], dim=0)
            else:
                cond_ctx_0 = c0
        else:
            cond_ctx_0 = None
        if can_cache:
            kv_cache = trunk.prepare_kv_cache(
                batch_size=B,
                max_seq_len=max_new_tokens + 1,
                cond_ctx=cond_ctx,
                cond_mask=cond_mask,
                peak_ctx=peak_ctx,
                peak_mask=peak_mask,
                device=device,
            )
        else:
            if cond_ctx.shape[0] < B and B % cond_ctx.shape[0] == 0:
                g_c = B // cond_ctx.shape[0]
                cond_ctx = cond_ctx.repeat_interleave(g_c, dim=0)
                cond_mask = cond_mask.repeat_interleave(g_c, dim=0)
            if peak_ctx is not None and peak_ctx.shape[0] == 1 and B > 1:
                peak_ctx = peak_ctx.expand(B, -1, -1)
                if peak_mask is not None and peak_mask.shape[0] == 1:
                    peak_mask = peak_mask.expand(B, -1)

        use_budget = (
            vocab_heavy_atoms is not None
            and formula_vec is not None
            and has_formula is not None
            and bool(has_formula.any().item())
        )
        if use_budget:
            v_atoms = vocab_heavy_atoms.to(device=device, dtype=torch.long)  # [V, E]
            rem_heavy = formula_vec.to(device=device, dtype=torch.long).clone()
            rem_heavy[:, ELEMENT_TO_ID["H"]] = 0
            hf_b = has_formula.to(device=device, dtype=torch.bool)
        else:
            v_atoms = rem_heavy = hf_b = None

        use_paren = (vocab_paren_delta is not None and vocab_paren_min is not None)
        if use_paren:
            p_delta = vocab_paren_delta.to(device=device, dtype=torch.long)  # [V]
            p_min = vocab_paren_min.to(device=device, dtype=torch.long)      # [V]
            open_parens = torch.zeros(B, dtype=torch.long, device=device)
        else:
            p_delta = p_min = open_parens = None

        use_ring = (vocab_ring_tables is not None)
        if use_ring:
            r_xor_out = vocab_ring_tables["ring_xor_out"].to(device=device, dtype=torch.long)
            r_xor_in = vocab_ring_tables["ring_xor_in"].to(device=device, dtype=torch.long)
            end_brk_out = vocab_ring_tables["end_brk_out"].to(device=device, dtype=torch.bool)
            end_brk_in = vocab_ring_tables["end_brk_in"].to(device=device, dtype=torch.bool)
            brk_ok_out = vocab_ring_tables["brk_ok_out"].to(device=device, dtype=torch.bool)
            brk_ok_in = vocab_ring_tables["brk_ok_in"].to(device=device, dtype=torch.bool)
            open_rings = torch.zeros(B, dtype=torch.long, device=device)
            in_bracket = torch.zeros(B, dtype=torch.bool, device=device)
        else:
            r_xor_out = r_xor_in = end_brk_out = end_brk_in = brk_ok_out = brk_ok_in = open_rings = in_bracket = None

        # Always forbid PAD, MASK, BOS, UNK during causal content generation
        base_ok = torch.ones(V, dtype=torch.bool, device=device)
        for sid in (self.pad_id, self.mask_id, self.bos_id, self.unk_id):
            if 0 <= sid < V:
                base_ok[sid] = False

        for step in range(max_new_tokens):
            if finished.all():
                break
            if kv_cache is not None:
                logits = self.forward_logits_step(
                    trunk, seq[:, -1:], pos=step, cond_ctx_0=cond_ctx_0, cache=kv_cache,
                ).float()
            else:
                t_mask = seq != self.pad_id
                logits = self.forward_logits(
                    trunk, seq, t_mask, cond_ctx, cond_mask, peak_ctx, peak_mask,
                    draft_mem=draft_mem, draft_mask=draft_mask,
                )[:, -1, :].float()
            raw_logp = F.log_softmax(logits, dim=-1)

            # Build per-row exact feasibility mask
            feas = base_ok.unsqueeze(0).expand(B, V).clone()
            rem_sum = None
            if use_budget and v_atoms is not None and rem_heavy is not None and hf_b is not None:
                # 1) Hard zero-overflow on all heavy elements
                no_over = (v_atoms.unsqueeze(0) <= rem_heavy.unsqueeze(1)).all(dim=-1)  # [B, V]
                feas = torch.where(hf_b.unsqueeze(1), feas & no_over, feas)
                # 2) Hard [EOS] gate: cannot terminate while heavy atoms remain (except final step fallback)
                rem_sum = rem_heavy.sum(dim=-1)  # [B]
                if step < max_new_tokens - 1:
                    need_more = hf_b & (rem_sum > 0)
                    feas[need_more, self.eos_id] = False
                # 3) Don't allow [EOS] at step 0
                if step == 0:
                    feas[:, self.eos_id] = False
            elif step == 0:
                feas[:, self.eos_id] = False

            if use_paren and p_min is not None and open_parens is not None:
                paren_ok = (open_parens.unsqueeze(1) + p_min.unsqueeze(0)) >= 0
                feas = feas & paren_ok
                if step < max_new_tokens - 1:
                    has_open = open_parens > 0
                    feas[has_open, self.eos_id] = False

            if use_ring and open_rings is not None and in_bracket is not None:
                cur_brk_ok = torch.where(in_bracket.unsqueeze(1), brk_ok_in.unsqueeze(0), brk_ok_out.unsqueeze(0))
                feas = feas & cur_brk_ok
                if step < max_new_tokens - 1:
                    feas[(open_rings != 0) | in_bracket, self.eos_id] = False
                if use_budget and rem_sum is not None and hf_b is not None:
                    zero_rem = hf_b & (rem_sum == 0)
                    if zero_rem.any():
                        cur_xor = torch.where(in_bracket.unsqueeze(1), r_xor_in.unsqueeze(0), r_xor_out.unsqueeze(0))
                        opens_new = (cur_xor & (~open_rings.unsqueeze(1))) != 0
                        feas = torch.where(zero_rem.unsqueeze(1), feas & (~opens_new), feas)

            # Safety fallback: if any active row has 0 feasible tokens, allow [EOS]
            empty_row = ~feas.any(dim=-1)
            if empty_row.any():
                feas[empty_row, self.eos_id] = True

            if temp_vec is None and temperature <= 1e-4:
                next_tok = logits.masked_fill(~feas, -1e9).argmax(dim=-1)
            else:
                if temp_vec is not None:
                    tv = temp_vec.to(device=device, dtype=torch.float32)
                    scaled = (logits / tv.clamp(min=1e-4).unsqueeze(1)).masked_fill(~feas, -1e9)
                else:
                    tv = None
                    scaled = (logits / temperature).masked_fill(~feas, -1e9)
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                    probs_s = F.softmax(sorted_logits, dim=-1)
                    cum_p = torch.cumsum(probs_s, dim=-1)
                    # Standard nucleus sampling: retain the token that first crosses top_p!
                    remove = cum_p > top_p
                    remove[:, 1:] = remove[:, :-1].clone()
                    remove[:, 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove, -1e9)
                    probs_f = F.softmax(sorted_logits, dim=-1)
                    pick = torch.multinomial(probs_f, 1).squeeze(-1)
                    next_tok = sorted_idx.gather(-1, pick.unsqueeze(-1)).squeeze(-1)
                else:
                    probs_f = F.softmax(scaled, dim=-1)
                    next_tok = torch.multinomial(probs_f, 1).squeeze(-1)
                if tv is not None and bool((tv <= 1e-4).any().item()):
                    greedy_tok = logits.masked_fill(~feas, -1e9).argmax(dim=-1)
                    next_tok = torch.where(tv <= 1e-4, greedy_tok, next_tok)

            # Force PAD on already-finished sequences
            next_tok = torch.where(finished, torch.full_like(next_tok, self.pad_id), next_tok)
            tok_lp = raw_logp.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)
            seq_logprob = seq_logprob + torch.where(finished, torch.zeros_like(tok_lp), tok_lp)

            if use_budget and v_atoms is not None and rem_heavy is not None and hf_b is not None:
                upd = (~finished) & hf_b
                if upd.any():
                    rem_heavy[upd] = (rem_heavy[upd] - v_atoms[next_tok[upd]]).clamp(min=0)
            if use_paren and p_delta is not None and open_parens is not None:
                upd_p = ~finished
                if upd_p.any():
                    open_parens[upd_p] = (open_parens[upd_p] + p_delta[next_tok[upd_p]]).clamp(min=0)
            if use_ring and open_rings is not None and in_bracket is not None:
                upd_r = (~finished) & (next_tok != self.eos_id)
                if upd_r.any():
                    at = next_tok[upd_r]
                    ab = in_bracket[upd_r]
                    ax = torch.where(ab, r_xor_in[at], r_xor_out[at])
                    open_rings[upd_r] = open_rings[upd_r] ^ ax
                    in_bracket[upd_r] = torch.where(ab, end_brk_in[at], end_brk_out[at])

            finished = finished | (next_tok == self.eos_id)
            seq = torch.cat([seq, next_tok.unsqueeze(1)], dim=1)

        return seq, seq_logprob

    @torch.no_grad()
    def generate_formula_exact_beam(
        self,
        trunk: SharedChemTrunk,
        cond_ctx: torch.Tensor,            # [1, L_c, D] single condition
        cond_mask: torch.Tensor,           # [1, L_c] bool
        peak_ctx: Optional[torch.Tensor] = None,
        peak_mask: Optional[torch.Tensor] = None,
        beam_size: int = 16,
        max_new_tokens: int = 36,
        formula_vec: Optional[torch.Tensor] = None,        # [1, N_ELEMENTS] long
        has_formula: Optional[torch.Tensor] = None,        # [1] bool
        vocab_heavy_atoms: Optional[torch.Tensor] = None,  # [V, N_ELEMENTS] long
        vocab_paren_delta: Optional[torch.Tensor] = None,  # [V] long
        vocab_paren_min: Optional[torch.Tensor] = None,    # [V] long
        vocab_ring_tables: Optional[Dict[str, torch.Tensor]] = None,
        use_kv_cache: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact Formula-Exact + Parenthesis-Balanced Beam Search finding top-K global MAP SMILES modes!"""
        assert cond_ctx.shape[0] == 1, "generate_formula_exact_beam expects batch size 1 condition"
        device = cond_ctx.device
        V = self.vocab_size
        K = int(beam_size)
        max_new_tokens = min(int(max_new_tokens), int(self.rope_cos.shape[2]))

        kv_cache = None
        cond_ctx_0 = cond_ctx[:, 0:1, :] if (cond_ctx is not None and cond_ctx.shape[1] > 0) else None
        if use_kv_cache:
            kv_cache = trunk.prepare_kv_cache(
                batch_size=1,
                max_seq_len=max_new_tokens + 1,
                cond_ctx=cond_ctx,
                cond_mask=cond_mask,
                peak_ctx=peak_ctx,
                peak_mask=peak_mask,
                device=device,
            )

        use_budget = (
            vocab_heavy_atoms is not None
            and formula_vec is not None
            and has_formula is not None
            and bool(has_formula[0].item())
        )
        v_atoms = vocab_heavy_atoms.to(device=device, dtype=torch.long) if use_budget else None
        use_paren = (vocab_paren_delta is not None and vocab_paren_min is not None)
        p_delta = vocab_paren_delta.to(device=device, dtype=torch.long) if use_paren else None
        p_min = vocab_paren_min.to(device=device, dtype=torch.long) if use_paren else None
        use_ring = (vocab_ring_tables is not None)
        if use_ring:
            r_xor_out = vocab_ring_tables["ring_xor_out"].to(device=device, dtype=torch.long)
            r_xor_in = vocab_ring_tables["ring_xor_in"].to(device=device, dtype=torch.long)
            end_brk_out = vocab_ring_tables["end_brk_out"].to(device=device, dtype=torch.bool)
            end_brk_in = vocab_ring_tables["end_brk_in"].to(device=device, dtype=torch.bool)
            brk_ok_out = vocab_ring_tables["brk_ok_out"].to(device=device, dtype=torch.bool)
            brk_ok_in = vocab_ring_tables["brk_ok_in"].to(device=device, dtype=torch.bool)
        else:
            r_xor_out = r_xor_in = end_brk_out = end_brk_in = brk_ok_out = brk_ok_in = None

        base_ok = torch.ones(V, dtype=torch.bool, device=device)
        for sid in (self.pad_id, self.mask_id, self.bos_id, self.unk_id):
            if 0 <= sid < V:
                base_ok[sid] = False

        # Start with 1 active beam at step 0, then expand to K beams
        seq = torch.full((1, 1), self.bos_id, dtype=torch.long, device=device)
        scores = torch.zeros(1, dtype=torch.float32, device=device)
        finished = torch.zeros(1, dtype=torch.bool, device=device)
        rem_heavy = formula_vec.to(device=device, dtype=torch.long).clone() if use_budget else None
        if rem_heavy is not None:
            rem_heavy[:, ELEMENT_TO_ID["H"]] = 0
        open_parens = torch.zeros(1, dtype=torch.long, device=device) if use_paren else None
        open_rings = torch.zeros(1, dtype=torch.long, device=device) if use_ring else None
        in_bracket = torch.zeros(1, dtype=torch.bool, device=device) if use_ring else None

        for step in range(max_new_tokens):
            if finished.all():
                break
            cur_k = seq.shape[0]
            if kv_cache is not None:
                logits = self.forward_logits_step(
                    trunk, seq[:, -1:], pos=step, cond_ctx_0=cond_ctx_0, cache=kv_cache,
                ).float()
            else:
                cc_b = cond_ctx.expand(cur_k, -1, -1)
                cm_b = cond_mask.expand(cur_k, -1)
                pk_c = peak_ctx.expand(cur_k, -1, -1) if peak_ctx is not None else None
                pk_m = peak_mask.expand(cur_k, -1) if peak_mask is not None else None
                t_mask = seq != self.pad_id
                logits = self.forward_logits(trunk, seq, t_mask, cc_b, cm_b, pk_c, pk_m)[:, -1, :].float()
            logp = F.log_softmax(logits, dim=-1)  # [cur_k, V]

            feas = base_ok.unsqueeze(0).expand(cur_k, V).clone()
            rem_sum = None
            if use_budget and v_atoms is not None and rem_heavy is not None:
                no_over = (v_atoms.unsqueeze(0) <= rem_heavy.unsqueeze(1)).all(dim=-1)
                feas = feas & no_over
                rem_sum = rem_heavy.sum(dim=-1)
                if step < max_new_tokens - 1:
                    feas[rem_sum > 0, self.eos_id] = False
            if step == 0:
                feas[:, self.eos_id] = False
            if use_paren and p_min is not None and open_parens is not None:
                feas = feas & ((open_parens.unsqueeze(1) + p_min.unsqueeze(0)) >= 0)
                if step < max_new_tokens - 1:
                    feas[open_parens > 0, self.eos_id] = False
            if use_ring and open_rings is not None and in_bracket is not None:
                cur_brk_ok = torch.where(in_bracket.unsqueeze(1), brk_ok_in.unsqueeze(0), brk_ok_out.unsqueeze(0))
                feas = feas & cur_brk_ok
                if step < max_new_tokens - 1:
                    feas[(open_rings != 0) | in_bracket, self.eos_id] = False
                if use_budget and rem_sum is not None:
                    zero_rem = (rem_sum == 0)
                    if zero_rem.any():
                        cur_xor = torch.where(in_bracket.unsqueeze(1), r_xor_in.unsqueeze(0), r_xor_out.unsqueeze(0))
                        opens_new = (cur_xor & (~open_rings.unsqueeze(1))) != 0
                        feas = torch.where(zero_rem.unsqueeze(1), feas & (~opens_new), feas)

            empty_row = (~finished) & (~feas.any(dim=-1))
            if empty_row.any():
                feas[empty_row, self.eos_id] = True

            # Finished beams can ONLY emit PAD with 0.0 incremental logp
            cand_scores = scores.unsqueeze(1) + logp.masked_fill(~feas, -1e9)
            if finished.any():
                fin_row = torch.full((V,), -1e9, dtype=torch.float32, device=device)
                fin_row[self.pad_id] = 0.0
                cand_scores = torch.where(finished.unsqueeze(1), scores.unsqueeze(1) + fin_row.unsqueeze(0), cand_scores)

            flat = cand_scores.reshape(-1)
            top_sc, top_idx = torch.topk(flat, k=min(K, flat.numel()))
            beam_idx = top_idx // V
            tok_idx = top_idx % V

            seq = torch.cat([seq[beam_idx], tok_idx.unsqueeze(1)], dim=1)
            if kv_cache is not None:
                trunk.reorder_kv_cache(kv_cache, beam_idx)
            scores = top_sc
            prev_fin = finished[beam_idx]
            if use_budget and v_atoms is not None and rem_heavy is not None:
                rem_heavy = rem_heavy[beam_idx].clone()
                upd = ~prev_fin
                if upd.any():
                    rem_heavy[upd] = (rem_heavy[upd] - v_atoms[tok_idx[upd]]).clamp(min=0)
            if use_paren and p_delta is not None and open_parens is not None:
                open_parens = open_parens[beam_idx].clone()
                upd_p = ~prev_fin
                if upd_p.any():
                    open_parens[upd_p] = (open_parens[upd_p] + p_delta[tok_idx[upd_p]]).clamp(min=0)
            if use_ring and open_rings is not None and in_bracket is not None:
                open_rings = open_rings[beam_idx].clone()
                in_bracket = in_bracket[beam_idx].clone()
                upd_r = (~prev_fin) & (tok_idx != self.eos_id)
                if upd_r.any():
                    at = tok_idx[upd_r]
                    ab = in_bracket[upd_r]
                    ax = torch.where(ab, r_xor_in[at], r_xor_out[at])
                    open_rings[upd_r] = open_rings[upd_r] ^ ax
                    in_bracket[upd_r] = torch.where(ab, end_brk_in[at], end_brk_out[at])
            finished = prev_fin | (tok_idx == self.eos_id)

        return seq, scores
