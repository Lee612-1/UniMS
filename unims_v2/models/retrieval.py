"""Fine-grained Peak<->Atom Bidirectional MaxSim Retrieval Head (FLARE + JESTR).

Key safeguards (learned from MassSpecGym v1.5 Audit + Codex review):
- Strict padding masking (-1e4 before .max()) so padded peaks/atoms NEVER win max.
- Same-connectivity (inchikey14) positive masking in in-batch InfoNCE so repeated spectra
  of the same molecule are NEVER treated as false negatives!
- Hard isobaric/isomeric candidate contrastive loss (JESTR-style) using train-fold decoys.
- Exposes normalized per-atom inverse spectral support S_a^ret for closed-loop refinement.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .spec_encoder import RMSNorm


class MaxSimRetrievalHead(nn.Module):
    def __init__(self, in_dim: int = 768, proj_dim: int = 256):
        super().__init__()
        self.proj_spec = nn.Sequential(
            RMSNorm(in_dim),
            nn.Linear(in_dim, proj_dim, bias=False),
        )
        self.proj_mol = nn.Sequential(
            RMSNorm(in_dim),
            nn.Linear(in_dim, proj_dim, bias=False),
        )
        # Learnable logit scale (initialized to ~1/0.07 = 14.3, clamped <= 100)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.3)))

    def project_spec(self, peak_emb: torch.Tensor, peak_mask: torch.Tensor) -> torch.Tensor:
        z = F.normalize(self.proj_spec(peak_emb.float()), dim=-1)
        return z * peak_mask.unsqueeze(-1).float()

    def project_mol(self, atom_emb: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
        z = F.normalize(self.proj_mol(atom_emb.float()), dim=-1)
        return z * atom_mask.unsqueeze(-1).float()

    @staticmethod
    def pairwise_maxsim(
        s: torch.Tensor,          # [Bs, P, D] L2-normalized
        s_mask: torch.Tensor,     # [Bs, P] bool
        m: torch.Tensor,          # [Bm, A, D] L2-normalized
        m_mask: torch.Tensor,     # [Bm, A] bool
    ) -> torch.Tensor:
        """Compute [Bs, Bm] symmetric Peak<->Atom MaxSim matrix with strict padding exclusion."""
        # [Bs, Bm, P, A]
        sim = torch.einsum("spd,mad->smpa", s, m)

        # Peak -> Atom: mask padded atoms BEFORE max over A
        sim_p2a = sim.masked_fill(~m_mask[None, :, None, :], -1e4)
        max_p2a = sim_p2a.max(dim=-1).values  # [Bs, Bm, P]
        s_f = s_mask.float()[:, None, :]
        score_p2a = (max_p2a * s_f).sum(dim=-1) / s_f.sum(dim=-1).clamp(min=1.0)

        # Atom -> Peak: mask padded peaks BEFORE max over P
        sim_a2p = sim.masked_fill(~s_mask[:, None, :, None], -1e4)
        max_a2p = sim_a2p.max(dim=-2).values  # [Bs, Bm, A]
        m_f = m_mask.float()[None, :, :]
        score_a2p = (max_a2p * m_f).sum(dim=-1) / m_f.sum(dim=-1).clamp(min=1.0)

        return 0.5 * (score_p2a + score_a2p)

    @staticmethod
    def paired_maxsim_and_atom_support(
        s: torch.Tensor,          # [B, P, D]
        s_mask: torch.Tensor,     # [B, P] bool
        m: torch.Tensor,          # [B, A, D]
        m_mask: torch.Tensor,     # [B, A] bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Matched-row [B] MaxSim scores + [B, A] per-atom inverse spectral support max_p <s_p, m_a>."""
        sim = torch.einsum("bpd,bad->bpa", s, m)  # [B, P, A]

        sim_p2a = sim.masked_fill(~m_mask[:, None, :], -1e4)
        max_p2a = sim_p2a.max(dim=-1).values
        s_f = s_mask.float()
        score_p2a = (max_p2a * s_f).sum(dim=-1) / s_f.sum(dim=-1).clamp(min=1.0)

        sim_a2p = sim.masked_fill(~s_mask[:, :, None], -1e4)
        atom_support = sim_a2p.max(dim=-2).values  # [B, A]
        m_f = m_mask.float()
        score_a2p = (atom_support * m_f).sum(dim=-1) / m_f.sum(dim=-1).clamp(min=1.0)

        return 0.5 * (score_p2a + score_a2p), atom_support * m_f

    def inbatch_loss(
        self,
        peak_emb: torch.Tensor,
        peak_mask: torch.Tensor,
        atom_emb: torch.Tensor,
        atom_mask: torch.Tensor,
        inchikey_ids: torch.Tensor,   # [B] int64 unique molecule group ID (masks same-mol false negs!)
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        s = self.project_spec(peak_emb, peak_mask)
        m = self.project_mol(atom_emb, atom_mask)
        sim = self.pairwise_maxsim(s, peak_mask, m, atom_mask)  # [B, B]
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = sim * scale

        B = logits.shape[0]
        eye = torch.eye(B, dtype=torch.bool, device=logits.device)
        same_mol = inchikey_ids[:, None] == inchikey_ids[None, :]
        # Mask out off-diagonal false negatives sharing the same inchikey14!
        false_neg = same_mol & ~eye
        logits_masked = logits.masked_fill(false_neg, -1e4)

        targets = torch.arange(B, device=logits.device)
        loss_s2m = F.cross_entropy(logits_masked, targets)
        loss_m2s = F.cross_entropy(logits_masked.T, targets)
        loss = 0.5 * (loss_s2m + loss_m2s)

        with torch.no_grad():
            acc = (logits_masked.argmax(dim=-1) == targets).float().mean().item()
        return loss, {"ret_inbatch_loss": float(loss.item()), "ret_inbatch_acc": acc, "logit_scale": float(scale.item())}

    def hard_candidate_loss(
        self,
        peak_emb: torch.Tensor,          # [B, P, D]
        peak_mask: torch.Tensor,         # [B, P]
        cand_atom_emb: torch.Tensor,     # [B, K, A, D] (index 0 = positive, 1..K-1 = hard decoys)
        cand_atom_mask: torch.Tensor,    # [B, K, A]
        cand_valid: torch.Tensor,        # [B, K] bool (True = real candidate)
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        B, K, A, D = cand_atom_emb.shape
        s = self.project_spec(peak_emb, peak_mask)  # [B, P, d]
        m = self.project_mol(cand_atom_emb.reshape(B * K, A, D), cand_atom_mask.reshape(B * K, A))
        m = m.reshape(B, K, A, -1)

        # [B, K, P, A]
        sim = torch.einsum("bpd,bkad->bkpa", s, m)
        sim_p2a = sim.masked_fill(~cand_atom_mask[:, :, None, :], -1e4)
        max_p2a = sim_p2a.max(dim=-1).values  # [B, K, P]
        s_f = peak_mask.float()[:, None, :]
        score_p2a = (max_p2a * s_f).sum(dim=-1) / s_f.sum(dim=-1).clamp(min=1.0)

        sim_a2p = sim.masked_fill(~peak_mask[:, None, :, None], -1e4)
        max_a2p = sim_a2p.max(dim=-2).values  # [B, K, A]
        m_f = cand_atom_mask.float()
        score_a2p = (max_a2p * m_f).sum(dim=-1) / m_f.sum(dim=-1).clamp(min=1.0)

        scores = 0.5 * (score_p2a + score_a2p)  # [B, K]
        scale = self.logit_scale.exp().clamp(max=100.0)
        logits = (scores * scale).masked_fill(~cand_valid, -1e4)

        targets = torch.zeros(B, dtype=torch.long, device=logits.device)
        loss = F.cross_entropy(logits, targets)
        with torch.no_grad():
            acc = (logits.argmax(dim=-1) == 0).float().mean().item()
        return loss, {"ret_hard_loss": float(loss.item()), "ret_hard_acc": acc}
