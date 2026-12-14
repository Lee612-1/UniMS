"""Exact-Mass Connected-Fragment Spectrum Simulation Head.

Given contextualized atom embeddings H_atom [B, A, D] (already conditioned on adduct/instrument/CE)
and pre-extracted connected bond-cleavage subgraphs (masks, cut_depths, feasible ion channels):
1. Pools atom embeddings per fragment (mean + max pooling) + cut-depth & size embeddings.
2. Runs a 3-layer Fragment Transformer with AdaLN conditioning on acquisition metadata to model
   competing fragmentation pathways and consecutive cleavages.
3. Predicts nonnegative peak intensities over (F, C_ion) channels (masked by exact chemical feasibility).
4. Scatters intensities onto the EXACT official 0.01 Da bins (summing duplicate bins cleanly) and
   optimizes differentiable Cosine + Jensen-Shannon loss directly — ZERO 0.01 Da mass-defect error!
5. Computes normalized per-atom forward attribution scores S_a^sim for closed-loop refinement.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..constants import ADDUCT_UNK_ID, INSTRUMENT_UNK_ID, N_CE_BINS
from ..fragments import N_DH
from .spec_encoder import RMSNorm


class FragmentTransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int = 8, dropout: float = 0.1):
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

        self.n2 = RMSNorm(dim)
        ff = dim * 3
        self.w12 = nn.Linear(dim, 2 * ff, bias=False)
        self.w3 = nn.Linear(ff, dim, bias=False)

        # AdaLN-Zero shift/scale/gate from acquisition condition
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        frag_mask: torch.Tensor,
        cond: torch.Tensor,
        dag_bias: Optional[torch.Tensor] = None,  # [B, H, F, F] optional Fragment-DAG attention bias
    ) -> torch.Tensor:
        B, F_len, D = x.shape
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(cond).unsqueeze(1).chunk(6, dim=-1)

        h = self.n1(x) * (1.0 + sc1) + sh1
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, F_len, self.n_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k.view(B, F_len, self.n_heads, self.head_dim).transpose(1, 2))
        v = v.view(B, F_len, self.n_heads, self.head_dim).transpose(1, 2)

        pad_keys = (~frag_mask.bool())[:, None, None, :]
        if dag_bias is not None:
            bias = dag_bias.to(q.dtype).masked_fill(pad_keys, torch.finfo(q.dtype).min)
        else:
            bias = torch.zeros((B, 1, 1, F_len), dtype=q.dtype, device=q.device)
            bias = bias.masked_fill(pad_keys, torch.finfo(q.dtype).min)

        o = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=self.dropout if self.training else 0.0
        )
        o = self.out(o.transpose(1, 2).reshape(B, F_len, D))
        x = x + (1.0 + g1) * o

        h2 = self.n2(x) * (1.0 + sc2) + sh2
        u, v_ff = self.w12(h2).chunk(2, dim=-1)
        x = x + (1.0 + g2) * self.w3(F.silu(u) * v_ff)
        return x * frag_mask.unsqueeze(-1).to(x.dtype)


class FragmentSimulationHead(nn.Module):
    """Exact-mass connected-fragment simulation head supporting [M+H]+ and [M+Na]+."""

    def __init__(
        self,
        in_dim: int = 768,
        frag_dim: int = 384,
        n_layers: int = 3,
        n_heads: int = 8,
        dropout: float = 0.1,
        max_channels: int = 2 * N_DH,  # 13 for [M+H]+, up to 26 for [M+Na]+
        use_dag_bias: bool = False,
        use_cont_ce: bool = False,
    ):
        super().__init__()
        self.frag_dim = frag_dim
        self.n_heads = n_heads
        self.max_channels = max_channels
        self.use_dag_bias = use_dag_bias
        self.use_cont_ce = use_cont_ce

        # Fragment pooling: [mean_pool, comp_mean, cut_in_mean, cut_out_mean, global_mol] + 10 physics scalars
        self.frag_in = nn.Sequential(
            nn.Linear(5 * in_dim + 10, frag_dim),
            nn.GELU(),
            nn.Linear(frag_dim, frag_dim),
            nn.LayerNorm(frag_dim),
        )
        self.depth_emb = nn.Embedding(8, frag_dim)

        self.adduct_emb = nn.Embedding(ADDUCT_UNK_ID + 1, frag_dim)
        self.inst_emb = nn.Embedding(INSTRUMENT_UNK_ID + 1, frag_dim)
        self.ce_emb = nn.Embedding(N_CE_BINS, frag_dim)

        if use_cont_ce:
            # Smooth continuous sinusoidal + polynomial collision energy conditioning (interpolates unseen eV!)
            self.ce_cont_mlp = nn.Sequential(
                nn.Linear(13, frag_dim),
                nn.SiLU(),
                nn.Linear(frag_dim, frag_dim),
            )
            nn.init.zeros_(self.ce_cont_mlp[-1].weight)
            nn.init.zeros_(self.ce_cont_mlp[-1].bias)
        else:
            self.ce_cont_mlp = None

        if use_dag_bias:
            # Pairwise Fragment-DAG relational bias: [i⊂j (child->parent), j⊂i (parent->child), Jaccard(i,j), Δmass]
            self.dag_bias_mlp = nn.Sequential(
                nn.Linear(4, n_heads * 2),
                nn.GELU(),
                nn.Linear(n_heads * 2, n_heads),
            )
            nn.init.zeros_(self.dag_bias_mlp[-1].weight)
            nn.init.zeros_(self.dag_bias_mlp[-1].bias)
            # Neutral-loss & fragment elemental composition projection (10 heavy elements + 10 NL elements)
            self.nl_elem_proj = nn.Linear(20, frag_dim, bias=False)
            nn.init.zeros_(self.nl_elem_proj.weight)
        else:
            self.dag_bias_mlp = None
            self.nl_elem_proj = None

        self.blocks = nn.ModuleList(
            [FragmentTransformerBlock(frag_dim, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(frag_dim)
        # Presence-gated intensity factorization: sigmoid(exist) * softplus(amp) -> crisp zero sparsity!
        self.amp_head = nn.Linear(frag_dim, max_channels)
        self.exist_head = nn.Linear(frag_dim, max_channels)
        nn.init.constant_(self.exist_head.bias, -2.5)

    def forward(
        self,
        atom_emb: torch.Tensor,          # [B, A, D]
        global_mol_emb: torch.Tensor,    # [B, D]
        frag_masks: torch.Tensor,        # [B, F, A] bool
        frag_valid: torch.Tensor,        # [B, F] bool
        frag_depths: torch.Tensor,       # [B, F] long
        frag_mass_norm: torch.Tensor,    # [B, F] float (base_mass / 1005)
        frag_mass_frac: torch.Tensor,    # [B, F] float (base_mass / parent_mass)
        frag_atom_frac: torch.Tensor,    # [B, F] float (frag_atoms / parent_atoms)
        frag_is_parent: torch.Tensor,    # [B, F] float
        adduct_id: torch.Tensor,         # [B] long
        inst_id: torch.Tensor,           # [B] long
        ce_bin: torch.Tensor,            # [B] long
        feasible_mask: torch.Tensor,     # [B, F, C] bool (C <= max_channels)
        atom_mask: Optional[torch.Tensor] = None,  # [B, A] bool (for neutral-loss & cleavage-site pooling)
        bond_mat: Optional[torch.Tensor] = None,   # [B, A, A] long (0=none,1=single,2=double,3=triple,4=arom)
        atomic_nums: Optional[torch.Tensor] = None,  # [B, A] long (optional for exact neutral-loss composition)
    ) -> torch.Tensor:
        """Returns nonnegative predicted intensities [B, F, C] masked by exact chemical feasibility."""
        B, F_len, A = frag_masks.shape
        C = feasible_mask.shape[-1]
        dt = atom_emb.dtype

        # 1) Mean pool over fragment atoms
        mf = frag_masks.to(dt)  # [B, F, A]
        counts = mf.sum(dim=-1, keepdim=True).clamp(min=1.0)
        mean_pool = torch.bmm(mf, atom_emb) / counts  # [B, F, D]

        # 2) Neutral-loss complement pooling + Cleavage-site boundary pooling + Broken-bond order histogram
        if atom_mask is not None:
            comp_mask_b = atom_mask.unsqueeze(1) & (~frag_masks)  # [B, F, A]
            cm = comp_mask_b.to(dt)
            comp_cnt = cm.sum(dim=-1, keepdim=True)
            comp_mean = (torch.bmm(cm, atom_emb) / comp_cnt.clamp(min=1.0)) * (comp_cnt > 0.5).to(dt)
        else:
            comp_mask_b = None
            cm = None
            comp_mean = global_mol_emb.unsqueeze(1) - mean_pool

        if atom_mask is not None and bond_mat is not None and comp_mask_b is not None and cm is not None:
            valid_pair = atom_mask[:, :, None] & atom_mask[:, None, :]
            adj = ((bond_mat > 0) & valid_pair).to(dt)  # [B, A, A]
            cut_in_b = frag_masks & (torch.bmm(cm, adj) > 0.5)
            cut_out_b = comp_mask_b & (torch.bmm(mf, adj) > 0.5)
            ci = cut_in_b.to(dt)
            co = cut_out_b.to(dt)
            ci_cnt = ci.sum(dim=-1, keepdim=True)
            co_cnt = co.sum(dim=-1, keepdim=True)
            cut_in_mean = (torch.bmm(ci, atom_emb) / ci_cnt.clamp(min=1.0)) * (ci_cnt > 0.5).to(dt)
            cut_out_mean = (torch.bmm(co, atom_emb) / co_cnt.clamp(min=1.0)) * (co_cnt > 0.5).to(dt)

            nb_list = []
            for bt in (1, 2, 3, 4, 5):
                adj_bt = ((bond_mat == bt) & valid_pair).to(dt)
                nb_bt = (torch.bmm(mf, adj_bt) * cm).sum(dim=-1)  # [B, F] exact broken bonds of order bt
                nb_list.append(nb_bt)
            nb_tot = (torch.bmm(mf, adj) * cm).sum(dim=-1)  # exact total broken bonds (incl. bond type 5)
            int_bonds_per_atom = (0.5 * (torch.bmm(mf, adj) * mf).sum(dim=-1)) / counts.squeeze(-1)
            bond_scalars = torch.stack(
                [
                    nb_list[0] / 4.0, nb_list[1] / 4.0, nb_list[2] / 4.0, nb_list[3] / 4.0,
                    nb_tot / 4.0, int_bonds_per_atom,
                ],
                dim=-1,
            ).to(dt)
        else:
            cut_in_mean = torch.zeros_like(mean_pool)
            cut_out_mean = torch.zeros_like(mean_pool)
            bond_scalars = torch.zeros((B, F_len, 6), dtype=dt, device=atom_emb.device)

        base_scalars = torch.stack([frag_mass_norm, frag_mass_frac, frag_atom_frac, frag_is_parent], dim=-1).to(dt)
        feat = torch.cat(
            [
                mean_pool,
                comp_mean,
                cut_in_mean,
                cut_out_mean,
                global_mol_emb.unsqueeze(1).expand(-1, F_len, -1),
                base_scalars,
                bond_scalars,
            ],
            dim=-1,
        )
        x = self.frag_in(feat) + self.depth_emb(frag_depths.clamp(0, 7))
        if self.nl_elem_proj is not None and atomic_nums is not None:
            # Exact heavy-element counts for fragment & lost neutral (C, N, O, F, P, S, Cl, Br, I, other)
            z_lut = torch.tensor([6, 7, 8, 9, 15, 16, 17, 35, 53], device=atom_emb.device, dtype=atomic_nums.dtype)
            eq = (atomic_nums.unsqueeze(-1) == z_lut[None, None, :])  # [B, A, 9]
            other = ((atomic_nums > 0) & (~eq.any(dim=-1))).unsqueeze(-1)
            elem_oh = torch.cat([eq, other], dim=-1).to(dt)  # [B, A, 10]
            frag_el = torch.bmm(mf, elem_oh) / 10.0  # [B, F, 10]
            if cm is not None:
                nl_el = torch.bmm(cm, elem_oh) / 10.0
            else:
                tot_el = elem_oh.sum(dim=1, keepdim=True) / 10.0
                nl_el = (tot_el - frag_el).clamp(min=0.0)
            x = x + self.nl_elem_proj(torch.cat([frag_el, nl_el], dim=-1))
        x = x * frag_valid.unsqueeze(-1).to(x.dtype)

        cond = self.adduct_emb(adduct_id) + self.inst_emb(inst_id) + self.ce_emb(ce_bin)
        if self.ce_cont_mlp is not None:
            is_known = (ce_bin < (N_CE_BINS - 1)).float()
            ce_norm = ((ce_bin.clamp(max=N_CE_BINS - 2).float() * 2.0 + 1.0) / 100.0) * is_known
            freqs = torch.tensor([0.1, 0.25, 0.5, 1.0, 2.0], device=ce_bin.device, dtype=torch.float32)
            ang = 2.0 * math.pi * ce_norm.unsqueeze(-1) / freqs[None, :]
            ce_feat = torch.cat(
                [torch.sin(ang), torch.cos(ang), ce_norm.unsqueeze(-1), (ce_norm * ce_norm).unsqueeze(-1), is_known.unsqueeze(-1)],
                dim=-1,
            ).to(dt)
            cond = cond + self.ce_cont_mlp(ce_feat)

        dag_bias = None
        if self.dag_bias_mlp is not None:
            mf32 = frag_masks.float()
            inter = torch.bmm(mf32, mf32.transpose(1, 2))  # [B, F, F]
            cnt_i = mf32.sum(dim=-1, keepdim=True).clamp(min=1.0)
            cnt_j = cnt_i.transpose(1, 2)
            is_child_of = ((inter >= cnt_i - 0.5) & (cnt_i < cnt_j)).float()
            is_parent_of = ((inter >= cnt_j - 0.5) & (cnt_j < cnt_i)).float()
            jaccard = inter / (cnt_i + cnt_j - inter).clamp(min=1.0)
            dmass = (frag_mass_norm.float().unsqueeze(2) - frag_mass_norm.float().unsqueeze(1)).clamp(-1.0, 1.0)
            dag_feat = torch.stack([is_child_of, is_parent_of, jaccard, dmass], dim=-1).to(dt)
            dag_bias = self.dag_bias_mlp(dag_feat).permute(0, 3, 1, 2).contiguous()  # [B, H, F, F]

        for blk in self.blocks:
            x = blk(x, frag_valid, cond, dag_bias=dag_bias)

        h_out = self.final_norm(x)
        amp_logits = self.amp_head(h_out)[..., :C].float()
        exist_logits = self.exist_head(h_out)[..., :C].float()
        intensities = (torch.sigmoid(exist_logits) * F.softplus(amp_logits)) * (feasible_mask & frag_valid.unsqueeze(-1)).float()
        return intensities

    @staticmethod
    def sparse_spectral_loss(
        pred_int: torch.Tensor,              # [B, F, C] float32 >= 0
        pred_bins: torch.Tensor,             # [B, F, C] int64 official bin indices (-1 if infeasible)
        target_bins_list: List[torch.Tensor],
        target_vals_list: List[torch.Tensor],
        js_weight: float = 1.0,
        sqrt_cos_weight: float = 0.30,
        noprec_cos_weight: float = 0.0,
        precursor_bins: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Exact differentiable 0.01 Da Cosine + Sqrt-Cosine + JS loss using sparse union-of-active-bins scatter!

        Zero dense 100,500-bin allocation; handles duplicate-bin summation identically to official eval.
        Strong JS weight (`1.0`) + Sqrt-Cosine (`0.30`) suppresses diffuse false-positive tail intensity
        and lifts both JS similarity and Sim-Ret ranking simultaneously.
        """
        B = pred_int.shape[0]
        device = pred_int.device
        cos_losses = []
        scos_losses = []
        js_losses = []
        cos_vals = []
        js_vals = []
        use_noprec = noprec_cos_weight > 0.0 and precursor_bins is not None
        noprec_cosines = []
        if use_noprec:
            precursor_bins = precursor_bins.to(device)

        log2 = math.log(2.0)
        eps = 1e-8

        for i in range(B):
            pb = pred_bins[i].reshape(-1)
            pi = pred_int[i].reshape(-1)
            valid = pb >= 0
            pb = pb[valid]
            pi = pi[valid]

            tb = target_bins_list[i].to(device)
            tv = target_vals_list[i].to(device)
            if len(tb) == 0 or len(pb) == 0:
                continue

            # Map union of predicted & target bins to compact indices [0 .. U-1]
            all_b = torch.cat([pb, tb], dim=0)
            uniq_b, inv = torch.unique(all_b, return_inverse=True)
            U = len(uniq_b)
            n_p = len(pb)

            p_vec = torch.zeros(U, dtype=torch.float32, device=device)
            p_vec.scatter_add_(0, inv[:n_p], pi)
            t_vec = torch.zeros(U, dtype=torch.float32, device=device)
            t_vec.scatter_add_(0, inv[n_p:], tv.float())

            # Standard Cosine similarity loss
            dot = (p_vec * t_vec).sum()
            denom = p_vec.norm() * t_vec.norm() + eps
            cos = (dot / denom).clamp(0.0, 1.0)
            cos_losses.append(1.0 - cos)
            cos_vals.append(float(cos.detach().item()))

            if use_noprec:
                # The reference sums duplicates in float64. Accumulate separately so the
                # original float32 objectives and their gradients stay unchanged.
                is_prec = uniq_b == precursor_bins[i]
                t_frag = torch.zeros_like(t_vec, dtype=torch.float64)
                t_frag.scatter_add_(0, inv[n_p:], tv.double()).masked_fill_(is_prec, 0.0)
                t_norm = t_frag.norm()
                if t_norm > eps:
                    p_frag = torch.zeros_like(p_vec, dtype=torch.float64)
                    p_frag.scatter_add_(0, inv[:n_p], pi.double()).masked_fill_(is_prec, 0.0)
                    norm_product = p_frag.norm() * t_norm
                    denom_frag = torch.where(norm_product > 0, norm_product.clamp_min(1e-18), 1.0)
                    noprec_cosines.append(((p_frag * t_frag).sum() / denom_frag).clamp(0.0, 1.0))

            # Sqrt-intensity Cosine loss (emphasizes diagnostic medium/low-intensity fragment ions!)
            sp = torch.sqrt(p_vec.clamp(min=0.0) + eps)
            st = torch.sqrt(t_vec.clamp(min=0.0) + eps)
            scos = ((sp * st).sum() / (sp.norm() * st.norm() + eps)).clamp(0.0, 1.0)
            scos_losses.append(1.0 - scos)

            # Differentiable Jensen-Shannon loss on normalized L1 probability distributions
            p_prob = p_vec / (p_vec.sum() + eps)
            t_prob = t_vec / (t_vec.sum() + eps)
            m_prob = 0.5 * (p_prob + t_prob)
            kl_p = (p_prob * torch.log((p_prob + eps) / (m_prob + eps))).sum()
            kl_t = (t_prob * torch.log((t_prob + eps) / (m_prob + eps))).sum()
            js_div = (0.5 * (kl_p + kl_t) / log2).clamp(0.0, 1.0)
            js_losses.append(js_div)
            js_vals.append(float(1.0 - js_div.detach().item()))

        if not cos_losses:
            zero = pred_int.sum() * 0.0
            stats = {"sim_cos_train": 0.0, "sim_js_train": 0.0}
            if use_noprec:
                stats["sim_noprec_cos_train"] = 0.0
            return zero, stats

        loss_cos = torch.stack(cos_losses).mean()
        loss_scos = torch.stack(scos_losses).mean()
        loss_js = torch.stack(js_losses).mean()
        loss = loss_cos + sqrt_cos_weight * loss_scos + js_weight * loss_js
        stats = {}
        if use_noprec:
            stats["sim_noprec_cos_train"] = 0.0
            if noprec_cosines:
                noprec_cos = torch.stack(noprec_cosines).mean()
                loss = loss + noprec_cos_weight * (1.0 - noprec_cos).float()
                stats["sim_noprec_cos_train"] = noprec_cos.item()
        return loss, {
            **stats,
            "sim_loss": float(loss.item()),
            "sim_cos_train": float(np.mean(cos_vals)),
            "sim_js_train": float(np.mean(js_vals)),
        }


def compute_normalized_atom_sim_attribution(
    pred_int: np.ndarray,       # [F, C] predicted intensities
    pred_bins: np.ndarray,      # [F, C] official 0.01 Da bin indices (-1 infeasible)
    frag_masks: np.ndarray,     # [F, A] bool atom membership
    exp_bins: np.ndarray,       # [M] experimental observed bin indices
    exp_vals: np.ndarray,       # [M] experimental observed intensities
    halluc_penalty: float = 0.5,
) -> np.ndarray:
    """Fragment-count-normalized & bin-credit-split per-atom forward consistency scores in [-1, 1].

    Fixes the hub-atom bias identified in Codex audit:
    1. When multiple fragments land in the same matched bin, bin credit is split proportionally to
       each fragment's intensity contribution to that bin.
    2. Each atom's accumulated score is normalized by its total fragment participation weight so
       central hub atoms do not automatically dominate over peripheral functional groups!
    """
    F_len, A = frag_masks.shape
    exp_map = {int(b): float(v) for b, v in zip(exp_bins, exp_vals)}
    max_exp = max(exp_map.values()) if exp_map else 1.0

    # Aggregate total predicted intensity per bin
    bin_total_pred: Dict[int, float] = {}
    F_c = pred_int.shape[1]
    for f in range(F_len):
        for c in range(F_c):
            b = int(pred_bins[f, c])
            v = float(pred_int[f, c])
            if b >= 0 and v > 1e-4:
                bin_total_pred[b] = bin_total_pred.get(b, 0.0) + v

    max_pred = max(bin_total_pred.values()) if bin_total_pred else 1.0
    atom_num = np.zeros(A, dtype=np.float64)
    atom_den = np.zeros(A, dtype=np.float64)

    for f in range(F_len):
        atoms_f = frag_masks[f]
        if not atoms_f.any():
            continue
        frag_credit = 0.0
        frag_weight = 0.0
        for c in range(F_c):
            b = int(pred_bins[f, c])
            v = float(pred_int[f, c])
            if b < 0 or v <= 1e-4:
                continue
            share = v / max(bin_total_pred.get(b, v), 1e-12)
            v_norm = v / max(max_pred, 1e-12)
            if b in exp_map:
                e_norm = exp_map[b] / max(max_exp, 1e-12)
                w = share * math.sqrt(v_norm * e_norm)
                frag_credit += w
                frag_weight += w
            else:
                w = share * v_norm
                frag_credit -= halluc_penalty * w
                frag_weight += w
        if frag_weight > 0.0:
            atom_num[atoms_f] += frag_credit
            atom_den[atoms_f] += frag_weight

    scores = np.where(atom_den > 1e-12, atom_num / np.maximum(atom_den, 1e-12), 0.0)
    return np.clip(scores, -1.0, 1.0).astype(np.float32)
