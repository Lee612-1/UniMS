"""UniMS 2.0 Unified Model Wrapper + Normalized Dual-Attributed Closed-Loop Refinement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .ar_decoder import FormulaExactARHead
from .isomer_ranker import UnifiedIsomerRanker
from .mdlm import SafeMDLMHead, extract_active_fp_tokens
from .mol_encoder import MolGraphAdapter, SharedChemTrunk, inject_sim_lora_into_mol_trunk, sim_lora_context
from .retrieval import MaxSimRetrievalHead
from .simulator import FragmentSimulationHead
from .spec_encoder import SpectrumEncoder, spec_fp_lora_context


@dataclass
class UniMS2Config:
    dim: int = 768
    trunk_layers: int = 12
    trunk_heads: int = 12
    spec_dim: int = 512
    spec_layers: int = 6
    spec_heads: int = 8
    frag_dim: int = 384
    frag_layers: int = 3
    frag_heads: int = 8
    retrieval_proj_dim: int = 256
    fp_dim: int = 4096
    vocab_size: int = 2048
    mask_id: int = 1
    pad_id: int = 0
    bos_id: int = 2
    eos_id: int = 3
    dropout: float = 0.1
    shared_trunk: bool = True   # Set False ONLY for the controlled Unshared-Trunk ablation!
    use_live_peaks: bool = True # Set False ONLY for the controlled Live-Peaks-OFF ablation!
    use_subform: bool = False   # Enable 100%-internal exact-mass subformula/NL peak features (strictly gated by has_formula!)
    use_ar_decoder: bool = False  # Enable UniMS 2.5 Formula-Exact Causal Autoregressive SMILES Decoder!
    use_dag_sim: bool = False   # Enable Fragment-DAG containment bias + smooth continuous CE + NL-composition sim head
    sim_max_cuts: int = 2       # Fragment extraction depth for simulation head (2 or 3)
    sim_max_frags: int = 192    # Max extracted connected fragments for simulation head (192 or 384)
    use_sim_lora: bool = False  # Dual-mode LoRA on mol_trunk active ONLY for Simulation (bit-identical Retrieval!)
    sim_lora_rank: int = 32
    sim_lora_alpha: float = 64.0
    use_spec_fp_lora: bool = False  # Symmetric Dual-Mode LoRA + SubformDAGBias on spec_encoder ONLY for FP Bridge!
    spec_fp_lora_rank: int = 32
    spec_fp_lora_alpha: float = 64.0
    use_edit_adapter: bool = False  # Attribution-guided variable-length DEL/INS/SUB EvoEdit draft-atom adapter
    use_isomer_ranker: bool = False
    ranker_dim: int = 128
    ranker_layers: int = 2
    ranker_heads: int = 4
    ranker_in_dim: int = 0
    use_mdlm_head: bool = True
    use_deep_fp_sup: bool = False
    separate_fp_bridge: bool = False


class UniMS2(nn.Module):
    """One unified checkpoint for De Novo Generation, Fine-Grained Retrieval, and Exact-Mass Simulation."""

    def __init__(self, cfg: UniMS2Config):
        super().__init__()
        self.cfg = cfg

        self.spec_encoder = SpectrumEncoder(
            enc_dim=cfg.spec_dim,
            out_dim=cfg.dim,
            n_layers=cfg.spec_layers,
            n_heads=cfg.spec_heads,
            dropout=cfg.dropout,
            fp_dim=cfg.fp_dim,
            use_subform=cfg.use_subform,
            use_spec_fp_lora=cfg.use_spec_fp_lora,
            spec_fp_lora_rank=cfg.spec_fp_lora_rank,
            spec_fp_lora_alpha=cfg.spec_fp_lora_alpha,
            use_deep_fp_sup=cfg.use_deep_fp_sup,
            separate_fp_bridge=cfg.separate_fp_bridge,
        )
        # Shared Transformer trunk (or separate mol_trunk ONLY when shared_trunk=False ablation is active)
        self.trunk = SharedChemTrunk(
            dim=cfg.dim,
            n_layers=cfg.trunk_layers,
            n_heads=cfg.trunk_heads,
            dropout=cfg.dropout,
            enable_cross_attn=True,
        )
        self.mol_trunk = (
            self.trunk
            if cfg.shared_trunk
            else SharedChemTrunk(
                dim=cfg.dim,
                n_layers=cfg.trunk_layers,
                n_heads=cfg.trunk_heads,
                dropout=cfg.dropout,
                enable_cross_attn=False,
            )
        )

        self.mol_adapter = MolGraphAdapter(dim=cfg.dim, n_heads=cfg.trunk_heads)
        if cfg.use_sim_lora:
            if cfg.shared_trunk:
                raise ValueError("use_sim_lora=True requires shared_trunk=False so mol_trunk is isolated from trunk!")
            inject_sim_lora_into_mol_trunk(
                self.mol_trunk,
                rank=int(cfg.sim_lora_rank),
                alpha=float(cfg.sim_lora_alpha),
                dropout=min(0.1, float(cfg.dropout)),
                adapt_ffn=True,
            )
        self.retrieval_head = MaxSimRetrievalHead(in_dim=cfg.dim, proj_dim=cfg.retrieval_proj_dim)
        self.sim_head = FragmentSimulationHead(
            in_dim=cfg.dim,
            frag_dim=cfg.frag_dim,
            n_layers=cfg.frag_layers,
            n_heads=cfg.frag_heads,
            dropout=cfg.dropout,
            use_dag_bias=cfg.use_dag_sim,
            use_cont_ce=cfg.use_dag_sim,
        )
        self.mdlm_head = SafeMDLMHead(
            vocab_size=cfg.vocab_size,
            mask_id=cfg.mask_id,
            pad_id=cfg.pad_id,
            bos_id=cfg.bos_id,
            eos_id=cfg.eos_id,
            dim=cfg.dim,
            n_heads=cfg.trunk_heads,
            fp_dim=cfg.fp_dim,
            dropout=cfg.dropout,
        ) if cfg.use_mdlm_head else None
        self.ar_head = (
            FormulaExactARHead(
                vocab_size=cfg.vocab_size,
                pad_id=cfg.pad_id,
                mask_id=cfg.mask_id,
                bos_id=cfg.bos_id,
                eos_id=cfg.eos_id,
                dim=cfg.dim,
                n_heads=cfg.trunk_heads,
                fp_dim=cfg.fp_dim,
                dropout=cfg.dropout,
                use_edit_adapter=cfg.use_edit_adapter,
            )
            if cfg.use_ar_decoder
            else None
        )
        self.isomer_ranker = UnifiedIsomerRanker(
            in_dim=cfg.ranker_in_dim or UnifiedIsomerRanker.FEATURE_DIM,
            d_model=cfg.ranker_dim, n_layers=cfg.ranker_layers, n_heads=cfg.ranker_heads,
        ) if cfg.use_isomer_ranker else None

    def encode_spectrum(
        self,
        peak_feats: torch.Tensor,
        peak_mz: torch.Tensor,
        peak_mask: torch.Tensor,
        adduct_id: torch.Tensor,
        inst_id: torch.Tensor,
        ce_bin: torch.Tensor,
        formula_vec: Optional[torch.Tensor] = None,
        has_formula: Optional[torch.Tensor] = None,
        subform_feats: Optional[torch.Tensor] = None,
        for_fp: bool = False,
    ) -> Dict[str, torch.Tensor | list[torch.Tensor]]:
        with spec_fp_lora_context(bool(for_fp)):
            return self.spec_encoder(
                peak_feats, peak_mz, peak_mask, adduct_id, inst_id, ce_bin,
                formula_vec=formula_vec, has_formula=has_formula, subform_feats=subform_feats,
            )

    def encode_molecule(
        self,
        atomic_nums: torch.Tensor,
        atom_feats: torch.Tensor,
        spd: torch.Tensor,
        bond_mat: torch.Tensor,
        atom_mask: torch.Tensor,
        adduct_id: Optional[torch.Tensor] = None,
        inst_id: Optional[torch.Tensor] = None,
        ce_bin: Optional[torch.Tensor] = None,
        for_sim: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        use_sim = (
            bool(for_sim)
            if for_sim is not None
            else (adduct_id is not None or inst_id is not None or ce_bin is not None)
        )
        with sim_lora_context(self.mol_trunk, enabled=use_sim):
            return self.mol_adapter.encode(
                self.mol_trunk,
                atomic_nums,
                atom_feats,
                spd,
                bond_mat,
                atom_mask,
                adduct_id=adduct_id,
                inst_id=inst_id,
                ce_bin=ce_bin,
            )

    def forward(self, mode: str = "mdlm", **kwargs):
        """DDP-safe unified forward dispatch (NEVER bypass DDP via .module during training!)."""
        if mode == "isomer_ranker":
            if self.isomer_ranker is None:
                raise ValueError("isomer_ranker requires use_isomer_ranker=True")
            return self.isomer_ranker(**kwargs)
        if mode in ("mdlm", "mdlm_with_length", "unified") and self.mdlm_head is None:
            raise ValueError("MDLM requires use_mdlm_head=True")
        if mode == "mdlm":
            c_ctx, c_mask = self.mdlm_head.build_condition(
                kwargs["formula_vec"],
                kwargs["has_formula"],
                kwargs["fp_idx"],
                kwargs["fp_probs"],
                kwargs["fp_mask"],
            )
            return self.mdlm_head.mdlm_loss(
                self.trunk,
                kwargs["x0"],
                kwargs["token_mask"],
                kwargs["content_mask"],
                c_ctx,
                c_mask,
                peak_ctx=kwargs.get("peak_ctx"),
                peak_mask=kwargs.get("peak_mask"),
            )
        if mode == "ar":
            assert self.ar_head is not None, "mode='ar' requires UniMS2Config(use_ar_decoder=True)"
            c_ctx, c_mask = self.ar_head.build_condition(
                kwargs["formula_vec"],
                kwargs["has_formula"],
                kwargs["fp_idx"],
                kwargs["fp_probs"],
                kwargs["fp_mask"],
                fp_dense=kwargs.get("fp_dense"),
            )
            d_mem = d_msk = None
            if self.ar_head.use_edit_adapter and kwargs.get("draft_atom_emb") is not None and kwargs.get("draft_atom_mask") is not None:
                d_mem, d_msk = self.ar_head.encode_draft_memory(
                    kwargs["draft_atom_emb"],
                    kwargs["draft_atom_mask"],
                    draft_atom_support=kwargs.get("draft_atom_support"),
                    draft_keep_mask=kwargs.get("draft_keep_mask"),
                )
            return self.ar_head.ar_loss(
                self.trunk,
                kwargs["x0"],
                kwargs["token_mask"],
                c_ctx,
                c_mask,
                peak_ctx=kwargs.get("peak_ctx"),
                peak_mask=kwargs.get("peak_mask"),
                draft_mem=d_mem,
                draft_mask=d_msk,
                label_smoothing=float(kwargs.get("label_smoothing", 0.0)),
            )
        if mode == "ar_tok_logprobs":
            assert self.ar_head is not None, "mode='ar_tok_logprobs' requires UniMS2Config(use_ar_decoder=True)"
            return self.ar_head.sequence_token_logprobs(
                self.trunk,
                kwargs["seq_ids"],
                kwargs["cond_ctx"],
                kwargs["cond_mask"],
                peak_ctx=kwargs.get("peak_ctx"),
                peak_mask=kwargs.get("peak_mask"),
                feas_mask=kwargs.get("feas_mask"),
                temperature=float(kwargs.get("temperature", 1.0)),
                return_full_logprobs=bool(kwargs.get("return_full_logprobs", False)),
            )
        if mode == "mdlm_with_length":
            import torch.nn.functional as F

            c_ctx, c_mask = self.mdlm_head.build_condition(
                kwargs["formula_vec"],
                kwargs["has_formula"],
                kwargs["fp_idx"],
                kwargs["fp_probs"],
                kwargs["fp_mask"],
            )
            loss_mdlm, st = self.mdlm_head.mdlm_loss(
                self.trunk,
                kwargs["x0"],
                kwargs["token_mask"],
                kwargs["content_mask"],
                c_ctx,
                c_mask,
                peak_ctx=kwargs.get("peak_ctx"),
                peak_mask=kwargs.get("peak_mask"),
            )
            if kwargs.get("spec_global_emb") is not None and kwargs.get("len_targets") is not None:
                lp_out = self.spec_encoder.length_head(kwargs["spec_global_emb"].detach())
                l_mu = F.softplus(lp_out[:, 0].float())
                l_ls = lp_out[:, 1].float().clamp(-2.0, 4.0)
                l_var = torch.exp(2.0 * l_ls)
                lt = kwargs["len_targets"].float()
                loss_len = (
                    (0.5 * ((lt - l_mu) ** 2 / l_var + 2.0 * l_ls)).mean() * 0.2
                    + F.smooth_l1_loss(l_mu, lt) * 0.5
                )
                st["len_loss"] = float(loss_len.item())
                return loss_mdlm + loss_len, st
            return loss_mdlm, st
        if mode == "unified":
            import torch.nn.functional as F

            def _soft_tani_u(fp_logits, fp_tgt):
                p = torch.sigmoid(fp_logits.float())
                y = fp_tgt.float()
                inter = (p * y).sum(dim=-1)
                union = (p + y - p * y).sum(dim=-1).clamp(min=1e-6)
                return (1.0 - inter / union).mean()

            has_f = kwargs["has_formula"]
            spec_out = self.encode_spectrum(
                kwargs["peak_feats"], kwargs["peak_mz"], kwargs["peak_mask"],
                kwargs["adduct_id"],
                kwargs.get("spec_inst_id", kwargs["inst_id"]),
                kwargs.get("spec_ce_bin", kwargs["ce_bin"]),
                formula_vec=kwargs.get("formula_vec"),
                has_formula=has_f,
            )
            # Strictly formula-free spectrum encoding for Retrieval (zero formula leakage into MaxSim!)
            if has_f.any():
                spec_out_ret = self.encode_spectrum(
                    kwargs["peak_feats"], kwargs["peak_mz"], kwargs["peak_mask"],
                    kwargs["adduct_id"],
                    kwargs.get("spec_inst_id", kwargs["inst_id"]),
                    kwargs.get("spec_ce_bin", kwargs["ce_bin"]),
                    formula_vec=None,
                    has_formula=torch.zeros_like(has_f),
                )
            else:
                spec_out_ret = spec_out

            fp_probs = torch.sigmoid(spec_out["fp_logits"].float()).detach()
            fp_probs_cal = fp_probs * (torch.rand_like(fp_probs) > 0.25).float()
            b_idx, b_p, b_m = extract_active_fp_tokens(fp_probs_cal, threshold=0.25, max_bits=192)
            c_ctx, c_mask = self.mdlm_head.build_condition(
                kwargs["formula_vec"], has_f, b_idx, b_p, b_m
            )
            peak_ctx = spec_out["peak_emb"] if self.cfg.use_live_peaks else None
            peak_m = kwargs["peak_mask"] if self.cfg.use_live_peaks else None
            loss_mdlm, st_mdlm = self.mdlm_head.mdlm_loss(
                self.trunk,
                kwargs["x0"], kwargs["token_mask"], kwargs["content_mask"],
                c_ctx, c_mask, peak_ctx=peak_ctx, peak_mask=peak_m,
            )

            mol_b = kwargs["mol"]
            h_atom_ret, _ = self.encode_molecule(**mol_b)
            loss_ret_in, st_in = self.retrieval_head.inbatch_loss(
                spec_out_ret["peak_emb"], kwargs["peak_mask"], h_atom_ret, mol_b["atom_mask"], kwargs["ik_int"]
            )
            loss_ret_hard = loss_ret_in.new_zeros(())
            if kwargs.get("hard_mol") is not None:
                h_cand, _ = self.encode_molecule(**kwargs["hard_mol"])
                B_h, K_h = kwargs["hard_B"], kwargs["hard_K"]
                loss_ret_hard, _ = self.retrieval_head.hard_candidate_loss(
                    spec_out_ret["peak_emb"], kwargs["peak_mask"],
                    h_cand.view(B_h, K_h, h_cand.shape[1], -1),
                    kwargs["hard_mol"]["atom_mask"].view(B_h, K_h, h_cand.shape[1]),
                    kwargs["hard_valid"],
                )

            fp_w = float(kwargs.get("fp_weight", 40.0))
            loss_fp = (
                F.binary_cross_entropy_with_logits(spec_out["fp_logits"].float(), kwargs["fp_targets"]) * fp_w
                + 4.0 * _soft_tani_u(spec_out["fp_logits"], kwargs["fp_targets"])
            )
            loss_form = F.smooth_l1_loss(spec_out["formula_pred"].float(), kwargs["formula_vec"].float()) * 0.5
            var = torch.exp(2.0 * spec_out["length_log_std"].float())
            loss_len = (
                (0.5 * ((kwargs["safe_lens"] - spec_out["length_mean"].float()) ** 2 / var + 2.0 * spec_out["length_log_std"].float())).mean() * 0.1
                + F.smooth_l1_loss(spec_out["length_mean"].float(), kwargs["safe_lens"].float()) * 0.3
            )

            loss_sim = loss_ret_in.new_zeros(())
            st_sim: Dict[str, float] = {}
            sim_idx = kwargs["sim_idx"]
            sim_w = float(kwargs.get("sim_weight", 4.0))
            if sim_w > 0.0 and len(sim_idx) > 0:
                sim_mol = {k: v[sim_idx] for k, v in mol_b.items()}
                s_ad = kwargs["adduct_id"][sim_idx]
                s_in = kwargs["inst_id"][sim_idx]
                s_ce = kwargs["ce_bin"][sim_idx]
                h_atom_s, h_glob_s = self.encode_molecule(**sim_mol, adduct_id=s_ad, inst_id=s_in, ce_bin=s_ce)
                pred_int = self.sim_head(
                    h_atom_s, h_glob_s,
                    kwargs["frag_masks"], kwargs["frag_valid"], kwargs["frag_depths"],
                    kwargs["frag_mass_norm"], kwargs["frag_mass_frac"],
                    kwargs["frag_atom_frac"], kwargs["frag_is_parent"],
                    s_ad, s_in, s_ce, kwargs["feasible_mask"],
                    atom_mask=sim_mol["atom_mask"], bond_mat=sim_mol["bond_mat"],
                )
                loss_sim, st_sim = FragmentSimulationHead.sparse_spectral_loss(
                    pred_int, kwargs["pred_bins"], kwargs["target_bins_list"], kwargs["target_vals_list"]
                )

            loss = 2.0 * loss_mdlm + loss_ret_in + loss_ret_hard + loss_fp + loss_form + loss_len + sim_w * loss_sim
            stats = {**st_mdlm, **st_in, **st_sim}
            return loss, stats
        if mode == "bootstrap_real":
            import torch.nn.functional as F

            def _soft_tani(fp_logits, fp_tgt):
                p = torch.sigmoid(fp_logits.float())
                y = fp_tgt.float()
                inter = (p * y).sum(dim=-1)
                union = (p + y - p * y).sum(dim=-1).clamp(min=1e-6)
                return (1.0 - inter / union).mean()

            hf_spec = kwargs.get("spec_has_formula")
            sp_out = self.encode_spectrum(
                kwargs["peak_feats"], kwargs["peak_mz"], kwargs["peak_mask"],
                kwargs["adduct_id"], kwargs["spec_inst_id"], kwargs["spec_ce_bin"],
                formula_vec=kwargs.get("spec_formula_vec"),
                has_formula=hf_spec,
                subform_feats=kwargs.get("subform_feats"),
            )
            # Keep hard-negative mass-decoy retrieval strictly formula-free (zero formula leakage into Mass Retrieval!)
            if hf_spec is not None and bool(hf_spec.any().item()):
                sp_ret = self.encode_spectrum(
                    kwargs["peak_feats"], kwargs["peak_mz"], kwargs["peak_mask"],
                    kwargs["adduct_id"], kwargs["spec_inst_id"], kwargs["spec_ce_bin"],
                    formula_vec=None,
                    has_formula=torch.zeros_like(hf_spec),
                    subform_feats=None,
                )
            else:
                sp_ret = sp_out
            mol_b = kwargs["mol"]
            h_atom_ret, _ = self.encode_molecule(**mol_b)
            loss_ret_in, st_in = self.retrieval_head.inbatch_loss(
                sp_ret["peak_emb"], kwargs["peak_mask"], h_atom_ret, mol_b["atom_mask"], kwargs["ik_int"]
            )
            loss_ret_hard = loss_ret_in.new_zeros(())
            st_hard: Dict[str, float] = {}
            if kwargs.get("hard_mol") is not None:
                h_cand, _ = self.encode_molecule(**kwargs["hard_mol"])
                B_h, K_h = kwargs["hard_B"], kwargs["hard_K"]
                loss_ret_hard, st_hard = self.retrieval_head.hard_candidate_loss(
                    sp_ret["peak_emb"], kwargs["peak_mask"],
                    h_cand.view(B_h, K_h, h_cand.shape[1], -1),
                    kwargs["hard_mol"]["atom_mask"].view(B_h, K_h, h_cand.shape[1]),
                    kwargs["hard_valid"],
                )
            # When formula-conditioned rows exist, also train formula-aware in-batch retrieval on sp_out!
            loss_ret_form = loss_ret_in.new_zeros(())
            if sp_ret is not sp_out:
                loss_ret_form, _ = self.retrieval_head.inbatch_loss(
                    sp_out["peak_emb"], kwargs["peak_mask"], h_atom_ret, mol_b["atom_mask"], kwargs["ik_int"]
                )
                loss_ret_form = 0.5 * loss_ret_form
            fp_weight = float(kwargs.get("fp_weight", 40.0))
            loss_fp = (
                F.binary_cross_entropy_with_logits(sp_out["fp_logits"].float(), kwargs["fp_targets"]) * fp_weight
                + 4.0 * _soft_tani(sp_out["fp_logits"], kwargs["fp_targets"])
            )
            loss_form = F.smooth_l1_loss(sp_out["formula_pred"].float(), kwargs["formula_vec"].float()) * 0.5
            var = torch.exp(2.0 * sp_out["length_log_std"].float())
            loss_len = (0.5 * ((kwargs["safe_lens"] - sp_out["length_mean"].float()) ** 2 / var + 2.0 * sp_out["length_log_std"].float())).mean() * 0.05

            loss_sim = loss_ret_in.new_zeros(())
            st_sim: Dict[str, float] = {}
            sim_weight = float(kwargs.get("sim_weight", 2.0))
            sim_idx = kwargs["sim_idx"]
            if sim_weight > 0.0 and len(sim_idx) > 0:
                sim_mol = {k: v[sim_idx] for k, v in mol_b.items()}
                s_ad = kwargs["adduct_id"][sim_idx]
                s_in = kwargs["inst_id"][sim_idx]
                s_ce = kwargs["ce_bin"][sim_idx]
                h_a_sim, h_g_sim = self.encode_molecule(**sim_mol, adduct_id=s_ad, inst_id=s_in, ce_bin=s_ce)
                pred_int = self.sim_head(
                    h_a_sim, h_g_sim,
                    kwargs["frag_masks"], kwargs["frag_valid"], kwargs["frag_depths"],
                    kwargs["frag_mass_norm"], kwargs["frag_mass_frac"],
                    kwargs["frag_atom_frac"], kwargs["frag_is_parent"],
                    s_ad, s_in, s_ce, kwargs["feasible_mask"],
                    atom_mask=sim_mol["atom_mask"], bond_mat=sim_mol["bond_mat"],
                )
                loss_sim, st_sim = FragmentSimulationHead.sparse_spectral_loss(
                    pred_int, kwargs["pred_bins"], kwargs["target_bins_list"], kwargs["target_vals_list"],
                    js_weight=float(kwargs.get("js_weight", 1.0)),
                )

            loss = loss_ret_in + loss_ret_hard + loss_ret_form + loss_fp + loss_form + loss_len + sim_weight * loss_sim
            return loss, {**st_in, **st_hard, **st_sim}
        if mode == "bootstrap_synth":
            import torch.nn.functional as F

            def _soft_tani(fp_logits, fp_tgt):
                p = torch.sigmoid(fp_logits.float())
                y = fp_tgt.float()
                inter = (p * y).sum(dim=-1)
                union = (p + y - p * y).sum(dim=-1).clamp(min=1e-6)
                return (1.0 - inter / union).mean()

            sp_s = self.encode_spectrum(
                kwargs["peak_feats"], kwargs["peak_mz"], kwargs["peak_mask"],
                kwargs["adduct_id"], kwargs["inst_id"], kwargs["ce_bin"],
                formula_vec=kwargs.get("spec_formula_vec"),
                has_formula=kwargs.get("spec_has_formula"),
                subform_feats=kwargs.get("subform_feats"),
            )
            s_mol = kwargs["mol"]
            h_a_s, _ = self.encode_molecule(**s_mol)
            ls_in, _ = self.retrieval_head.inbatch_loss(
                sp_s["peak_emb"], kwargs["peak_mask"], h_a_s, s_mol["atom_mask"], kwargs["ik_int"]
            )
            ls_hard = ls_in.new_zeros(())
            st_sh: Dict[str, float] = {}
            if kwargs.get("hard_mol") is not None:
                h_sc, _ = self.encode_molecule(**kwargs["hard_mol"])
                B_s, K_s = kwargs["hard_B"], kwargs["hard_K"]
                ls_hard, st_sh = self.retrieval_head.hard_candidate_loss(
                    sp_s["peak_emb"], kwargs["peak_mask"],
                    h_sc.view(B_s, K_s, h_sc.shape[1], -1),
                    kwargs["hard_mol"]["atom_mask"].view(B_s, K_s, h_sc.shape[1]),
                    kwargs["hard_valid"],
                )
            fp_weight = float(kwargs.get("fp_weight", 40.0))
            ls_fp = (
                F.binary_cross_entropy_with_logits(sp_s["fp_logits"].float(), kwargs["fp_targets"]) * fp_weight
                + 4.0 * _soft_tani(sp_s["fp_logits"], kwargs["fp_targets"])
            )
            ls_fm = F.smooth_l1_loss(sp_s["formula_pred"].float(), kwargs["formula_vec"].float()) * 0.5
            loss = ls_in + ls_hard + ls_fp + ls_fm
            return loss, st_sh
        if mode == "sim_only":
            import torch.nn.functional as F

            mol = kwargs["mol"]
            if self.cfg.use_sim_lora:
                h_a, h_g = self.encode_molecule(
                    **mol,
                    adduct_id=kwargs["adduct_id"],
                    inst_id=kwargs["inst_id"],
                    ce_bin=kwargs["ce_bin"],
                    for_sim=True,
                )
            else:
                with torch.no_grad():
                    h_a, h_g = self.encode_molecule(
                        **mol,
                        adduct_id=kwargs["adduct_id"],
                        inst_id=kwargs["inst_id"],
                        ce_bin=kwargs["ce_bin"],
                        for_sim=False,
                    )
                h_a = h_a.detach()
                h_g = h_g.detach()
            atom_drop = float(kwargs.get("atom_emb_dropout", 0.0))
            if self.sim_head.training and atom_drop > 0.0:
                h_a = F.dropout(h_a, p=atom_drop, training=True)
                h_g = F.dropout(h_g, p=atom_drop, training=True)
            pred_int = self.sim_head(
                h_a, h_g,
                kwargs["frag_masks"], kwargs["frag_valid"], kwargs["frag_depths"],
                kwargs["frag_mass_norm"], kwargs["frag_mass_frac"], kwargs["frag_atom_frac"], kwargs["frag_is_parent"],
                kwargs["adduct_id"], kwargs["inst_id"], kwargs["ce_bin"], kwargs["frag_feasible"],
                atom_mask=mol["atom_mask"], bond_mat=mol["bond_mat"], atomic_nums=mol["atomic_nums"],
            )
            return self.sim_head.sparse_spectral_loss(
                pred_int, kwargs["frag_bins"], kwargs["target_bins"], kwargs["target_vals"],
                js_weight=float(kwargs.get("js_weight", 0.35)),
                sqrt_cos_weight=float(kwargs.get("sqrt_cos_weight", 0.25)),
                noprec_cos_weight=float(kwargs.get("noprec_cos_weight", 0.0)),
                precursor_bins=kwargs.get("precursor_bins"),
            )
        if mode == "fp_only":
            import torch.nn.functional as F

            sp_f = self.encode_spectrum(
                kwargs["peak_feats"], kwargs["peak_mz"], kwargs["peak_mask"],
                kwargs["adduct_id"], kwargs["inst_id"], kwargs["ce_bin"],
                formula_vec=kwargs.get("formula_vec"),
                has_formula=kwargs.get("has_formula"),
                subform_feats=kwargs.get("subform_feats"),
                for_fp=True,
            )
            tgt = kwargs["fp_targets"].float()

            def supervised(logits):
                logits = logits.float()
                bce = F.binary_cross_entropy_with_logits(logits, tgt)
                p = torch.sigmoid(logits)
                inter = (p * tgt).sum(dim=-1)
                union = (p + tgt - p * tgt).sum(dim=-1).clamp(min=1e-6)
                soft_tani = (1.0 - inter / union).mean()
                cos = (1.0 - (inter / (p.norm(dim=-1) * tgt.norm(dim=-1) + 1e-6))).mean()
                loss = (float(kwargs.get("bce_weight", 40.0)) * bce
                        + float(kwargs.get("tani_weight", 4.0)) * soft_tani
                        + float(kwargs.get("cos_weight", 2.0)) * cos)
                return loss, bce, p

            loss, bce, p = supervised(sp_f["fp_logits"])
            extra = {}
            if "aux_fp_logits" in sp_f:
                aux = sum(supervised(z)[0] for z in sp_f["aux_fp_logits"])
                loss = loss + float(kwargs.get("aux_fp_weight", 0.30)) * aux
                extra["aux_loss"] = aux.item()
            pairs = int(kwargs.get("num_pairs", 0))
            if pairs:
                # Both rows of each adjacent pair already have full FP supervision.
                cons = F.mse_loss(p[:2*pairs:2], p[1:2*pairs:2])
                loss = loss + float(kwargs["consistency_weight"]) * cons
                extra["cons_loss"] = cons.item()
            with torch.no_grad():
                pb = (p >= 0.30).float()
                tb = (tgt >= 0.5).float()
                t_val = ((pb * tb).sum(dim=-1) / (pb + tb - pb * tb).sum(dim=-1).clamp(min=1.0)).mean().item()
            return loss, {"fp_loss": float(loss.item()), "fp_bce": float(bce.item()), "fp_tani_tr": float(t_val), **extra}
        raise ValueError(f"Unknown UniMS2 forward mode: {mode!r}")


def fuse_dual_atom_attribution(
    sim_atom_scores: np.ndarray,   # [A] in [-1, 1] from compute_normalized_atom_sim_attribution
    ret_atom_support: np.ndarray,  # [A] raw max_p <s_p, m_a> from MaxSimRetrievalHead
    lam: float = 0.5,
) -> np.ndarray:
    """Fuse normalized forward simulation attribution and within-molecule normalized inverse MaxSim support."""
    ret = np.asarray(ret_atom_support, dtype=np.float64)
    if len(ret) > 1 and (ret.max() - ret.min()) > 1e-8:
        # Center & scale to [-1, 1] within the candidate molecule
        ret_norm = 2.0 * (ret - ret.min()) / (ret.max() - ret.min()) - 1.0
    else:
        ret_norm = np.zeros_like(ret)
    sim = np.clip(np.asarray(sim_atom_scores, dtype=np.float64), -1.0, 1.0)
    fused = lam * sim + (1.0 - lam) * ret_norm
    return np.clip(fused, -1.0, 1.0).astype(np.float32)


def token_scores_to_remask_probs(
    token_scores: np.ndarray,     # [L_content] in [-1, 1] (+1 = well-supported, -1 = hallucinated)
    base_rate: float = 0.25,
    min_prob: float = 0.05,
    max_prob: float = 0.85,
) -> np.ndarray:
    """Convert normalized token consistency scores [-1, 1] into remasking probabilities."""
    s = np.clip(np.asarray(token_scores, dtype=np.float64), -1.0, 1.0)
    # Higher score -> lower remask probability; negative score -> high remask probability
    raw = base_rate * np.exp(-1.5 * s)
    return np.clip(raw, min_prob, max_prob).astype(np.float32)


def load_unims2_checkpoint(ckpt_path: str, device: torch.device) -> Tuple[UniMS2, Dict[str, object]]:
    """Load any UniMS2 checkpoint (plain, DDP-wrapped, or AR-LoRA) cleanly onto `device`."""
    from .ar_decoder import inject_lora_into_trunk

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = UniMS2Config(**ck["cfg"])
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
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in ck["model"].items()}
    model.load_state_dict(sd, strict=True)
    return model.eval(), ck
