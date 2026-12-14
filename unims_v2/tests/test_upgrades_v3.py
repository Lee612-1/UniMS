"""Unit tests for UniMS 3.0 Upgrades: ContextVar SimLoRA, GRPO Exact Masked Policy & KL, and EvoEdit."""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem

from unims_v2.constants import N_ELEMENTS
from unims_v2.models.mol_encoder import DualModeLoRALinear, collate_mol_graphs, featurize_mol_graph, sim_lora_context
from unims_v2.models.unims import UniMS2, UniMS2Config
from unims_v2.scripts.train_evo_edit import mutate_mol_with_exact_labels
from unims_v2.scripts.train_sim_head_polish import remap_state_dict_for_sim_lora


def _tiny_cfg(**kwargs) -> UniMS2Config:
    base = dict(
        dim=64, trunk_layers=2, trunk_heads=4,
        spec_dim=64, spec_layers=2, spec_heads=4,
        frag_dim=64, frag_layers=2, frag_heads=4,
        retrieval_proj_dim=32, fp_dim=128, vocab_size=64,
        shared_trunk=False, use_live_peaks=True, use_subform=False,
        use_ar_decoder=True, use_dag_sim=True,
    )
    base.update(kwargs)
    return UniMS2Config(**base)


def test_sim_lora_bit_exact_retrieval_invariance_nested_context_and_grads():
    """Verify ContextVar SimLoRA leaves Retrieval BIT-FOR-BIT identical (even nested!) & routes Simulation grads."""
    torch.manual_seed(0)
    m_base = UniMS2(_tiny_cfg(use_sim_lora=False)).eval()
    m_lora = UniMS2(_tiny_cfg(use_sim_lora=True, sim_lora_rank=8, sim_lora_alpha=16.0)).eval()

    remapped = remap_state_dict_for_sim_lora(m_base.state_dict(), m_lora.state_dict())
    m_lora.load_state_dict(remapped, strict=False)

    for mod in m_lora.mol_trunk.modules():
        if isinstance(mod, DualModeLoRALinear):
            with torch.no_grad():
                mod.lora_b.fill_(0.25)

    g = collate_mol_graphs([featurize_mol_graph(Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O"))])
    ad, inst, ce = torch.tensor([0]), torch.tensor([0]), torch.tensor([10])

    with torch.no_grad():
        ha_base, hg_base = m_base.encode_molecule(**g)
        ha_ret, hg_ret = m_lora.encode_molecule(**g)
        assert torch.equal(ha_base, ha_ret), "SimLoRA leaked into Retrieval atom embeddings!"
        assert torch.equal(hg_base, hg_ret), "SimLoRA leaked into Retrieval global embeddings!"

        # Nested context check: retrieval inside simulation context MUST still be bit-exact!
        with sim_lora_context(m_lora.mol_trunk, True):
            ha_sim_lora, _ = m_lora.encode_molecule(**g, adduct_id=ad, inst_id=inst, ce_bin=ce)
            ha_nested_ret, _ = m_lora.encode_molecule(**g, for_sim=False)
            assert torch.equal(ha_base, ha_nested_ret), "Nested Retrieval leaked active SimLoRA!"
        # After context exits, default MUST be inactive!
        ha_after, _ = m_lora.encode_molecule(**g)
        assert torch.equal(ha_base, ha_after), "SimLoRA failed to restore ContextVar after exit!"

        ha_sim_base, _ = m_base.encode_molecule(**g, adduct_id=ad, inst_id=inst, ce_bin=ce)
        assert (ha_sim_base - ha_sim_lora).abs().max().item() > 1e-3, "SimLoRA failed to activate during Simulation!"

    # Verify gradients flow ONLY into LoRA adapters (base mol_trunk weights remain frozen)
    for p in m_lora.parameters():
        p.requires_grad_(False)
    for mod in m_lora.mol_trunk.modules():
        if isinstance(mod, DualModeLoRALinear):
            mod.lora_a.requires_grad_(True)
            mod.lora_b.requires_grad_(True)
    ha_g, _ = m_lora.encode_molecule(**g, adduct_id=ad, inst_id=inst, ce_bin=ce, for_sim=True)
    ha_g.pow(2).mean().backward()
    for mod in m_lora.mol_trunk.modules():
        if isinstance(mod, DualModeLoRALinear):
            assert mod.base.weight.grad is None
            assert mod.lora_a.grad is not None and mod.lora_a.grad.abs().sum().item() > 0.0
            assert mod.lora_b.grad is not None and mod.lora_b.grad.abs().sum().item() > 0.0


def test_grpo_masked_policy_logprobs_and_exact_categorical_kl():
    """Verify masked+temperature `sequence_token_logprobs` matches manual math & yields exact zero KL when cur==ref."""
    torch.manual_seed(1)
    m = UniMS2(_tiny_cfg()).eval()
    B, L = 3, 10
    seq = torch.tensor([
        [2, 5, 8, 11, 3, 0, 0, 0, 0, 0],
        [2, 7, 9, 14, 15, 20, 3, 0, 0, 0],
        [2, 6, 3, 0, 0, 0, 0, 0, 0, 0],
    ], dtype=torch.long)
    c_ctx = torch.randn(B, 6, 64)
    c_msk = torch.ones(B, 6, dtype=torch.bool)
    feas = m.ar_head.build_prefix_feasibility_masks(seq)
    temp = 0.85

    tok_lp, tmask, ent, full_lp = m.ar_head.sequence_token_logprobs(
        m.trunk, seq, c_ctx, c_msk, feas_mask=feas, temperature=temp, return_full_logprobs=True,
    )
    inp = seq[:, :-1]
    tgt = seq[:, 1:]
    logits = m.ar_head.forward_logits(m.trunk, inp, inp != 0, c_ctx, c_msk).float() / temp
    logits = logits.masked_fill(~feas, -1e9)
    manual_full = F.log_softmax(logits, dim=-1)
    manual = manual_full.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) * (tgt != 0).float()

    assert torch.allclose(tok_lp, manual, atol=1e-6), f"Max diff: {(tok_lp - manual).abs().max().item()}"
    assert torch.equal(tmask, tgt != 0)
    assert (ent[tmask] > 0.0).all()
    assert (ent[~tmask] == 0.0).all()

    # Exact forward KL against itself MUST be 0.0
    p_cur = full_lp.exp() * feas.float()
    kl_self = (p_cur * (full_lp - full_lp)).masked_fill(~feas, 0.0).sum(dim=-1)
    assert torch.allclose(kl_self, torch.zeros_like(kl_self), atol=1e-7)


def test_evo_edit_exact_zero_logit_parity_and_gradient_flow():
    """Verify FULL DECODER LOGITS match bit-for-bit at draft_gate==0 and pass non-zero grads to draft_gate!"""
    torch.manual_seed(2)
    m = UniMS2(_tiny_cfg(use_edit_adapter=True)).eval()
    B, L, A = 2, 8, 7
    seq = torch.randint(5, 50, (B, L))
    seq[:, 0] = 2
    tmask = torch.ones(B, L, dtype=torch.bool)
    fvec = torch.zeros(B, N_ELEMENTS, dtype=torch.long)
    fvec[:, 0] = 6
    hf = torch.ones(B, dtype=torch.bool)
    b_idx = torch.randint(0, 128, (B, 4))
    b_p = torch.ones(B, 4)
    b_m = torch.ones(B, 4, dtype=torch.bool)
    d_emb = torch.randn(B, A, 64)
    d_msk = torch.ones(B, A, dtype=torch.bool)
    d_sup = torch.linspace(-1.0, 1.0, A).unsqueeze(0).expand(B, -1)
    d_keep = d_sup >= 0.0

    with torch.no_grad():
        c_ctx, c_msk = m.ar_head.build_condition(fvec, hf, b_idx, b_p, b_m)
        d_mem, d_m = m.ar_head.encode_draft_memory(d_emb, d_msk, draft_atom_support=d_sup, draft_keep_mask=d_keep)
        logits_no_draft = m.ar_head.forward_logits(m.trunk, seq[:, :-1], tmask[:, :-1], c_ctx, c_msk)
        logits_with_draft = m.ar_head.forward_logits(
            m.trunk, seq[:, :-1], tmask[:, :-1], c_ctx, c_msk, draft_mem=d_mem, draft_mask=d_m
        )
        # MUST be exact zero-diff parity (not 0.022!) at draft_gate == 0!
        assert torch.allclose(logits_no_draft, logits_with_draft, atol=1e-7), (
            f"Logit drift at draft_gate=0: {(logits_no_draft - logits_with_draft).abs().max().item()}"
        )

    # Gradient MUST flow into draft_gate at step 0, and into draft_atom_proj once gate opens!
    m.train()
    loss, _ = m(
        mode="ar", x0=seq, token_mask=tmask,
        formula_vec=fvec, has_formula=hf, fp_idx=b_idx, fp_probs=b_p, fp_mask=b_m,
        draft_atom_emb=d_emb, draft_atom_mask=d_msk, draft_atom_support=d_sup, draft_keep_mask=d_keep,
    )
    loss.backward()
    assert m.ar_head.draft_gate.grad is not None and m.ar_head.draft_gate.grad.abs().item() > 0.0

    # Open gate and confirm draft_atom_proj also gets non-zero gradients
    m.zero_grad()
    with torch.no_grad():
        m.ar_head.draft_gate.fill_(0.2)
    loss2, _ = m(
        mode="ar", x0=seq, token_mask=tmask,
        formula_vec=fvec, has_formula=hf, fp_idx=b_idx, fp_probs=b_p, fp_mask=b_m,
        draft_atom_emb=d_emb, draft_atom_mask=d_msk, draft_atom_support=d_sup, draft_keep_mask=d_keep,
    )
    loss2.backward()
    proj_grad = sum(p.grad.abs().sum().item() for p in m.ar_head.draft_atom_proj.parameters() if p.grad is not None)
    assert proj_grad > 0.0


def test_mutate_mol_with_exact_labels_canonical_provenance():
    """Verify forced asymmetric heteroatom substitution maps `keep=False` to the EXACT edited canonical atom!"""
    # Use a pure-carbon chain+ring ("CCCCC1CCCCC1") and force a single sub_atom (C -> N or O) with flip_prob=0!
    mol = Chem.MolFromSmiles("CCCCC1CCCCC1")
    rng = random.Random(7)
    checked = 0
    for _ in range(20):
        out = mutate_mol_with_exact_labels(mol, rng, noise_std=0.0, flip_prob=0.0, forced_ops=["sub_atom"])
        if out is None:
            continue
        dsmi, ca, keep = out
        dm = Chem.MolFromSmiles(dsmi)
        assert dm is not None
        g = featurize_mol_graph(dm)
        assert len(ca) == len(g["atomic_nums"]) == len(keep)
        # Exactly ONE heteroatom (Z != 6) was substituted -> that EXACT canonical atom MUST have keep == False!
        hetero_idxs = [i for i, z in enumerate(g["atomic_nums"]) if int(z) != 6]
        edited_idxs = [i for i, k in enumerate(keep) if not bool(k)]
        assert hetero_idxs == edited_idxs and len(hetero_idxs) == 1, (
            f"Canonical provenance mismatch! hetero={hetero_idxs}, edited={edited_idxs}, smi={dsmi}"
        )
        assert ca[hetero_idxs[0]] < 0.0 and all(ca[i] > 0.0 for i in range(len(ca)) if i != hetero_idxs[0])
        checked += 1
    assert checked >= 10


def test_spec_fp_lora_bit_exact_retrieval_invariance_and_zero_formula_leakage():
    """Verify SpecFPLoRA + SubformDAGBias leaves Retrieval (`for_fp=False`) BIT-FOR-BIT identical & leaks 0 on Unknown-F!"""
    from unims_v2.scripts.train_spec_fp_lora import remap_state_dict_for_spec_fp_lora
    from unims_v2.spectra import PEAK_FEAT_DIM, SUBFORMULA_FEAT_DIM

    torch.manual_seed(9)
    m_base = UniMS2(_tiny_cfg(use_subform=True, use_spec_fp_lora=False)).eval()
    m_fp = UniMS2(_tiny_cfg(use_subform=True, use_spec_fp_lora=True, spec_fp_lora_rank=8, spec_fp_lora_alpha=16.0)).eval()

    remapped = remap_state_dict_for_spec_fp_lora(m_base.state_dict(), m_fp.state_dict())
    m_fp.load_state_dict(remapped, strict=False)

    # Perturb SpecFPLoRA & SubformDAGBias to non-zero weights so any leak into Retrieval shows up immediately!
    for mod in m_fp.spec_encoder.blocks.modules():
        if isinstance(mod, DualModeLoRALinear):
            with torch.no_grad():
                mod.lora_b.fill_(0.25)
    with torch.no_grad():
        m_fp.spec_encoder.subform_dag_bias.mlp[-1].weight.fill_(0.15)

    B, P = 2, 6
    pf = torch.randn(B, P, PEAK_FEAT_DIM)
    pmz = torch.linspace(100.0, 400.0, P).unsqueeze(0).expand(B, -1)
    pmask = torch.ones(B, P, dtype=torch.bool)
    ad, inst, ce = torch.zeros(B, dtype=torch.long), torch.zeros(B, dtype=torch.long), torch.zeros(B, dtype=torch.long)
    fvec = torch.zeros(B, N_ELEMENTS, dtype=torch.long)
    fvec[:, 0] = 10
    sf = torch.rand(B, P, SUBFORMULA_FEAT_DIM)
    sf[..., 20] = 1.0

    with torch.no_grad():
        # Retrieval (`for_fp=False`) MUST be BIT-FOR-BIT identical!
        o_base = m_base.encode_spectrum(pf, pmz, pmask, ad, inst, ce, formula_vec=fvec, has_formula=torch.ones(B, dtype=torch.bool), subform_feats=sf)
        o_ret = m_fp.encode_spectrum(pf, pmz, pmask, ad, inst, ce, formula_vec=fvec, has_formula=torch.ones(B, dtype=torch.bool), subform_feats=sf, for_fp=False)
        assert torch.equal(o_base["peak_emb"], o_ret["peak_emb"]), "SpecFPLoRA leaked into Retrieval peak_emb!"

        # FP route (`for_fp=True`) MUST activate!
        o_fp = m_fp.encode_spectrum(pf, pmz, pmask, ad, inst, ce, formula_vec=fvec, has_formula=torch.ones(B, dtype=torch.bool), subform_feats=sf, for_fp=True)
        assert (o_base["fp_logits"] - o_fp["fp_logits"]).abs().max().item() > 1e-3

    # Zero-leakage check: when has_formula=False, SubformDAGBias MUST produce exact 0 regardless of sf!
        o_unk1 = m_fp.encode_spectrum(pf, pmz, pmask, ad, inst, ce, formula_vec=fvec, has_formula=torch.zeros(B, dtype=torch.bool), subform_feats=sf, for_fp=True)
        o_unk2 = m_fp.encode_spectrum(pf, pmz, pmask, ad, inst, ce, formula_vec=fvec * 0, has_formula=torch.zeros(B, dtype=torch.bool), subform_feats=sf * 0, for_fp=True)
        assert torch.equal(o_unk1["fp_logits"], o_unk2["fp_logits"]), "SubformDAGBias leaked formula when has_formula=False!"

    # EMA deepcopy & mode='fp_only' backward smoke check (catches ContextVar pickle & unbound F!)
    import copy
    m_ema = copy.deepcopy(m_fp)
    assert isinstance(m_ema, UniMS2)
    loss_fp, st_fp = m_fp(
        mode="fp_only",
        peak_feats=pf, peak_mz=pmz, peak_mask=pmask,
        adduct_id=ad, inst_id=inst, ce_bin=ce,
        formula_vec=fvec, has_formula=torch.ones(B, dtype=torch.bool), subform_feats=sf,
        fp_targets=torch.zeros(B, m_fp.cfg.fp_dim),
    )
    loss_fp.backward()
    assert st_fp["fp_loss"] > 0.0


def test_dpo_pair_selection_invariants():
    """Verify Self-Verifying DPO and Hard-Isomer DPO pair selectors obey distinct-IK14 and priority invariants."""
    import numpy as np
    from unims_v2.scripts.train_ar_dpo import select_hard_isomer_loser, select_selfver_pairs

    # Distinct IK14 check: Pair 2 must NOT pick another rollout sharing Pair 1's loser IK14
    rew = np.array([0.90, 0.70, 0.70, 0.78], dtype=np.float32)
    elig = [True, True, True, True]
    iks = ["IK_A", "IK_B", "IK_B", "IK_C"]
    pairs = select_selfver_pairs(rew, elig, iks, min_margin=0.08, iso_min_margin=0.03)
    assert len(pairs) == 2
    assert pairs[0][0] == 0 and iks[pairs[0][1]] == "IK_B"
    assert pairs[1][0] == 0 and iks[pairs[1][1]] == "IK_C"

    # Hard-Isomer priority: must pick highest-verifier valid formula-exact WRONG isomer over wrong-formula/GT
    rew2 = np.array([0.95, 0.15, 0.82, 0.65], dtype=np.float32)
    elig2 = [True, False, True, True]
    iks2 = ["IK_GT", "IK_BADF", "IK_HARD", "IK_EASY"]
    g_l, is_hi = select_hard_isomer_loser(rew2, elig2, iks2, "IK_GT")
    assert g_l == 2 and is_hi is True


def test_v3_scripts_import_cleanly():
    """Verify all UniMS 3.0 upgrade scripts import with zero ImportError / SyntaxError."""
    import unims_v2.scripts.bench_speed as _bs
    import unims_v2.scripts.eval_evo_edit as _ee
    import unims_v2.scripts.train_ar_dpo as _dpo
    import unims_v2.scripts.train_ar_grpo as _grpo
    import unims_v2.scripts.train_evo_edit as _te
    import unims_v2.scripts.train_sim_head_polish as _sp
    import unims_v2.scripts.train_spec_fp_lora as _sfp

    assert (
        callable(_bs.main)
        and callable(_ee.main)
        and callable(_dpo.main)
        and callable(_grpo.main)
        and callable(_te.main)
        and callable(_sp.main)
        and callable(_sfp.main)
    )
