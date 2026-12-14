"""Unit tests for UniMS 2.5 Formula-Exact Causal Autoregressive SMILES Decoder & LoRA."""

import numpy as np
import torch

from unims_v2.constants import ELEMENT_TO_ID, N_ELEMENTS
from unims_v2.models.ar_decoder import FormulaExactARHead, compute_vocab_paren_tables, inject_lora_into_trunk
from unims_v2.models.mol_encoder import SharedChemTrunk
from unims_v2.models.unims import UniMS2, UniMS2Config


class _DummyTok:
    def __init__(self):
        self.pad_id = 0
        self.mask_id = 1
        self.bos_id = 2
        self.eos_id = 3
        self.unk_id = 4
        self._vocab = ["[PAD]", "[MASK]", "[BOS]", "[EOS]", "[UNK]", "C", "O", "N", "(", ")", "CC", "(O)", "1"]
        self.vocab_size = len(self._vocab)
        self.tok = self

    def id_to_token(self, tid: int):
        return self._vocab[tid]


def test_causal_mask_zero_future_leakage():
    torch.manual_seed(0)
    trunk = SharedChemTrunk(dim=64, n_layers=2, n_heads=4, dropout=0.0, enable_cross_attn=True).eval()
    head = FormulaExactARHead(vocab_size=32, dim=64, n_heads=4, fp_dim=64, dropout=0.0).eval()

    x1 = torch.tensor([[2, 5, 6, 7, 8, 3]])
    x2 = torch.tensor([[2, 5, 6, 15, 22, 3]])  # differs ONLY from position 3 onward!
    tm = torch.ones_like(x1, dtype=torch.bool)
    fv = torch.zeros((1, N_ELEMENTS), dtype=torch.long)
    fv[0, ELEMENT_TO_ID["C"]] = 4
    hf = torch.tensor([True])
    bi = torch.tensor([[1, 2]])
    bp = torch.tensor([[1.0, 0.8]])
    bm = torch.tensor([[True, True]])
    fpd = torch.zeros((1, 64))
    fpd[0, 1] = 1.0

    cc, cm = head.build_condition(fv, hf, bi, bp, bm, fp_dense=fpd)
    with torch.no_grad():
        l1 = head.forward_logits(trunk, x1, tm, cc, cm)
        l2 = head.forward_logits(trunk, x2, tm, cc, cm)
    # Positions 0, 1, 2 MUST be bit-for-bit identical!
    max_diff = float((l1[:, :3, :] - l2[:, :3, :]).abs().max().item())
    assert max_diff < 1e-5, f"Future token leaked into causal prefix! max_diff={max_diff}"


def test_formula_exact_zero_overflow_and_balanced_parens():
    torch.manual_seed(1)
    tok = _DummyTok()
    V = tok.vocab_size
    v_atoms = torch.zeros((V, N_ELEMENTS), dtype=torch.long)
    v_atoms[5, ELEMENT_TO_ID["C"]] = 1   # C
    v_atoms[6, ELEMENT_TO_ID["O"]] = 1   # O
    v_atoms[7, ELEMENT_TO_ID["N"]] = 1   # N
    v_atoms[10, ELEMENT_TO_ID["C"]] = 2  # CC
    v_atoms[11, ELEMENT_TO_ID["O"]] = 1  # (O)
    pd_np, pm_np = compute_vocab_paren_tables(tok)
    assert pd_np[8] == 1 and pm_np[8] == 0
    assert pd_np[9] == -1 and pm_np[9] == -1
    assert pd_np[11] == 0 and pm_np[11] == 0

    trunk = SharedChemTrunk(dim=64, n_layers=2, n_heads=4, dropout=0.0, enable_cross_attn=True).eval()
    head = FormulaExactARHead(vocab_size=V, dim=64, n_heads=4, fp_dim=32, dropout=0.0).eval()
    B = 8
    fv = torch.zeros((B, N_ELEMENTS), dtype=torch.long)
    fv[:, ELEMENT_TO_ID["C"]] = 3
    fv[:, ELEMENT_TO_ID["O"]] = 1
    hf = torch.ones(B, dtype=torch.bool)
    cc, cm = head.build_condition(fv, hf, torch.zeros((B, 1), dtype=torch.long), torch.ones((B, 1)), torch.ones((B, 1), dtype=torch.bool), fp_dense=torch.zeros((B, 32)))
    seq, lp = head.generate_formula_exact(
        trunk, cc, cm, max_new_tokens=16, temperature=1.0,
        formula_vec=fv, has_formula=hf,
        vocab_heavy_atoms=v_atoms, vocab_paren_delta=torch.from_numpy(pd_np), vocab_paren_min=torch.from_numpy(pm_np),
    )
    assert seq.shape[0] == B and lp.shape == (B,)
    for i in range(B):
        toks = seq[i].tolist()
        # Check ZERO heavy-atom overflow & ZERO N (forbidden element!)
        used = v_atoms[seq[i]].sum(dim=0)
        assert int(used[ELEMENT_TO_ID["N"]].item()) == 0
        assert int(used[ELEMENT_TO_ID["C"]].item()) <= 3
        assert int(used[ELEMENT_TO_ID["O"]].item()) <= 1
        # Check parenthesis balance never dips below 0
        bal = 0
        for tid in toks:
            bal += int(pd_np[tid])
            assert bal >= 0

    # Also verify exact Formula-Exact Beam Search obeys identical zero-overflow & balanced-paren constraints!
    b_seq, b_sc = head.generate_formula_exact_beam(
        trunk, cc[:1], cm[:1], beam_size=6, max_new_tokens=16,
        formula_vec=fv[:1], has_formula=hf[:1],
        vocab_heavy_atoms=v_atoms, vocab_paren_delta=torch.from_numpy(pd_np), vocab_paren_min=torch.from_numpy(pm_np),
    )
    assert b_seq.shape[0] == 6 and b_sc.shape == (6,)
    assert torch.isfinite(b_sc).all()
    assert all(float(b_sc[i]) >= float(b_sc[i + 1]) - 1e-5 for i in range(5))
    for i in range(6):
        used_b = v_atoms[b_seq[i]].sum(dim=0)
        assert int(used_b[ELEMENT_TO_ID["N"]].item()) == 0
        assert int(used_b[ELEMENT_TO_ID["C"]].item()) <= 3
        assert int(used_b[ELEMENT_TO_ID["O"]].item()) <= 1
        bal = 0
        for tid in b_seq[i].tolist():
            bal += int(pd_np[tid])
            assert bal >= 0


def test_lora_injection_preserves_base_weights():
    cfg = UniMS2Config(dim=64, trunk_layers=2, trunk_heads=4, spec_dim=64, spec_layers=2, spec_heads=4, use_ar_decoder=True)
    m = UniMS2(cfg)
    n_wrapped = inject_lora_into_trunk(m.trunk, rank=4, alpha=8.0)
    assert n_wrapped == 10  # 2 layers * (2 self + 3 cross)
    # FFN weights must be frozen; LoRA + peak branch must be trainable!
    assert not m.trunk.layers[0].w12.weight.requires_grad
    assert not m.trunk.layers[0].qkv.base.weight.requires_grad
    assert m.trunk.layers[0].qkv.lora_a.requires_grad
    assert m.trunk.layers[0].peak_gate.requires_grad


def test_dag_simulation_head_and_sim_only_mode():
    """Verify Fragment-DAG containment bias + continuous CE + NL-composition sim head produces finite gradients."""
    cfg = UniMS2Config(
        dim=64, trunk_layers=2, trunk_heads=4, spec_dim=64, spec_layers=1, spec_heads=4,
        frag_dim=64, frag_layers=2, frag_heads=4, vocab_size=64, fp_dim=128,
        shared_trunk=False, use_dag_sim=True, sim_max_cuts=3, sim_max_frags=384,
    )
    m = UniMS2(cfg)
    for p in m.parameters():
        p.requires_grad_(False)
    for p in m.sim_head.parameters():
        p.requires_grad_(True)

    B, A, F_len, C = 2, 6, 4, 13
    mol = {
        "atomic_nums": torch.tensor([[6, 6, 8, 7, 6, 0], [6, 6, 6, 8, 0, 0]], dtype=torch.long),
        "atom_feats": torch.randn(B, A, 22),
        "spd": torch.zeros(B, A, A, dtype=torch.long),
        "bond_mat": torch.ones(B, A, A, dtype=torch.long),
        "atom_mask": torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]], dtype=torch.bool),
    }
    f_masks = torch.zeros(B, F_len, A, dtype=torch.bool)
    f_masks[:, 0, :4] = True
    f_masks[:, 1, :2] = True
    f_masks[:, 2, 2:4] = True
    f_masks[:, 3, :3] = True
    f_valid = torch.ones(B, F_len, dtype=torch.bool)
    f_depths = torch.tensor([[0, 1, 1, 2], [0, 1, 1, 2]], dtype=torch.long)
    f_mn = torch.tensor([[0.2, 0.1, 0.1, 0.15], [0.2, 0.1, 0.1, 0.15]])
    f_mf = torch.tensor([[1.0, 0.5, 0.5, 0.75], [1.0, 0.5, 0.5, 0.75]])
    f_af = f_mf.clone()
    f_ip = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    f_feas = torch.ones(B, F_len, C, dtype=torch.bool)
    f_bins = torch.arange(F_len * C).view(1, F_len, C).expand(B, -1, -1) + 100
    tb = [torch.tensor([100, 105, 120], dtype=torch.long) for _ in range(B)]
    tv = [torch.tensor([1.0, 0.5, 0.3], dtype=torch.float32) for _ in range(B)]

    loss, _ = m(
        mode="sim_only", mol=mol,
        adduct_id=torch.zeros(B, dtype=torch.long),
        inst_id=torch.zeros(B, dtype=torch.long),
        ce_bin=torch.tensor([10, 62], dtype=torch.long),
        frag_masks=f_masks, frag_valid=f_valid, frag_depths=f_depths,
        frag_mass_norm=f_mn, frag_mass_frac=f_mf, frag_atom_frac=f_af, frag_is_parent=f_ip,
        frag_feasible=f_feas, frag_bins=f_bins, target_bins=tb, target_vals=tv,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert m.sim_head.dag_bias_mlp[0].weight.grad is not None
    assert m.sim_head.ce_cont_mlp[0].weight.grad is not None
    assert m.sim_head.nl_elem_proj.weight.grad is not None


def test_denovo_tanimoto_independent_of_ik14_tautomer():
    """Verify Codex Gate 3 P0 fix: IK14-matching tautomers get acc=1.0 but true ECFP4 Tanimoto (<1.0), not 1.0."""
    from unims_v2.evaluator import evaluate_denovo_predictions

    # 2-pyridone vs 2-hydroxypyridine share 14-char InChIKey UBQKCCHYAOITMY
    ev = evaluate_denovo_predictions(
        ["O=c1cccc[nH]1"],
        [["Oc1ccccn1"]],
        ks=(1,),
        compute_mces_flag=False,
    )
    assert ev["top1_acc"] == 1.0
    assert ev["top1_tanimoto"] < 0.30, f"Tanimoto erroneously inherited IK14 shortcut: {ev['top1_tanimoto']}"
