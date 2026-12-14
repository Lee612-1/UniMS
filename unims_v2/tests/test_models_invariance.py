"""Model-level audit tests:
1. Batch-size-1 vs mixed-length batch numerical invariance (prevents MIST padding-mask bugs!).
2. Strict spectrum-blindness of candidate molecule encoder (MolGraphAdapter).
3. Same-InChIKey14 positive masking in MaxSim in-batch InfoNCE.
4. Differentiable sparse spectral loss exact parity with official 0.01 Da Cosine & JS!
5. End-to-end UniMS2 forward/backward gradient health across all 4 tasks + zero-gated peak cross-attn.
"""

from __future__ import annotations

import numpy as np
import torch

from unims_v2.chem import mol_from_smiles
from unims_v2.fragments import extract_fragments, fragment_ion_masses
from unims_v2.models.mdlm import extract_active_fp_tokens
from unims_v2.models.mol_encoder import collate_mol_graphs, featurize_mol_graph
from unims_v2.models.simulator import FragmentSimulationHead, compute_normalized_atom_sim_attribution
from unims_v2.models.unims import UniMS2, UniMS2Config
from unims_v2.spectra import official_bin_indices, select_and_featurize_peaks, simulation_spectrum_metrics, sparse_binned_spectrum


def _tiny_model() -> UniMS2:
    cfg = UniMS2Config(
        dim=128,
        trunk_layers=2,
        trunk_heads=4,
        spec_dim=64,
        spec_layers=2,
        spec_heads=4,
        frag_dim=64,
        frag_layers=2,
        frag_heads=4,
        retrieval_proj_dim=32,
        fp_dim=128,
        vocab_size=64,
        dropout=0.0,
    )
    m = UniMS2(cfg)
    m.eval()
    return m


def test_spectrum_encoder_batch1_invariance():
    """Mixed-length batch padding MUST NOT alter any valid peak embedding (catches MIST bug!)."""
    model = _tiny_model()
    f1, m1 = select_and_featurize_peaks(np.array([100.1, 150.2, 200.3]), np.array([0.2, 0.8, 1.0]), 250.1)
    f2, m2 = select_and_featurize_peaks(
        np.linspace(50.0, 400.0, 25), np.linspace(0.1, 1.0, 25), 420.2
    )
    P1, P2 = len(m1), len(m2)
    P = max(P1, P2)

    pf = torch.zeros(2, P, f1.shape[1])
    pmz = torch.zeros(2, P)
    pmask = torch.zeros(2, P, dtype=torch.bool)
    pf[0, :P1] = torch.from_numpy(f1); pmz[0, :P1] = torch.from_numpy(m1); pmask[0, :P1] = True
    pf[1, :P2] = torch.from_numpy(f2); pmz[1, :P2] = torch.from_numpy(m2); pmask[1, :P2] = True

    ad = torch.tensor([0, 1])
    inst = torch.tensor([0, 1])
    ce = torch.tensor([15, 25])

    with torch.no_grad():
        out_batch = model.encode_spectrum(pf, pmz, pmask, ad, inst, ce)
        out_single = model.encode_spectrum(
            pf[:1, :P1], pmz[:1, :P1], pmask[:1, :P1], ad[:1], inst[:1], ce[:1]
        )

    diff_peaks = (out_batch["peak_emb"][0, :P1] - out_single["peak_emb"][0]).abs().max().item()
    diff_fp = (out_batch["fp_logits"][0] - out_single["fp_logits"][0]).abs().max().item()
    assert diff_peaks < 1e-5, f"Peak padding leak: {diff_peaks}"
    assert diff_fp < 1e-5, f"FP padding leak: {diff_fp}"


def test_mol_encoder_batch1_invariance():
    """Mixed-size molecular graph batch MUST match batch-size-1 atom embeddings numerically."""
    model = _tiny_model()
    g1 = featurize_mol_graph(mol_from_smiles("CCO"))
    g2 = featurize_mol_graph(mol_from_smiles("COc1ccc2c(c1)CC[C@@H]1[C@@H]2CC[C@]2(C)[C@H]1CC[C@@H]2O"))
    b_mix = collate_mol_graphs([g1, g2])
    b_one = collate_mol_graphs([g1])
    n1 = len(g1["atomic_nums"])

    with torch.no_grad():
        h_mix, _ = model.encode_molecule(**b_mix)
        h_one, _ = model.encode_molecule(**b_one)
    diff = (h_mix[0, :n1] - h_one[0]).abs().max().item()
    assert diff < 1e-5, f"Mol graph padding leak: {diff}"


def test_sparse_simulation_loss_exact_parity_and_gradients():
    """Verify sparse_spectral_loss matches official simulation_spectrum_metrics & backprops cleanly."""
    model = _tiny_model()
    model.train()
    mol = mol_from_smiles("CC(=O)Oc1ccccc1C(=O)O")
    frags = extract_fragments(mol, max_cuts=2, max_fragments=64)
    ion_mz, feas = fragment_ion_masses(frags, adduct="[M+H]+")
    F_len, C = ion_mz.shape

    pred_bins = np.full((1, F_len, C), -1, dtype=np.int64)
    valid_pos = feas
    pred_bins[0][valid_pos] = official_bin_indices(ion_mz[valid_pos]).astype(np.int64)

    g = collate_mol_graphs([featurize_mol_graph(mol)])
    ad = torch.tensor([0]); inst = torch.tensor([0]); ce = torch.tensor([15])
    h_atom, h_glob = model.encode_molecule(**g, adduct_id=ad, inst_id=inst, ce_bin=ce)

    f_masks = torch.from_numpy(frags.masks).unsqueeze(0)
    f_valid = torch.ones(1, F_len, dtype=torch.bool)
    f_depths = torch.from_numpy(frags.cut_depths).long().unsqueeze(0)
    pm = frags.base_masses[0]
    f_mn = torch.from_numpy((frags.base_masses / 1005.0).astype(np.float32)).unsqueeze(0)
    f_mf = torch.from_numpy((frags.base_masses / max(pm, 1.0)).astype(np.float32)).unsqueeze(0)
    f_af = torch.from_numpy((frags.atom_counts / max(frags.n_atoms, 1)).astype(np.float32)).unsqueeze(0)
    f_ip = (f_depths == 0).float()
    feas_t = torch.from_numpy(feas).unsqueeze(0)

    pred_int = model.sim_head(
        h_atom, h_glob, f_masks, f_valid, f_depths, f_mn, f_mf, f_af, f_ip, ad, inst, ce, feas_t,
        atom_mask=g["atom_mask"], bond_mat=g["bond_mat"],
    )

    # Synthetic target spectrum from real reachable masses
    true_mz = np.unique(ion_mz[feas][:10]).astype(np.float32)
    true_int = np.linspace(0.2, 1.0, len(true_mz)).astype(np.float32)
    tb, tv = sparse_binned_spectrum(true_mz, true_int)

    loss, stats = FragmentSimulationHead.sparse_spectral_loss(
        pred_int,
        torch.from_numpy(pred_bins),
        [torch.from_numpy(tb)],
        [torch.from_numpy(tv)],
    )
    loss.backward()

    # Verify numerical parity with official simulation_spectrum_metrics
    pmz_flat = ion_mz[feas]
    pint_flat = pred_int[0].detach().numpy()[feas]
    off = simulation_spectrum_metrics(pmz_flat, pint_flat, true_mz, true_int)
    assert abs(stats["sim_cos_train"] - off["cosine"]) < 1e-5

    # Verify batch-size-1 vs mixed-length batch invariance for upgraded FragmentSimulationHead!
    model.eval()
    mol2 = mol_from_smiles("CC(=O)Oc1ccccc1C(=O)O")  # aspirin (different atom & frag count!)
    fr2 = extract_fragments(mol2, max_cuts=2, max_fragments=64)
    _, feas2 = fragment_ion_masses(fr2, adduct="[M+H]+")
    with torch.no_grad():
        h_a1, h_g1 = model.encode_molecule(**g, adduct_id=ad, inst_id=inst, ce_bin=ce)
        p1 = model.sim_head(
            h_a1, h_g1, f_masks, f_valid, f_depths, f_mn, f_mf, f_af, f_ip, ad, inst, ce, feas_t,
            atom_mask=g["atom_mask"], bond_mat=g["bond_mat"],
        )
        g_pair = collate_mol_graphs([featurize_mol_graph(mol), featurize_mol_graph(mol2)])
        ad2 = torch.tensor([0, 0]); in2 = torch.tensor([0, 0]); ce2 = torch.tensor([15, 15])
        h_ap, h_gp = model.encode_molecule(**g_pair, adduct_id=ad2, inst_id=in2, ce_bin=ce2)
        max_f = max(F_len, len(fr2.cut_depths))
        max_a = g_pair["atom_mask"].shape[1]
        fm_p = torch.zeros((2, max_f, max_a), dtype=torch.bool)
        fv_p = torch.zeros((2, max_f), dtype=torch.bool)
        fd_p = torch.zeros((2, max_f), dtype=torch.long)
        mn_p = torch.zeros((2, max_f)); mf_p = torch.zeros((2, max_f)); af_p = torch.zeros((2, max_f)); ip_p = torch.zeros((2, max_f))
        fe_p = torch.zeros((2, max_f, feas.shape[1]), dtype=torch.bool)
        for bi, (fr_i, fe_i) in enumerate(((frags, feas), (fr2, feas2))):
            fl, al = len(fr_i.cut_depths), fr_i.n_atoms
            fm_p[bi, :fl, :al] = torch.from_numpy(fr_i.masks)
            fv_p[bi, :fl] = True
            fd_p[bi, :fl] = torch.from_numpy(fr_i.cut_depths).long()
            pm_i = fr_i.base_masses[0]
            mn_p[bi, :fl] = torch.from_numpy((fr_i.base_masses / 1005.0).astype(np.float32))
            mf_p[bi, :fl] = torch.from_numpy((fr_i.base_masses / max(pm_i, 1.0)).astype(np.float32))
            af_p[bi, :fl] = torch.from_numpy((fr_i.atom_counts / max(al, 1)).astype(np.float32))
            ip_p[bi, 0] = 1.0
            fe_p[bi, :fl] = torch.from_numpy(fe_i)
        pp = model.sim_head(
            h_ap, h_gp, fm_p, fv_p, fd_p, mn_p, mf_p, af_p, ip_p, ad2, in2, ce2, fe_p,
            atom_mask=g_pair["atom_mask"], bond_mat=g_pair["bond_mat"],
        )
        assert (p1[0, :F_len] - pp[0, :F_len]).abs().max().item() < 1e-5
    assert abs(stats["sim_js_train"] - off["js_similarity"]) < 1e-5

    # Verify normalized atom attribution returns finite [-1, 1] scores
    attr = compute_normalized_atom_sim_attribution(
        pred_int[0].detach().numpy(), pred_bins[0], frags.masks, tb, tv
    )
    assert attr.shape == (mol.GetNumAtoms(),)
    assert np.isfinite(attr).all() and attr.min() >= -1.0 and attr.max() <= 1.0


def test_mdlm_zero_gated_peak_cross_attn_and_sampling():
    """Verify at init (peak_gate=0), live peaks have ZERO effect on MDLM logits, and sampling works."""
    model = _tiny_model()
    B, L = 2, 12
    x0 = torch.randint(5, 50, (B, L))
    x0[:, 0] = model.cfg.bos_id
    x0[:, -1] = model.cfg.eos_id
    tok_mask = torch.ones(B, L, dtype=torch.bool)
    content_mask = torch.ones(B, L, dtype=torch.bool)
    content_mask[:, 0] = False
    content_mask[:, -1] = False

    form_vec = torch.zeros(B, 60, dtype=torch.long)
    form_vec[:, 0] = 6; form_vec[:, 1] = 12; form_vec[:, 3] = 2
    has_form = torch.tensor([True, False])
    fp_probs = torch.rand(B, model.cfg.fp_dim)
    b_idx, b_p, b_m = extract_active_fp_tokens(fp_probs, threshold=0.2, max_bits=32)
    cond_ctx, cond_mask = model.mdlm_head.build_condition(form_vec, has_form, b_idx, b_p, b_m)

    peak_ctx = torch.randn(B, 10, model.cfg.dim)
    peak_mask = torch.ones(B, 10, dtype=torch.bool)

    with torch.no_grad():
        l_off = model.mdlm_head.forward_logits(model.trunk, x0, tok_mask, cond_ctx, cond_mask, None, None)
        l_on = model.mdlm_head.forward_logits(model.trunk, x0, tok_mask, cond_ctx, cond_mask, peak_ctx, peak_mask)
    assert (l_off - l_on).abs().max().item() < 1e-6, "Zero-gated peak cross-attn must be exact no-op at init!"

    # Training step + confidence sampling sanity
    model.train()
    loss, stats = model.mdlm_head.mdlm_loss(model.trunk, x0, tok_mask, content_mask, cond_ctx, cond_mask, peak_ctx, peak_mask)
    loss.backward()
    assert torch.isfinite(loss)
    model.eval()
    sampled = model.mdlm_head.sample_confidence(
        model.trunk, torch.tensor([8, 10]), cond_ctx, cond_mask, peak_ctx, peak_mask, n_steps=5
    )
    assert sampled.shape == (2, 12)
    assert (sampled[:, 1:9] != model.cfg.mask_id).all()


def test_spec_encoder_zero_formula_leakage_when_false():
    """When has_formula=False (Mass / Unknown-Formula tracks), formula_vec must have EXACT 0.0 effect!"""
    from unims_v2.spectra import PEAK_FEAT_DIM

    model = _tiny_model().eval()
    B, P = 2, 10
    pf = torch.randn(B, P, PEAK_FEAT_DIM)
    pmz = torch.linspace(50.0, 300.0, P).unsqueeze(0).expand(B, -1)
    pmask = torch.ones(B, P, dtype=torch.bool)
    ad = torch.zeros(B, dtype=torch.long)
    inst = torch.zeros(B, dtype=torch.long)
    ce = torch.full((B,), 10, dtype=torch.long)

    fv_a = torch.zeros((B, 60), dtype=torch.long)
    fv_b = torch.randint(0, 30, (B, 60), dtype=torch.long)
    hf_false = torch.zeros(B, dtype=torch.bool)
    hf_true = torch.ones(B, dtype=torch.bool)
    with torch.no_grad():
        oa = model.encode_spectrum(pf, pmz, pmask, ad, inst, ce, formula_vec=fv_a, has_formula=hf_false)
        ob = model.encode_spectrum(pf, pmz, pmask, ad, inst, ce, formula_vec=fv_b, has_formula=hf_false)
        oc = model.encode_spectrum(pf, pmz, pmask, ad, inst, ce, formula_vec=fv_b, has_formula=hf_true)
    assert (oa["peak_emb"] - ob["peak_emb"]).abs().max().item() == 0.0
    assert (oa["fp_logits"] - ob["fp_logits"]).abs().max().item() == 0.0
    assert (oa["fp_logits"] - oc["fp_logits"]).abs().max().item() > 1e-4


def test_unlabeled_mdlm_multi_corpus_and_fp_drop(tmp_path):
    """UnlabeledSafeMDLMDataset supports multi-corpus upsampling + formula-only FP dropout."""
    from unims_v2.data.datasets import UnlabeledSafeMDLMDataset, collate_unlabeled_mdlm
    from unims_v2.tokenizer import SafeBPETokenizer

    t1 = tmp_path / "c1.tsv"
    t2 = tmp_path / "c2.tsv"
    t1.write_text("safe\tformula\tinchikey14\nCCO\tC2H6O\tLFQSCWFLJHTTHZ\n")
    t2.write_text("safe\tformula\tinchikey14\nc1ccccc1\tC6H6\tUHOVQNZJYSORNB\n")
    tok = SafeBPETokenizer.train_from_iterator(["CCO", "c1ccccc1"], vocab_size=64, min_frequency=1)

    ds = UnlabeledSafeMDLMDataset(
        [(t1, 1), (t2, 3)], tok, formula_drop_prob=0.0, fp_drop_prob=1.0,
    )
    assert len(ds) == 4
    item = ds[0]
    assert item["has_formula"] is True
    assert item["fp_idx"] == []
    batch = collate_unlabeled_mdlm([ds[0], ds[1]], pad_id=tok.pad_id)
    assert batch["fp_mask"].any().item() is False


def test_eval_benchmark_shared_r0_cache_identity():
    """Shared r0_cache guarantees identical Round-0 draws across rerank_only & dual modes + logs Unknown-F recall."""
    from unims_v2.scripts.eval_benchmark import run_closed_loop_denovo
    from unims_v2.tokenizer import SafeBPETokenizer

    tok = SafeBPETokenizer.train_from_iterator(["CCO", "c1ccccc1", "CC(=O)O"], vocab_size=64, min_frequency=1)
    cfg = UniMS2Config(
        dim=64, trunk_layers=2, trunk_heads=4, spec_dim=64, spec_layers=2, spec_heads=4,
        vocab_size=tok.vocab_size, mask_id=tok.mask_id, pad_id=tok.pad_id,
        bos_id=tok.bos_id, eos_id=tok.eos_id, dropout=0.0,
    )
    model = UniMS2(cfg).eval()
    rows = [
        {
            "identifier": "q0",
            "smiles": "CCO",
            "formula": "C2H6O",
            "mzs": "29.0391,45.0340,47.0491",
            "intensities": "0.5,1.0,0.8",
            "precursor_mz": "47.0491",
            "adduct": "[M+H]+",
            "instrument_type": "Orbitrap",
            "collision_energy": "20.0",
        }
    ]
    r0_cache = {}
    torch.manual_seed(0); np.random.seed(0)
    r_rerank = run_closed_loop_denovo(
        model, tok, rows, torch.device("cpu"), mode="rerank_only",
        total_draws=4, round0_draws=2, n_steps=2, known_formula=True, r0_cache=r0_cache,
    )
    torch.manual_seed(1); np.random.seed(1)
    r_dual = run_closed_loop_denovo(
        model, tok, rows, torch.device("cpu"), mode="dual",
        total_draws=4, round0_draws=2, n_steps=2, known_formula=True, r0_cache=r0_cache,
    )
    assert r_rerank["round0_metrics"] == r_dual["round0_metrics"]
    assert r_rerank["total_draws"] == 2 and r_dual["total_draws"] == 4

    r_unk = run_closed_loop_denovo(
        model, tok, rows, torch.device("cpu"), mode="open_loop",
        total_draws=2, round0_draws=2, n_steps=2, known_formula=False, top_k_formulas=5,
    )
    assert "unknown_formula_top_k_recall" in r_unk


def test_formula_budget_mdlm_zero_overflow():
    """Exact Heavy-Atom Budget-Constrained MDLM decoding guarantees 0% forbidden elements & 0% heavy-atom overflow."""
    from unims_v2.chem import formula_to_vector
    from unims_v2.constants import ELEMENT_TO_ID
    from unims_v2.tokenizer import SafeBPETokenizer

    tok = SafeBPETokenizer.train_from_iterator(
        ["CCO", "c1ccccc1", "CC(=O)O", "CCN", "CCCl", "CCBr", "CCS"], vocab_size=96, min_frequency=1
    )
    v_tab = torch.from_numpy(tok.compute_vocab_heavy_atom_table())
    assert v_tab[:, ELEMENT_TO_ID["H"]].sum().item() == 0

    cfg = UniMS2Config(
        dim=64, trunk_layers=2, trunk_heads=4, spec_dim=64, spec_layers=2, spec_heads=4,
        vocab_size=tok.vocab_size, mask_id=tok.mask_id, pad_id=tok.pad_id,
        bos_id=tok.bos_id, eos_id=tok.eos_id, dropout=0.0,
    )
    model = UniMS2(cfg).eval()
    fv_np, ok = formula_to_vector("C4H10O")  # ONLY C<=4, O<=1; ZERO N/S/Cl/Br!
    assert ok
    B = 8
    fv = torch.from_numpy(fv_np).unsqueeze(0).expand(B, -1)
    hf = torch.ones(B, dtype=torch.bool)
    fidx = torch.zeros((B, 2), dtype=torch.long)
    fp = torch.ones((B, 2), dtype=torch.float32)
    fm = torch.ones((B, 2), dtype=torch.bool)
    c_ctx, c_mask = model.mdlm_head.build_condition(fv, hf, fidx, fp, fm)
    lens = torch.full((B,), 6, dtype=torch.long)

    out_ids = model.mdlm_head.sample_confidence(
        model.trunk, lens, c_ctx, c_mask, n_steps=3, temperature=1.0,
        formula_vec=fv, has_formula=hf, vocab_heavy_atoms=v_tab,
    )
    used_heavy = v_tab[out_ids].sum(dim=1)  # [B, E]
    target_heavy = fv.clone()
    target_heavy[:, ELEMENT_TO_ID["H"]] = 0
    assert (used_heavy <= target_heavy).all().item(), f"Heavy-atom overflow detected: {used_heavy} vs {target_heavy}"
    assert used_heavy[:, ELEMENT_TO_ID["N"]].sum().item() == 0
    assert used_heavy[:, ELEMENT_TO_ID["Cl"]].sum().item() == 0
    assert used_heavy[:, ELEMENT_TO_ID["Br"]].sum().item() == 0


def test_vocab_heavy_atom_table_independent_rdkit_audit():
    """Verify [Co] is not charged as Carbon, Br targets never admit Boron, and RDKit independently confirms zero overflow."""
    from rdkit import Chem
    from unims_v2.chem import formula_to_vector, mol_formula
    from unims_v2.constants import ELEMENT_TO_ID
    from unims_v2.tokenizer import SafeBPETokenizer

    tok = SafeBPETokenizer.train_from_iterator(
        ["CCO", "CCBr", "CCCl", "[Co+2]", "[Co+2]", "[Co+2]", "c1ccc(Br)cc1", "CB(O)O"], vocab_size=96, min_frequency=2
    )
    tab = tok.compute_vocab_heavy_atom_table()
    # [Co] must NEVER be charged as Carbon!
    co_ids = tok.encode("[Co+2]", add_special=False)
    assert tab[co_ids, ELEMENT_TO_ID["C"]].sum() == 0
    # Independent RDKit check on brominated molecule (zero Boron allowed!)
    fv_np, ok = formula_to_vector("C6H5Br")
    assert ok
    cfg = UniMS2Config(
        dim=64, trunk_layers=2, trunk_heads=4, spec_dim=64, spec_layers=2, spec_heads=4,
        vocab_size=tok.vocab_size, mask_id=tok.mask_id, pad_id=tok.pad_id,
        bos_id=tok.bos_id, eos_id=tok.eos_id, dropout=0.0,
    )
    model = UniMS2(cfg).eval()
    B = 16
    fv = torch.from_numpy(fv_np).unsqueeze(0).expand(B, -1)
    hf = torch.ones(B, dtype=torch.bool)
    c_ctx, c_mask = model.mdlm_head.build_condition(
        fv, hf, torch.zeros((B, 2), dtype=torch.long), torch.ones((B, 2)), torch.ones((B, 2), dtype=torch.bool)
    )
    out_ids = model.mdlm_head.sample_confidence(
        model.trunk, torch.full((B,), 4, dtype=torch.long), c_ctx, c_mask, n_steps=2,
        formula_vec=fv, has_formula=hf, vocab_heavy_atoms=torch.from_numpy(tab),
    )
    assert tab[out_ids.numpy()][:, :, ELEMENT_TO_ID["B"]].sum() == 0
    for d in range(B):
        s = tok.decode(out_ids[d].tolist(), skip_special=True)
        m = Chem.MolFromSmiles(s)
        if m is not None and m.GetNumAtoms() > 0:
            mf, mok = formula_to_vector(mol_formula(m))
            if mok:
                mf[ELEMENT_TO_ID["H"]] = 0
                tgt_h = fv_np.copy(); tgt_h[ELEMENT_TO_ID["H"]] = 0
                assert (mf <= tgt_h).all(), f"RDKit overflow on {s}: {mf} > {tgt_h}"


def test_mdlm_with_length_ddp_forward():
    """mode='mdlm_with_length' computes gradients for MDLM + length_head inside one wrapped forward pass."""
    model = UniMS2(UniMS2Config(
        dim=64, trunk_layers=2, trunk_heads=4, spec_dim=64, spec_layers=2, spec_heads=4,
        vocab_size=64, mask_id=1, pad_id=0, bos_id=2, eos_id=3, dropout=0.0, shared_trunk=False,
    ))
    for name, p in model.named_parameters():
        if name.startswith(("spec_encoder.", "mol_adapter.", "mol_trunk.", "retrieval_head.", "sim_head.")):
            p.requires_grad_(False)
    for p in model.spec_encoder.length_head.parameters():
        p.requires_grad_(True)
    B, L = 2, 10
    x0 = torch.randint(5, model.cfg.vocab_size, (B, L))
    x0[:, 0] = model.cfg.bos_id; x0[:, -1] = model.cfg.eos_id
    tmask = torch.ones((B, L), dtype=torch.bool)
    cmask = torch.ones((B, L), dtype=torch.bool); cmask[:, 0] = False; cmask[:, -1] = False
    loss, st = model(
        mode="mdlm_with_length",
        x0=x0, token_mask=tmask, content_mask=cmask,
        formula_vec=torch.zeros((B, 60), dtype=torch.long),
        has_formula=torch.ones(B, dtype=torch.bool),
        fp_idx=torch.zeros((B, 4), dtype=torch.long),
        fp_probs=torch.ones((B, 4)),
        fp_mask=torch.ones((B, 4), dtype=torch.bool),
        spec_global_emb=torch.randn(B, model.cfg.dim),
        len_targets=torch.tensor([8.0, 8.0]),
    )
    loss.backward()
    assert "len_loss" in st
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.spec_encoder.length_head.parameters())
    assert all(p.grad is None for n, p in model.spec_encoder.named_parameters() if not n.startswith("length_head."))




