"""Pillar 2 integration tests using real fragment extraction and a small CPU SimLoRA."""
from __future__ import annotations

import sys

import numpy as np
import pytest
import torch

from unims_v2.constants import ADDUCT_TO_ID, CE_UNK_ID, MZ_MAX, PROTON_MASS, SODIUM_ION_MASS
from unims_v2.data.datasets import PairedMSDataset, build_mol_feature_cache, collate_paired_ms
from unims_v2.models.simulator import FragmentSimulationHead
from unims_v2.models.unims import UniMS2, UniMS2Config
from unims_v2.scripts import generate_self_bootstrapped_spectra as generate
from unims_v2.scripts import train_ar_dpo, train_ar_fullscale, train_spec_fp_lora
from unims_v2.scripts.train_sim_head_polish import evaluate_sim_quadrants, remap_state_dict_for_sim_lora
from unims_v2.spectra import (
    annotate_peaks_subformula, official_bin_indices, sparse_binned_spectrum, sparse_cosine_and_js,
)
from unims_v2.tokenizer import SafeBPETokenizer


@pytest.fixture
def model():
    torch.manual_seed(17)
    return UniMS2(UniMS2Config(
        dim=32, trunk_layers=1, trunk_heads=4, spec_dim=32, spec_layers=1, spec_heads=4,
        frag_dim=32, frag_layers=1, frag_heads=4, retrieval_proj_dim=16, vocab_size=128,
        shared_trunk=False, use_sim_lora=True, sim_lora_rank=4, sim_lora_alpha=8.0,
        use_dag_sim=True, use_subform=True, dropout=0.0,
    )).eval()


@pytest.fixture
def panel():
    cache = build_mol_feature_cache(["CCCO"], max_cuts=1, max_fragments=16, workers=1)
    rows = []
    for i, (adduct, ce) in enumerate([("[M+H]+", "30"), ("[M+H]+", ""), ("[M+Na]+", "20")]):
        ions = cache["CCCO"]["ion_na" if i == 2 else "ion_h"]
        precursor, fragment = ions[:2, 19 if i == 2 else 6]
        rows.append(dict(
            identifier=str(i), smiles="CCCO", formula="C3H8O", adduct=adduct,
            collision_energy=ce, instrument_type="orbitrap", precursor_mz=str(precursor),
            simulation_challenge="True" if i == 0 else "false",
            mzs=f"{precursor},{fragment}", intensities="1,0.5",
        ))
    return rows, cache


@pytest.mark.parametrize("channels", [13, 26])
def test_exact_precursor_removal_and_gradient(channels):
    # Duplicate predictions in both the precursor bin and a retained bin, plus adjacent bins.
    precursor = 100.001
    mz = np.array([100.001, 100.009, 99.999, 99.998, 100.011], np.float32)
    p = np.array([0.1, 0.3, 0.2, 0.1, 0.25], np.float32)
    t = np.array([0.5, 0.1, 0.7, 0.1, 0.5], np.float32)
    tb, tv = sparse_binned_spectrum(mz, t)
    p_ref = sparse_binned_spectrum(mz, p, precursor, remove_precursor=True)
    t_ref = sparse_binned_spectrum(mz, t, precursor, remove_precursor=True)
    expected, _ = sparse_cosine_and_js(*p_ref, *t_ref)
    pbin = int(official_bin_indices(mz)[0])
    bins = torch.full((2, 1, channels), -1)
    pred = torch.zeros(2, 1, channels)
    bins[:, 0, -5:] = torch.from_numpy(official_bin_indices(mz))
    pred[:, 0, -5:] = torch.from_numpy(p)
    pred.requires_grad_()
    # Row two has no non-precursor target, so contributes only to the original loss.
    args = (pred, bins, [torch.from_numpy(tb), torch.tensor([pbin])], [torch.from_numpy(tv), torch.ones(1)])
    base, _ = FragmentSimulationHead.sparse_spectral_loss(*args)
    loss, stats = FragmentSimulationHead.sparse_spectral_loss(
        *args, noprec_cos_weight=1.5, precursor_bins=torch.tensor([pbin, pbin]),
    )
    assert stats["sim_noprec_cos_train"] == expected
    torch.testing.assert_close(loss, base + 1.5 * (1 - expected))
    delta_grad = torch.autograd.grad(loss - base, pred, retain_graph=True)[0]
    assert not delta_grad[1].any() and not delta_grad[0, 0, -5:-3].any()
    assert delta_grad[0, 0, -3:].abs().sum() > 0
    loss.backward()
    assert torch.isfinite(pred.grad).all()


def test_precursor_only_prediction_and_disabled_loss():
    pred = torch.tensor([[[1.0, 0.0]]], requires_grad=True)
    args = (pred, torch.tensor([[[50, 60]]]), [torch.tensor([50, 60])], [torch.ones(2)])
    base, stats = FragmentSimulationHead.sparse_spectral_loss(*args)
    for optional in ({"noprec_cos_weight": 1.0}, {"precursor_bins": torch.tensor([50])}):
        disabled, original_stats = FragmentSimulationHead.sparse_spectral_loss(*args, **optional)
        assert torch.equal(base, disabled) and original_stats == stats
    loss, stats = FragmentSimulationHead.sparse_spectral_loss(
        *args, noprec_cos_weight=0.5, precursor_bins=torch.tensor([50]),
    )
    assert stats["sim_noprec_cos_train"] == 0.0
    torch.testing.assert_close(loss, base + 0.5)
    loss.backward()
    assert torch.isfinite(pred.grad).all()


@pytest.mark.parametrize("target", [[], [1.0], [1.0, 1e-9]])
def test_no_fragment_targets_are_skipped(target):
    pred = torch.tensor([[[1.0, 0.0]]], requires_grad=True)
    args = (pred, torch.tensor([[[50, 60]]]), [torch.tensor([50, 60][:len(target)])], [torch.tensor(target)])
    base, _ = FragmentSimulationHead.sparse_spectral_loss(*args)
    loss, stats = FragmentSimulationHead.sparse_spectral_loss(
        *args, noprec_cos_weight=1.0, precursor_bins=torch.tensor([50]),
    )
    assert torch.equal(loss, base) and stats["sim_noprec_cos_train"] == 0.0
    loss.backward()
    assert torch.isfinite(pred.grad).all()


def test_mixed_batch_and_sim_only(panel, model):
    rows, cache = panel
    assert [r["sim_eligible"] for r in PairedMSDataset(rows, cache).records] == [True, False, False]
    ds = PairedMSDataset(rows, cache, include_all_sim=True)
    assert collate_paired_ms([ds[0]], cache)["target_vals_list"][0].dtype == torch.float32
    b = collate_paired_ms(list(ds), cache, preserve_target_precision=True)
    assert b["target_vals_list"][0].dtype == torch.float64
    assert b["sim_eligible"].all()
    assert b["is_sim_challenge"].dtype == torch.bool
    assert b["is_sim_challenge"].tolist() == [True, False, False]
    assert b["precursor_bin"].dtype == torch.int64
    assert b["precursor_bin"].tolist() == official_bin_indices([r["precursor_mz"] for r in rows]).tolist()
    assert b["ce_bin"][1] == CE_UNK_ID
    assert b["pred_bins"].shape[-1] == 26
    assert not b["feasible_mask"][:2, :, 13:].any()
    np.testing.assert_array_equal(b["pred_bins"][2].numpy(), cache["CCCO"]["bins_na"])
    np.testing.assert_array_equal(b["feasible_mask"][2].numpy(), cache["CCCO"]["feas_na"])
    assert b["pred_bins"][2, 0, 19] == b["precursor_bin"][2]
    invalid = dict(rows[0], adduct="[M+K]+", precursor_mz=str(MZ_MAX), simulation_challenge="false")
    bad = PairedMSDataset([invalid], cache, include_all_sim=True).records[0]
    assert bad["precursor_bin"] == -1 and not bad["sim_eligible"]

    keys = ("mol", "adduct_id", "inst_id", "ce_bin", "frag_masks", "frag_valid", "frag_depths",
            "frag_mass_norm", "frag_mass_frac", "frag_atom_frac", "frag_is_parent")
    inputs = dict(
        mode="sim_only", **{k: b[k] for k in keys}, frag_feasible=b["feasible_mask"],
        frag_bins=b["pred_bins"], target_bins=b["target_bins_list"], target_vals=b["target_vals_list"],
        precursor_bins=b["precursor_bin"], noprec_cos_weight=0.7,
    )
    # AdaLN-Zero starts with a zero conditioning projection. Train it before checking the embeddings.
    opt = torch.optim.SGD(model.sim_head.parameters(), lr=0.1)
    model(**inputs)[0].backward()
    opt.step()
    model.zero_grad()
    loss, stats = model(**inputs)
    assert 0 < stats["sim_noprec_cos_train"] < 1
    loss.backward()
    for grad in (model.sim_head.amp_head.weight.grad[13:], model.sim_head.ce_emb.weight.grad[CE_UNK_ID],
                 model.sim_head.adduct_emb.weight.grad[ADDUCT_TO_ID["[M+Na]+"]]):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_sim_lora_warm_start(model, tmp_path):
    with torch.no_grad():
        for key, param in model.mol_trunk.named_parameters():
            if key.endswith(".lora_b"):
                param.normal_()
    ckpt = tmp_path / "warm.pt"
    torch.save(model.state_dict(), ckpt)
    raw = torch.load(ckpt, map_location="cpu", weights_only=True)
    restored = UniMS2(model.cfg)
    remapped = remap_state_dict_for_sim_lora(raw, restored.state_dict())
    restored.load_state_dict(remapped, strict=True)
    for key, tensor in restored.state_dict().items():
        if key.startswith(("mol_trunk.", "sim_head.")):
            assert torch.equal(tensor, raw[key]), key
    del raw[next(k for k in raw if k.startswith("mol_trunk.") and k.endswith(".base.weight"))]
    with pytest.raises(RuntimeError, match="base weight"):
        remap_state_dict_for_sim_lora(raw, restored.state_dict())


def test_quadrants(panel, model):
    rows, cache = panel
    metrics = evaluate_sim_quadrants(model, rows, cache, torch.device("cpu"), 1, 16)
    assert set(metrics) == {"sim_challenge", "mh_noce", "mna_all"}
    for result in metrics.values():
        assert result["n_queries"] == 1
        for key in ("cosine", "js_similarity", "cosine_no_precursor"):
            assert 0.0 < result[key] <= 1.0


def test_peak_jitter_preserves_precursor_and_normalization():
    mz = np.array([[30.005, 60.005, 80.005]], dtype=np.float32)
    intensity = np.array([[0.6, 1.0, 0.8]], dtype=np.float32)
    peaks, values = generate._pack_predicted_spectrum(
        intensity, mz, official_bin_indices(mz), np.ones_like(mz, dtype=bool),
        precursor_mz=mz[0, 1], rng=np.random.default_rng(3), mz_jitter_ppm=15, int_jitter_sigma=0.25,
    )
    assert peaks[1] == mz[0, 1] and np.all(peaks[::2] != mz[0, ::2])
    assert np.all((peaks >= 10) & (peaks <= MZ_MAX - 0.1))
    assert values.max() == 1.0 and not np.array_equal(values, intensity[0].astype(np.float16))


def test_mixed_shard_round_trip(tmp_path, model, monkeypatch):
    cache = tmp_path / "data_cache"
    cache.mkdir()
    (cache / "holdout_inchikey14.txt").write_text("")
    (cache / "mols_2.5M_datasafe.tsv").write_text("smiles\tformula\nCCCO\tC3H8O\nCC(C)O\tC3H8O\n")
    ckpt = tmp_path / "model.pt"
    # Make zero-shift parent and fragment channels survive top-K for both adducts.
    with torch.no_grad():
        model.sim_head.amp_head.weight.zero_()
        model.sim_head.amp_head.bias.fill_(-20)
        model.sim_head.amp_head.bias[[6, 19]] = 1
    torch.save({"cfg": vars(model.cfg), "model": model.state_dict()}, ckpt)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", [
        "generate", "--ckpt", str(ckpt), "--workspace", str(tmp_path), "--out-name", "mixed.pt",
        "--workers", "1", "--seed", "1", "--max-cuts", "1", "--max-frags", "16",
        "--adduct-na-prob", "0.5", "--noce-prob", "1", "--spectra-per-mol", "1",
        "--mz-jitter-ppm", "1", "--int-jitter-sigma", "0.15",
    ])
    generate.main()
    path = cache / "mixed.pt"
    shard = torch.load(path, weights_only=False)
    na = ADDUCT_TO_ID["[M+Na]+"]
    assert shard["adduct_id"].tolist() == [ADDUCT_TO_ID["[M+H]+"], na]
    assert shard["ce_bin"].tolist() == [CE_UNK_ID, CE_UNK_ID]
    assert shard["peak_mzs"].dtype == np.float32 and shard["peak_ints"].dtype == np.float16
    assert shard["peak_offsets"][-1] == len(shard["peak_mzs"]) == len(shard["peak_ints"])
    for i, shift in enumerate([PROTON_MASS, SODIUM_ION_MASS]):
        expected = np.float32(60.05751487784 + shift)  # C3H8O
        assert shard["precursor_mz"][i] == expected
        a, b = shard["peak_offsets"][i:i + 2]
        assert expected in shard["peak_mzs"][a:b]
        assert shard["peak_ints"][a:b].max() == 1.0
        assert np.all(np.diff(shard["peak_mzs"][a:b]) >= 0)

    fp = train_spec_fp_lora.BootstrappedFPSpectrumDataset([path], set(), augment_spectrum=False)[1]
    assert fp["adduct_id"] == na and fp["ce_bin"] == CE_UNK_ID
    sf = annotate_peaks_subformula(fp["peak_mz"], fp["formula_vec"], adduct="[M+Na]+")
    np.testing.assert_array_equal(fp["subform_feats"], sf)
    assert not np.array_equal(sf, annotate_peaks_subformula(fp["peak_mz"], fp["formula_vec"], adduct="[M+H]+"))

    tokenizer = SafeBPETokenizer.train_from_iterator(shard["smiles"], vocab_size=128)
    ar = train_ar_fullscale.SelfBootstrappedMDLMDataset([path], tokenizer, set(), augment_spectrum=False)
    batch = train_ar_fullscale.collate_bootstrapped_mdlm([ar[1]])
    assert batch["adduct_id"].item() == na and batch["ce_bin"].item() == CE_UNK_ID
    ar_sf = train_ar_fullscale._compute_batch_subform(
        batch["peak_mz"].numpy(), batch["peak_mask"].numpy(), batch["formula_vec"].numpy(),
        batch["adduct_id"].numpy(), torch.device("cpu"),
    )
    np.testing.assert_array_equal(ar_sf[0].numpy(), sf)

    bank = train_ar_dpo.CleanSynthSpectrumBank([path], set())
    monkeypatch.setattr(train_ar_dpo, "augment_spectrum_peaks", lambda mz, it, *args, **kwargs: (mz, it))
    query = bank.encode_query(model, 1, torch.device("cpu"), 1.0, 2.0, np.random.default_rng(7))
    assert query["ad_str"] == "[M+Na]+" and query["ad_id"] == na
    assert query["prec"] == shard["precursor_mz"][1] and query["ce_id"] == CE_UNK_ID
    assert torch.isfinite(query["peak_emb"]).all()
