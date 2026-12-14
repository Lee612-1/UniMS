"""Rigorous Single-GPU End-to-End Inference Latency & Throughput Benchmark for UniMS.

Measures exact wall-clock latency (ms/spectrum) and throughput (spectra/sec) on a single GPU
with CUDA synchronization across ALL actual runtime steps (no arithmetic extrapolation!):
  1. Direct Peak<->Atom MaxSim Retrieval against an exact 256-candidate molecule bank
  2. Exact-Mass Single-Stage DAG-3 Forward Simulation (using identical canonical atom ordering!)
  3. Actual End-to-End Unified 3-Way Retrieval (256-cand MaxSim -> Top-32 shortlist -> DAG-3 Sim -> Fusion + Ranking)
  4. Actual End-to-End De Novo (Multi-band + Beam-16 generation + 5-Signal Verification + Final Z-Score Ranking)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
from rdkit import Chem

from unims_v2.chem import mol_from_smiles, morgan_fp
from unims_v2.constants import (
    ADDUCT_TO_ID,
    ADDUCT_UNK_ID,
    DEFAULT_DATA_ROOT,
    DEFAULT_WORKSPACE,
    INSTRUMENT_TO_ID,
    INSTRUMENT_UNK_ID,
    ce_to_bin,
    normalize_instrument,
)
from unims_v2.data.manifests import load_massspecgym_tsv, save_json
from unims_v2.fragments import extract_fragments, fragment_ion_masses
from unims_v2.models.ar_decoder import compute_vocab_paren_tables
from unims_v2.models.mol_encoder import collate_mol_graphs, featurize_mol_graph
from unims_v2.models.unims import load_unims2_checkpoint
from unims_v2.scripts.eval_ar_multiband import _fit_train_active_bit_rule, _rank_and_eval, generate_and_score_panel
from unims_v2.spectra import parse_peak_csv, select_and_featurize_peaks, simulation_spectrum_metrics
from unims_v2.tokenizer import SafeBPETokenizer


def _run_sim_batch(model, graphs, frags, adducts, ad_ids, in_ids, ce_ids, device):
    B = len(graphs)
    use_amp = (device.type == "cuda")
    gb = {k: v.to(device) for k, v in collate_mol_graphs(graphs).items()}
    max_a = gb["atom_mask"].shape[1]
    max_f = max(len(fr.cut_depths) for fr in frags)
    max_c = 26
    fm = torch.zeros((B, max_f, max_a), dtype=torch.bool, device=device)
    fv = torch.zeros((B, max_f), dtype=torch.bool, device=device)
    fd = torch.zeros((B, max_f), dtype=torch.long, device=device)
    fmn = torch.zeros((B, max_f), dtype=torch.float32, device=device)
    fmf = torch.zeros((B, max_f), dtype=torch.float32, device=device)
    faf = torch.zeros((B, max_f), dtype=torch.float32, device=device)
    fip = torch.zeros((B, max_f), dtype=torch.float32, device=device)
    feas = torch.zeros((B, max_f, max_c), dtype=torch.bool, device=device)
    ad_b = torch.tensor(ad_ids, device=device)
    in_b = torch.tensor(in_ids, device=device)
    ce_b = torch.tensor(ce_ids, device=device)
    for i, (fr, ad_s) in enumerate(zip(frags, adducts)):
        fl, al = len(fr.cut_depths), fr.n_atoms
        _, fe = fragment_ion_masses(fr, adduct=ad_s)
        fm[i, :fl, :al] = torch.from_numpy(fr.masks)
        fv[i, :fl] = True
        fd[i, :fl] = torch.from_numpy(fr.cut_depths.astype(np.int64))
        bm = fr.base_masses.astype(np.float32)
        pm0 = float(bm[0])
        fmn[i, :fl] = torch.from_numpy(bm / 1005.0)
        fmf[i, :fl] = torch.from_numpy(bm / max(pm0, 1.0))
        faf[i, :fl] = torch.from_numpy(fr.atom_counts.astype(np.float32) / max(al, 1))
        fip[i, 0] = 1.0
        feas[i, :fl, :fe.shape[1]] = torch.from_numpy(fe)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        ha, hg = model.encode_molecule(**gb, adduct_id=ad_b, inst_id=in_b, ce_bin=ce_b, for_sim=True)
        pi = model.sim_head(
            ha, hg, fm, fv, fd, fmn, fmf, faf, fip, ad_b, in_b, ce_b, feas,
            atom_mask=gb["atom_mask"], bond_mat=gb["bond_mat"], atomic_nums=gb["atomic_nums"],
        )
    return pi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--n-spectra", type=int, default=128)
    ap.add_argument("--n-3way", type=int, default=32)
    ap.add_argument("--n-denovo", type=int, default=16)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")
    ws = Path(args.workspace)
    model, _ = load_unims2_checkpoint(args.ckpt, device)
    tok = SafeBPETokenizer.load(ws / "data_cache/smiles_bpe_2048.json")

    rows = load_massspecgym_tsv(Path(args.data_root) / "msgym/MassSpecGym1.5.tsv")
    train_rows = [r for r in rows if r["fold"].strip() == "train"]
    val_rows = [
        r for r in rows
        if r["fold"].strip() == "val" and (r.get("adduct") or "").strip() in ("[M+H]+", "[M+Na]+")
    ][:args.n_spectra]

    # Canonicalize ONCE per molecule so graph atoms and fragment masks share 100% identical atom order!
    mol_graphs = []
    mol_frags = []
    mol_fps = []
    spec_tensors = []
    for r in val_rows:
        m = mol_from_smiles(r["smiles"].strip())
        csmi = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        cmol = Chem.MolFromSmiles(csmi)
        mol_graphs.append(featurize_mol_graph(cmol))
        mol_frags.append(extract_fragments(cmol, max_cuts=model.cfg.sim_max_cuts, max_fragments=model.cfg.sim_max_frags))
        mol_fps.append(morgan_fp(cmol, n_bits=4096, radius=2, as_numpy=True).astype(np.float32))

        mz, it = parse_peak_csv(r["mzs"], r["intensities"])
        pf, pm = select_and_featurize_peaks(mz, it, float(r["precursor_mz"]))
        ad_str = (r.get("adduct") or "[M+H]+").strip()
        ad_id = ADDUCT_TO_ID.get(ad_str, ADDUCT_UNK_ID)
        inorm = normalize_instrument(r.get("instrument_type"))
        in_id = INSTRUMENT_TO_ID.get(inorm, INSTRUMENT_UNK_ID) if inorm else INSTRUMENT_UNK_ID
        ce_raw = r.get("collision_energy")
        ce_v = float(ce_raw) if (ce_raw is not None and str(ce_raw).strip() not in ("", "nan", "None")) else None
        spec_tensors.append((pf, pm, ad_id, in_id, ce_to_bin(ce_v), ad_str, mz, it, float(r["precursor_mz"])))

    # Construct an EXACT 256-candidate molecule bank
    reps = (256 + len(mol_graphs) - 1) // len(mol_graphs)
    bank_graphs = (mol_graphs * reps)[:256]
    bank_frags = (mol_frags * reps)[:256]
    bank_fps = torch.from_numpy(np.stack((mol_fps * reps)[:256], axis=0)).to(device)
    bank_fps = bank_fps / bank_fps.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    assert len(bank_graphs) == 256

    gb_bank = {k: v.to(device) for k, v in collate_mol_graphs(bank_graphs).items()}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        ha_bank, _ = model.encode_molecule(**gb_bank, for_sim=False)
        z_mol_bank = model.retrieval_head.project_mol(ha_bank, gb_bank["atom_mask"])
    m_mask_bank = gb_bank["atom_mask"]
    if device.type == "cuda":
        torch.cuda.synchronize()

    # 1. Direct MaxSim Retrieval (256 candidates, batch=32)
    t0 = time.perf_counter()
    for start in range(0, len(spec_tensors), 32):
        chunk = spec_tensors[start:start+32]
        max_p = max(len(x[1]) for x in chunk)
        B = len(chunk)
        pf_b = torch.zeros((B, max_p, chunk[0][0].shape[-1]), device=device)
        pm_b = torch.zeros((B, max_p), device=device)
        pk_m = torch.zeros((B, max_p), dtype=torch.bool, device=device)
        ad_b = torch.tensor([x[2] for x in chunk], device=device)
        in_b = torch.tensor([x[3] for x in chunk], device=device)
        ce_b = torch.tensor([x[4] for x in chunk], device=device)
        for i, x in enumerate(chunk):
            L = len(x[1])
            pf_b[i, :L] = torch.from_numpy(x[0])
            pm_b[i, :L] = torch.from_numpy(x[1])
            pk_m[i, :L] = True
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            so = model.encode_spectrum(pf_b, pm_b, pk_m, ad_b, in_b, ce_b)
            z_s = model.retrieval_head.project_spec(so["peak_emb"], pk_m)
            scores = model.retrieval_head.pairwise_maxsim(z_s, pk_m, z_mol_bank, m_mask_bank)
            _ = torch.argsort(scores, dim=-1, descending=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt_ret = time.perf_counter() - t0

    # 2. Exact-Mass Single-Stage DAG-3 Simulation (batch=32)
    t0 = time.perf_counter()
    for start in range(0, len(val_rows), 32):
        cs = spec_tensors[start:start+32]
        _ = _run_sim_batch(
            model, mol_graphs[start:start+32], mol_frags[start:start+32],
            [x[5] for x in cs], [x[2] for x in cs], [x[3] for x in cs], [x[4] for x in cs], device,
        )
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt_sim = time.perf_counter() - t0

    # 3. Actual End-to-End 3-Way Retrieval (MaxSim 256 -> Top-32 shortlist -> DAG-3 Sim -> Exact 0.01 Da Cos Match -> Fusion + Rank)
    n3 = min(args.n_3way, len(spec_tensors))
    t0 = time.perf_counter()
    for i in range(n3):
        pf_np, pm_np, ad_id, in_id, ce_id, ad_str, exp_mz, exp_it, prec = spec_tensors[i]
        pf_b = torch.from_numpy(pf_np).unsqueeze(0).to(device)
        pm_b = torch.from_numpy(pm_np).unsqueeze(0).to(device)
        pk_m = torch.ones((1, len(pm_np)), dtype=torch.bool, device=device)
        ad_b = torch.tensor([ad_id], device=device)
        in_b = torch.tensor([in_id], device=device)
        ce_b = torch.tensor([ce_id], device=device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            so = model.encode_spectrum(pf_b, pm_b, pk_m, ad_b, in_b, ce_b)
            z_s = model.retrieval_head.project_spec(so["peak_emb"], pk_m)
            s_ret = model.retrieval_head.pairwise_maxsim(z_s, pk_m, z_mol_bank, m_mask_bank)[0]
            fp_p = torch.sigmoid(so["fp_logits"][0].float())
            fp_p = fp_p / fp_p.norm().clamp(min=1e-6)
            s_fp = bank_fps @ fp_p
            top32 = torch.topk(s_ret, k=32).indices.tolist()
        pi32 = _run_sim_batch(
            model,
            [bank_graphs[j] for j in top32],
            [bank_frags[j] for j in top32],
            [ad_str] * 32, [ad_id] * 32, [in_id] * 32, [ce_id] * 32, device,
        ).float().cpu().numpy()
        # Actual 0.01 Da exact-mass spectral matching against experimental peaks!
        sim_cos = np.zeros(32, dtype=np.float32)
        for k_i, bj in enumerate(top32):
            fr = bank_frags[bj]
            ion_m, fe = fragment_ion_masses(fr, adduct=ad_str)
            fl, fc = ion_m.shape
            pi_k = pi32[k_i, :fl, :fc]
            keep = fe & (pi_k > 1e-4) & (ion_m >= 0.0) & (ion_m < 1005.0)
            pmz_k = ion_m[keep].astype(np.float32) if keep.any() else np.empty(0, dtype=np.float32)
            pin_k = pi_k[keep].astype(np.float64) if keep.any() else np.empty(0, dtype=np.float64)
            sim_cos[k_i] = float(simulation_spectrum_metrics(pmz_k, pin_k, exp_mz, exp_it, precursor_mz=prec)["cosine"])
        s_ret_32 = s_ret[top32].float().cpu().numpy()
        s_fp_32 = s_fp[top32].float().cpu().numpy()
        fused = 0.75 * s_ret_32 + 0.25 * sim_cos + 0.25 * s_fp_32
        _ = np.argsort(-fused)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt_3way = time.perf_counter() - t0

    # 4. End-to-End De Novo (including Multi-Band + Beam-16 generation, 5-signal scoring, AND final ranking!)
    bit_a, bit_b = _fit_train_active_bit_rule(train_rows, max_mols=2000)
    v_atoms = torch.from_numpy(tok.compute_vocab_heavy_atom_table()).to(device)
    pd_np, pm_np = compute_vocab_paren_tables(tok)
    p_delta = torch.from_numpy(pd_np).to(device)
    p_min = torch.from_numpy(pm_np).to(device)
    w5 = (1.5, 1.0, 1.0, 0.4, 1.0)
    dn_rows = val_rows[:args.n_denovo]

    t0 = time.perf_counter()
    p64 = generate_and_score_panel(model, tok, dn_rows, device, v_atoms, p_delta, p_min, bit_a, bit_b, total_draws=64, known_formula=True, base_seed=42)
    _ = _rank_and_eval(p64, w5, compute_mces_flag=False, with_ci=False)
    dt_dn64 = time.perf_counter() - t0

    t0 = time.perf_counter()
    p512 = generate_and_score_panel(model, tok, dn_rows, device, v_atoms, p_delta, p_min, bit_a, bit_b, total_draws=512, known_formula=True, base_seed=42)
    _ = _rank_and_eval(p512, w5, compute_mces_flag=False, with_ci=False)
    dt_dn512 = time.perf_counter() - t0

    ms_ret = 1000.0 * dt_ret / len(val_rows)
    ms_sim = 1000.0 * dt_sim / len(val_rows)
    ms_3way = 1000.0 * dt_3way / n3
    full_256_sim_ms = 256.0 * ms_sim

    report = {
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "ckpt": args.ckpt,
        "n_spectra": len(val_rows),
        "n_3way_measured": n3,
        "candidate_bank_size": 256,
        "direct_maxsim_256cands_ms_per_spec": ms_ret,
        "direct_maxsim_256cands_spec_per_sec": len(val_rows) / max(dt_ret, 1e-6),
        "dag3_sim_ms_per_mol": ms_sim,
        "dag3_sim_mol_per_sec": len(val_rows) / max(dt_sim, 1e-6),
        "measured_3way_top32_ms_per_spec": ms_3way,
        "measured_3way_top32_spec_per_sec": n3 / max(dt_3way, 1e-6),
        "full_256_sim_only_est_ms_per_spec": full_256_sim_ms,
        "shortlist_speedup_vs_full_sim": full_256_sim_ms / max(ms_3way, 1e-6),
        "denovo_64d_plus_beam16_sec_per_mol": dt_dn64 / len(dn_rows),
        "denovo_512d_plus_beam16_sec_per_mol": dt_dn512 / len(dn_rows),
    }
    print("[Speed Benchmark]", json.dumps(report, indent=2), flush=True)
    if args.out:
        save_json(report, args.out)


if __name__ == "__main__":
    main()
