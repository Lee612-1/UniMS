"""Strictly Audited Zero-Shot External MS/MS Benchmark Evaluator (MSnLib / MassBank TSV).

Fail-closed InChIKey-14 overlap filtering against:
  1. MassSpecGym v1.5 (train + val + test)
  2. ALL unlabeled pretraining TSVs (`mols_2.5M_datasafe.tsv`, `coconut_datasafe_tani070.tsv`)
  3. ALL 5.68M self-bootstrapped synthetic shards (`synth_v3_*.pt`)

Evaluates ONE unified UniMS checkpoint zero-shot (zero fine-tuning on external library!) on:
  - Exact-Mass Forward Simulation (Cosine, Normalized JS, no-Precursor Cosine + 95% IK14 cluster CIs)
  - Molecule-Level Known-Formula De Novo (Top-1, Top-10, RawHit, Tanimoto, MCES + 95% CIs, 1_ar_logp vs 5_full_unified_5signal)
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import torch

from unims_v2.chem import inchikey14, mol_formula, mol_from_smiles, normalize_formula
from unims_v2.constants import DEFAULT_DATA_ROOT, DEFAULT_WORKSPACE
from unims_v2.data.manifests import load_massspecgym_tsv, save_json
from unims_v2.models.ar_decoder import compute_vocab_paren_tables
from unims_v2.models.unims import load_unims2_checkpoint
from unims_v2.scripts.eval_ar_multiband import _fit_train_active_bit_rule, _rank_and_eval, generate_and_score_panel
from unims_v2.scripts.eval_nplib1 import (
    _is_valid_ik14,
    _load_corpus_iks_strict,
    _load_synth_shard_iks_strict,
    evaluate_nplib1_simulation,
)
from unims_v2.tokenizer import SafeBPETokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--tsv", type=str, required=True, help="External MS/MS TSV (e.g. pairs_msnlib.tsv or pairs_massbank.tsv)")
    ap.add_argument("--bench-name", type=str, default="external_zero_shot")
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--max-sim-spectra", type=int, default=2000)
    ap.add_argument("--max-denovo-mols", type=int, default=250)
    ap.add_argument("--draws", type=int, default=512)
    ap.add_argument("--denovo-weights", type=str, default="1.5,1.0,1.0,0.4,1.0")
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ws = Path(args.workspace)
    data_root = Path(args.data_root)

    model, ck = load_unims2_checkpoint(args.ckpt, device)
    tok = SafeBPETokenizer.load(ws / "data_cache/smiles_bpe_2048.json")

    # Fail-closed overlap audit against ALL MassSpecGym folds + ALL pretraining TSVs + ALL synth shards
    msg_rows = load_massspecgym_tsv(data_root / "msgym/MassSpecGym1.5.tsv")
    msg_train_rows = [r for r in msg_rows if r["fold"].strip() == "train"]
    msg_all_iks: Set[str] = set()
    for r in msg_rows:
        ik = (r.get("inchikey") or "").strip()[:14]
        if not _is_valid_ik14(ik):
            ik = inchikey14(r["smiles"].strip()) or ""
        if _is_valid_ik14(ik):
            msg_all_iks.add(ik)

    tsv_iks = _load_corpus_iks_strict(ws / "data_cache/mols_2.5M_datasafe.tsv") | _load_corpus_iks_strict(
        ws / "data_cache/coconut_datasafe_tani070.tsv"
    )
    shard_iks = _load_synth_shard_iks_strict([
        ws / "data_cache/synth_v3_2.5m_shard0.pt",
        ws / "data_cache/synth_v3_2.5m_shard1.pt",
        ws / "data_cache/synth_v3_2.5m_shard2.pt",
        ws / "data_cache/synth_v3_coconut_full.pt",
    ])
    all_seen_iks = msg_all_iks | tsv_iks | shard_iks

    strict_rows: List[Dict[str, str]] = []
    uniq_rows: List[Dict[str, str]] = []
    seen_ext_ik: Set[str] = set()
    total_rows = 0
    with open(args.tsv, "r", newline="") as f:
        for i, r in enumerate(csv.DictReader(f, delimiter="\t")):
            total_rows += 1
            ad = (r.get("adduct") or "").strip()
            if ad != "[M+H]+":
                continue
            smi = (r.get("smiles") or "").strip()
            m = mol_from_smiles(smi)
            if m is None or m.GetNumAtoms() < 4:
                continue
            ik = inchikey14(m)
            if not ik or not _is_valid_ik14(ik) or ik in all_seen_iks:
                continue
            if not (r.get("mzs") and r.get("intensities") and r.get("precursor_mz")):
                continue
            try:
                prec_val = float(str(r["precursor_mz"]).strip())
                if not np.isfinite(prec_val) or prec_val <= 0.0:
                    continue
            except (TypeError, ValueError):
                continue
            ce_clean = str(r.get("collision_energy") or "").strip()
            if ce_clean.upper() in ("NA", "NAN", "NONE", "NULL"):
                ce_clean = ""
            row_norm = {
                "identifier": f"{args.bench_name}_{i}",
                "smiles": smi,
                "formula": normalize_formula(r.get("formula")) or mol_formula(m),
                "inchikey": ik,
                "precursor_mz": str(prec_val),
                "adduct": ad,
                "instrument_type": str(r.get("instrument") or r.get("instrument_type") or ""),
                "collision_energy": ce_clean,
                "mzs": str(r["mzs"]),
                "intensities": str(r["intensities"]),
            }
            strict_rows.append(row_norm)
            if ik not in seen_ext_ik:
                seen_ext_ik.add(ik)
                uniq_rows.append(row_norm)

    # Deterministic molecule-sorted subset if capped
    uniq_rows.sort(key=lambda x: x["inchikey"])
    sim_eval_rows = strict_rows[:args.max_sim_spectra] if args.max_sim_spectra > 0 else strict_rows
    dn_eval_rows = uniq_rows[:args.max_denovo_mols] if args.max_denovo_mols > 0 else uniq_rows

    print(
        f"[{args.bench_name}] Total={total_rows:,} | STRICTLY UNSEEN [M+H]+={len(strict_rows):,} specs across "
        f"{len(uniq_rows):,} unique IK14s (eval sim={len(sim_eval_rows):,}, denovo={len(dn_eval_rows):,})",
        flush=True,
    )

    t0 = time.perf_counter()
    sim_res = evaluate_nplib1_simulation(model, sim_eval_rows, device)
    print(
        f"[{args.bench_name} Sim] ({sim_res['n_spectra']} specs) Cos={sim_res['cosine']:.4f} "
        f"JS={sim_res['js_similarity']:.4f} noPrec={sim_res['cosine_no_precursor']:.4f}",
        flush=True,
    )

    bit_a, bit_b = _fit_train_active_bit_rule(msg_train_rows)
    v_atoms = torch.from_numpy(tok.compute_vocab_heavy_atom_table()).to(device)
    pd_np, pm_np = compute_vocab_paren_tables(tok)
    p_delta = torch.from_numpy(pd_np).to(device)
    p_min = torch.from_numpy(pm_np).to(device)
    w5 = tuple(float(x.strip()) for x in args.denovo_weights.split(",") if x.strip())

    panel = generate_and_score_panel(
        model, tok, dn_eval_rows, device, v_atoms, p_delta, p_min, bit_a, bit_b,
        total_draws=args.draws, known_formula=True, temperature=args.temperature, base_seed=args.seed,
    )
    dn_res = {}
    for name, w in (("1_ar_logp_only", (0.0, 0.0, 0.0, 0.0, 1.0)), ("5_full_unified_5signal", w5)):
        ev = _rank_and_eval(panel, w, compute_mces_flag=True, with_ci=(name == "5_full_unified_5signal"))
        dn_res[name] = {"weights": list(w), "metrics": ev}
        print(
            f"  [{args.bench_name} DeNovo | {name:24s}] ({len(dn_eval_rows)} mols) "
            f"Top1={100*ev['top1_acc']:.2f}% Top10={100*ev['top10_acc']:.2f}% RawHit={100*ev['raw_hit_any']:.2f}% "
            f"Tani={ev['top1_tanimoto']:.4f} MCES={ev['top1_mces']:.2f} "
            f"Valid={100*ev['raw_validity']:.1f}% Form={100*ev['raw_formula_match']:.1f}%",
            flush=True,
        )

    report = {
        "bench_name": args.bench_name,
        "tsv": args.tsv,
        "ckpt": args.ckpt,
        "strictly_unseen_total_spectra": len(strict_rows),
        "strictly_unseen_total_unique_ik14": len(uniq_rows),
        "simulation": sim_res,
        "denovo_unique_mols": len(dn_eval_rows),
        "denovo": dn_res,
        "elapsed_sec": time.perf_counter() - t0,
    }
    if args.out:
        save_json(report, args.out)
        print(f"Saved {args.bench_name} zero-shot audit report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
