"""Phase 0 asset builder:
1. Strict zero-leakage holdout sets (val + test InChIKey14) & element coverage audit.
2. Molecule-disjoint validation panels (`val_debug_500` & `val_confirm_3k`).
3. Audited data-safe 2.5M molecule corpus (excluding ALL val+test InChIKey14) + MassSpecGym train SAFE encoding.
4. Clean train/data-safe-only BPE SAFE tokenizer (`vocab=2048`) with roundtrip, 0-UNK, and compression stats.
5. Exact-mass Fragment-Support Oracle on `val_debug_500` & `val_confirm_3k` (max_cuts=2 vs max_cuts=3,
   WITH and WITHOUT precursor peak, stratified by SSSR ring count + extraction latency).
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from unims_v2.chem import inchikey14, mol_formula, mol_from_smiles, safe_decode_to_mol, safe_encode_robust
from unims_v2.constants import DEFAULT_DATA_ROOT, DEFAULT_WORKSPACE
from unims_v2.data.manifests import (
    assert_zero_leakage,
    build_molecule_disjoint_val_panels,
    check_element_coverage,
    extract_fold_inchikeys,
    load_massspecgym_tsv,
    save_json,
    sha256_file,
)
from unims_v2.fragments import extract_fragments, fragment_oracle_cosine
from unims_v2.spectra import parse_peak_csv
from unims_v2.tokenizer import SafeBPETokenizer

_WORKER_HOLDOUT: Set[str] = set()


def _init_mol_worker(holdout: Set[str]) -> None:
    global _WORKER_HOLDOUT
    _WORKER_HOLDOUT = holdout


def _audit_safe_line(args: Tuple[str, str]) -> Tuple[str, Optional[str], Optional[str], Optional[str]]:
    """Verify a pre-encoded SAFE string from msgym25.tsv against holdout InChIKeys."""
    safe_str, formula = args
    mol = safe_decode_to_mol(safe_str)
    if mol is None:
        return ("invalid", None, None, None)
    ik = inchikey14(mol)
    if ik is None:
        return ("empty_ik", None, None, None)
    if ik in _WORKER_HOLDOUT:
        return ("holdout_leak", None, None, None)
    f_recomp = mol_formula(mol) or formula
    return ("ok", safe_str, ik, f_recomp)


def _encode_smiles_worker(smi: str) -> Tuple[str, Optional[str], Optional[str]]:
    s = safe_encode_robust(smi)
    if s is None:
        return ("fail", smi, None)
    return ("ok", smi, s)


def _oracle_mol_worker(smi: str) -> Tuple[str, Optional[Dict[str, object]]]:
    mol = mol_from_smiles(smi)
    if mol is None:
        return smi, None
    t0 = time.perf_counter()
    f2 = extract_fragments(mol, max_cuts=2, max_fragments=192)
    t2 = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    f3 = extract_fragments(mol, max_cuts=3, max_fragments=256)
    t3 = (time.perf_counter() - t0) * 1000.0
    return smi, {"f2": f2, "f3": f3, "ms_c2": t2, "ms_c3": t3}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--vocab-size", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max-25m-audit", type=int, default=0, help="0 = full 2.5M audit")
    ap.add_argument("--resume", action="store_true", help="Reuse already audited 2.5M/tokenizer/SAFE caches")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    ws = Path(args.workspace)
    cache = ws / "data_cache"
    cache.mkdir(parents=True, exist_ok=True)

    msg_tsv = data_root / "msgym" / "MassSpecGym1.5.tsv"
    print(f"[Phase 0] Loading {msg_tsv} ...")
    rows = load_massspecgym_tsv(msg_tsv)
    by_fold: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_fold[r["fold"].strip()].append(r)
    print({k: len(v) for k, v in by_fold.items()})

    # 1. Strict holdout sets & element coverage
    fold_iks = extract_fold_inchikeys(rows)
    train_iks = fold_iks.get("train", set())
    val_iks = fold_iks.get("val", set())
    test_iks = fold_iks.get("test", set())
    holdout_iks = val_iks | test_iks
    assert train_iks.isdisjoint(val_iks), "Train/val InChIKey overlap in official TSV!"
    assert train_iks.isdisjoint(test_iks), "Train/test InChIKey overlap in official TSV!"

    elem_cov_train = check_element_coverage(by_fold["train"])
    elem_cov_val = check_element_coverage(by_fold["val"])
    print(f"[Phase 0] Unique IKs: train={len(train_iks)}, val={len(val_iks)}, test={len(test_iks)}")
    print(f"[Phase 0] Element coverage: train={elem_cov_train}, val={elem_cov_val}")

    with open(cache / "holdout_inchikey14.txt", "w") as f:
        for ik in sorted(holdout_iks):
            f.write(ik + "\n")

    # 2. Molecule-disjoint val panels
    panels_path = cache / "val_panels.json"
    if args.resume and panels_path.exists():
        panels = json.loads(panels_path.read_text())
    else:
        panels = build_molecule_disjoint_val_panels(by_fold["val"], debug_target_queries=500, confirm_target_queries=3000)
        save_json(panels, panels_path)
    print(
        f"[Phase 0] Val panels: debug={len(panels['val_debug_500'])} ({panels['val_debug_n_mols']} mols), "
        f"confirm={len(panels['val_confirm_3k'])} ({panels['val_confirm_n_mols']} mols)"
    )

    # 3. Encode unique MassSpecGym train & val SMILES to SAFE (strict roundtrip verified!)
    unique_train_smiles = sorted({r["smiles"].strip() for r in by_fold["train"]})
    unique_val_smiles = sorted({r["smiles"].strip() for r in by_fold["val"]})
    if args.resume and (cache / "msg_train_smiles_to_safe.json").exists() and (cache / "msg_val_smiles_to_safe.json").exists():
        train_safe_map = json.loads((cache / "msg_train_smiles_to_safe.json").read_text())
        val_safe_map = json.loads((cache / "msg_val_smiles_to_safe.json").read_text())
    else:
        print(f"[Phase 0] SAFE-encoding {len(unique_train_smiles)} train + {len(unique_val_smiles)} val unique SMILES...")
        with mp.Pool(processes=args.workers) as pool:
            train_enc = pool.map(_encode_smiles_worker, unique_train_smiles, chunksize=64)
            val_enc = pool.map(_encode_smiles_worker, unique_val_smiles, chunksize=64)
        train_safe_map = {smi: s for st, smi, s in train_enc if st == "ok" and s}
        val_safe_map = {smi: s for st, smi, s in val_enc if st == "ok" and s}
        save_json(train_safe_map, cache / "msg_train_smiles_to_safe.json")
        save_json(val_safe_map, cache / "msg_val_smiles_to_safe.json")
    print(
        f"[Phase 0] SAFE encode success: train={len(train_safe_map)}/{len(unique_train_smiles)}, "
        f"val={len(val_safe_map)}/{len(unique_val_smiles)}"
    )

    # 4. Audit 2.5M data-safe molecules (corpus/msgym25.tsv) strictly against val+test holdout_iks!
    msg25_path = data_root / "corpus" / "msgym25.tsv"
    audited_out = cache / "mols_2.5M_datasafe.tsv"
    counts = defaultdict(int)
    accepted_safes_for_tok: List[str] = list(train_safe_map.values())
    if args.resume and audited_out.exists() and audited_out.stat().st_size > 200_000_000:
        print(f"[Phase 0] Reusing audited {audited_out} (verifying 0 holdout leaks across ALL rows)...")
        with open(audited_out, "r", encoding="utf-8") as fin:
            reader = csv.DictReader(fin, delimiter="\t")
            for r in reader:
                if r["inchikey14"] in holdout_iks:
                    raise ValueError(f"Holdout leak found in {audited_out}: {r['inchikey14']}")
                counts["ok"] += 1
        print(f"[Phase 0] Verified {counts['ok']:,} rows in {audited_out} with 0 holdout leaks!")
    else:
        print(f"[Phase 0] Auditing {msg25_path} against {len(holdout_iks)} val+test holdout InChIKeys...")
        raw_items: List[Tuple[str, str]] = []
        with open(msg25_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for idx, r in enumerate(reader):
                if args.max_25m_audit > 0 and idx >= args.max_25m_audit:
                    break
                raw_items.append((r["safe"], r.get("formula", "")))

        t0 = time.perf_counter()
        with mp.Pool(processes=args.workers, initializer=_init_mol_worker, initargs=(holdout_iks,)) as pool, \
             open(audited_out, "w", encoding="utf-8", newline="") as fout:
            writer = csv.writer(fout, delimiter="\t")
            writer.writerow(["safe", "inchikey14", "formula"])
            for st, safe_str, ik, formula in pool.imap(_audit_safe_line, raw_items, chunksize=2048):
                counts[st] += 1
                if st == "ok":
                    writer.writerow([safe_str, ik, formula])
                    if len(accepted_safes_for_tok) < 500_000:
                        accepted_safes_for_tok.append(safe_str)
        print(f"[Phase 0] 2.5M audit done in {time.perf_counter() - t0:.1f}s: {dict(counts)}")

    # 5. Train or load clean train/data-safe-only BPE SAFE tokenizer
    tok_path = cache / f"safe_bpe_{args.vocab_size}.json"
    if args.resume and tok_path.exists():
        tok = SafeBPETokenizer.load(tok_path)
    else:
        print(f"[Phase 0] Training BPE SAFE tokenizer (vocab={args.vocab_size}) on {len(accepted_safes_for_tok)} data-safe SAFEs...")
        tok = SafeBPETokenizer.train_from_iterator(accepted_safes_for_tok, vocab_size=args.vocab_size)
        tok.save(tok_path)

    # Evaluate tokenizer on ALL unique val SAFEs (roundtrip, UNK, length, tokens/atom)
    val_lens = []
    val_tok_per_atom = []
    unk_count = 0
    rt_ok = 0
    for smi, s in val_safe_map.items():
        ids = tok.encode(s)
        if tok.unk_id in ids:
            unk_count += 1
        dec = tok.decode(ids)
        if dec == s:
            rt_ok += 1
        mol = mol_from_smiles(smi)
        val_lens.append(len(ids))
        if mol and mol.GetNumAtoms() > 0:
            val_tok_per_atom.append(len(ids) / mol.GetNumAtoms())

    tok_stats = {
        "vocab_size": tok.vocab_size,
        "val_n_mols": len(val_safe_map),
        "val_unk_mols": unk_count,
        "val_exact_roundtrip": rt_ok,
        "val_roundtrip_rate": float(rt_ok / max(len(val_safe_map), 1)),
        "val_len_mean": float(np.mean(val_lens)),
        "val_len_p50": float(np.median(val_lens)),
        "val_len_p95": float(np.percentile(val_lens, 95)),
        "val_len_max": int(np.max(val_lens)),
        "val_tok_per_atom_mean": float(np.mean(val_tok_per_atom)),
        "val_tok_per_atom_p50": float(np.median(val_tok_per_atom)),
    }
    print(f"[Phase 0] Tokenizer val stats: {json.dumps(tok_stats, indent=2)}")

    # 6. Deduplicated Fast Fragment-Support Oracle on val_confirm_3k simulation subset
    confirm_set = set(panels["val_confirm_3k"])
    confirm_sim_rows = [
        r for r in by_fold["val"]
        if r["identifier"].strip() in confirm_set and str(r.get("simulation_challenge", "")).lower() == "true"
    ]
    uniq_oracle_smis = sorted({r["smiles"].strip() for r in confirm_sim_rows})
    print(
        f"[Phase 0] Running Fast Fragment-Support Oracle on {len(confirm_sim_rows)} queries "
        f"({len(uniq_oracle_smis)} unique molecules)..."
    )
    t0 = time.perf_counter()
    mol_frags = {}
    for smi in uniq_oracle_smis:
        k, v = _oracle_mol_worker(smi)
        mol_frags[k] = v

    ok_res = []
    for row in confirm_sim_rows:
        smi = row["smiles"].strip()
        mf = mol_frags.get(smi)
        if mf is None:
            continue
        mzs, ints = parse_peak_csv(row["mzs"], row["intensities"])
        prec_mz = float(row["precursor_mz"])
        adduct = row.get("adduct", "[M+H]+")
        f2, f3 = mf["f2"], mf["f3"]
        o2_keep = fragment_oracle_cosine(f2, mzs, ints, prec_mz, adduct=adduct, remove_precursor=False)
        o2_no = fragment_oracle_cosine(f2, mzs, ints, prec_mz, adduct=adduct, remove_precursor=True)
        o3_keep = fragment_oracle_cosine(f3, mzs, ints, prec_mz, adduct=adduct, remove_precursor=False)
        o3_no = fragment_oracle_cosine(f3, mzs, ints, prec_mz, adduct=adduct, remove_precursor=True)
        ok_res.append(
            {
                "ok": True,
                "id": row["identifier"],
                "n_atoms": f2.n_atoms,
                "n_rings": f2.n_rings,
                "n_frags_c2": int(len(f2.base_masses)),
                "n_frags_c3": int(len(f3.base_masses)),
                "ms_c2": mf["ms_c2"],
                "ms_c3": mf["ms_c3"],
                "c2_keep": o2_keep["oracle_cosine"],
                "c2_noprec": o2_no["oracle_cosine"],
                "c3_keep": o3_keep["oracle_cosine"],
                "c3_noprec": o3_no["oracle_cosine"],
                "c2_cov_noprec": o2_no["intensity_coverage"],
                "c3_cov_noprec": o3_no["intensity_coverage"],
                "n_ref_bins_noprec": o2_no["n_ref_bins"],
            }
        )
    dt_oracle = time.perf_counter() - t0

    def _agg(subset: List[Dict[str, object]]) -> Dict[str, float]:
        if not subset:
            return {"n": 0}
        return {
            "n": len(subset),
            "c2_keep_mean": float(np.mean([x["c2_keep"] for x in subset])),
            "c2_noprec_mean": float(np.mean([x["c2_noprec"] for x in subset])),
            "c3_keep_mean": float(np.mean([x["c3_keep"] for x in subset])),
            "c3_noprec_mean": float(np.mean([x["c3_noprec"] for x in subset])),
            "c2_cov_noprec_mean": float(np.mean([x["c2_cov_noprec"] for x in subset])),
            "c3_cov_noprec_mean": float(np.mean([x["c3_cov_noprec"] for x in subset])),
            "n_frags_c2_mean": float(np.mean([x["n_frags_c2"] for x in subset])),
            "n_frags_c3_mean": float(np.mean([x["n_frags_c3"] for x in subset])),
            "ms_c2_p50": float(np.median([x["ms_c2"] for x in subset])),
            "ms_c2_p95": float(np.percentile([x["ms_c2"] for x in subset], 95)),
            "ms_c3_p50": float(np.median([x["ms_c3"] for x in subset])),
            "ms_c3_p95": float(np.percentile([x["ms_c3"] for x in subset], 95)),
        }

    ring_buckets = {
        "rings_0": [x for x in ok_res if x["n_rings"] == 0],
        "rings_1_2": [x for x in ok_res if 1 <= x["n_rings"] <= 2],
        "rings_3_4": [x for x in ok_res if 3 <= x["n_rings"] <= 4],
        "rings_5plus": [x for x in ok_res if x["n_rings"] >= 5],
    }
    oracle_summary = {
        "elapsed_sec": dt_oracle,
        "overall": _agg(ok_res),
        "by_rings": {k: _agg(v) for k, v in ring_buckets.items()},
    }
    print(f"[Phase 0] Fragment Oracle Summary ({dt_oracle:.1f}s):\n{json.dumps(oracle_summary, indent=2)}")

    manifest = {
        "massspecgym_tsv": str(msg_tsv),
        "massspecgym_sha256": sha256_file(msg_tsv),
        "fold_counts": {k: len(v) for k, v in by_fold.items()},
        "unique_inchikey14": {"train": len(train_iks), "val": len(val_iks), "test": len(test_iks)},
        "element_coverage": {"train": elem_cov_train, "val": elem_cov_val},
        "safe_encode_success": {
            "train_ok": len(train_safe_map),
            "train_total": len(unique_train_smiles),
            "val_ok": len(val_safe_map),
            "val_total": len(unique_val_smiles),
        },
        "mols_2.5M_audit": {
            "source": str(msg25_path),
            "output": str(audited_out),
            "counts": dict(counts),
            "output_sha256": sha256_file(audited_out),
        },
        "tokenizer": {"path": str(tok_path), "stats": tok_stats},
        "fragment_oracle": oracle_summary,
    }
    save_json(manifest, cache / "phase0_manifest.json")
    print(f"[Phase 0] Saved complete manifest -> {cache / 'phase0_manifest.json'}")


if __name__ == "__main__":
    main()
