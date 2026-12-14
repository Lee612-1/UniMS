"""Strictly Data-Safe COCONUT Natural-Product Auditor (MassSpecGym v1.5 Rules).

Filters a COCONUT natural-product TSV (`data/corpus/coconut.tsv`, 730k natural products)
against ALL 6,185 MassSpecGym val+test molecules by:
  1. Recomputing 14-char InChIKey from decoded RDKit Mol and rejecting any holdout overlap.
  2. Computing exact max 2048-bit ECFP4 Tanimoto similarity against ALL unique val+test molecules
     via RDKit C++ `BulkTanimotoSimilarity` and rejecting any molecule with max_tani >= 0.70!
  3. Deduplicating by 14-char InChIKey and writing `data_cache/coconut_datasafe_tani070.tsv`
     plus a full provenance & SHA256 audit JSON (`coconut_datasafe_tani070.audit.json`).
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import List, Optional, Set, Tuple

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

from unims_v2.chem import inchikey14, mol_formula, mol_from_smiles, safe_decode_to_mol
from unims_v2.constants import DEFAULT_DATA_ROOT, DEFAULT_WORKSPACE
from unims_v2.data.manifests import assert_zero_leakage, load_massspecgym_tsv, save_json, sha256_file

_HOLDOUT_IKS: Set[str] = set()
_HOLDOUT_FPS: List[object] = []
_TANI_THR: float = 0.70


def _init_worker(holdout_iks: Set[str], holdout_smis: List[str], tani_thr: float) -> None:
    global _HOLDOUT_IKS, _HOLDOUT_FPS, _TANI_THR
    _HOLDOUT_IKS = holdout_iks
    _TANI_THR = tani_thr
    fps = []
    for s in holdout_smis:
        m = mol_from_smiles(s)
        if m is not None and m.GetNumAtoms() > 0:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048))
    _HOLDOUT_FPS = fps


def _audit_chunk(rows: List[Tuple[str, str]]) -> Tuple[List[Tuple[str, str, str]], dict]:
    kept: List[Tuple[str, str, str]] = []
    stats = {"invalid": 0, "exact_ik_leak": 0, "tani_leak": 0, "ok": 0}
    for safe_s, _ in rows:
        mol = safe_decode_to_mol(safe_s)
        if mol is None or mol.GetNumAtoms() < 3 or mol.GetNumAtoms() > 96:
            stats["invalid"] += 1
            continue
        ik = inchikey14(mol)
        if ik is None:
            stats["invalid"] += 1
            continue
        if ik in _HOLDOUT_IKS:
            stats["exact_ik_leak"] += 1
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        sims = DataStructs.BulkTanimotoSimilarity(fp, _HOLDOUT_FPS)
        if sims and max(sims) >= _TANI_THR:
            stats["tani_leak"] += 1
            continue
        kept.append((safe_s, ik, mol_formula(mol)))
        stats["ok"] += 1
    return kept, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--tani-thr", type=float, default=0.70)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    t0 = time.perf_counter()
    data_root = Path(args.data_root)
    cache_dir = Path(args.workspace) / "data_cache"
    holdout_iks = set((cache_dir / "holdout_inchikey14.txt").read_text().splitlines())

    # Collect unique val+test SMILES strictly for similarity exclusion (NEVER training!)
    msg_rows = load_massspecgym_tsv(data_root / "msgym" / "MassSpecGym1.5.tsv")
    holdout_smis_by_ik = {}
    for r in msg_rows:
        if r["fold"].strip() in ("val", "test"):
            smi = r["smiles"].strip()
            ik = inchikey14(smi)
            if ik and ik not in holdout_smis_by_ik:
                holdout_smis_by_ik[ik] = smi
    holdout_smis = list(holdout_smis_by_ik.values())
    print(f"[COCONUT Audit] Loaded {len(holdout_iks)} holdout IKs and {len(holdout_smis)} unique val+test FPs (tani<{args.tani_thr}).", flush=True)

    src_path = data_root / "corpus" / "coconut.tsv"
    raw_rows: List[Tuple[str, str]] = []
    with open(src_path, "r", encoding="utf-8") as f:
        rdr = csv.DictReader(f, delimiter="\t")
        for r in rdr:
            s = (r.get("safe") or "").strip()
            if s:
                raw_rows.append((s, (r.get("formula") or "").strip()))
    print(f"[COCONUT Audit] Auditing {len(raw_rows):,} rows across {args.workers} workers...", flush=True)

    chunk_size = 2000
    chunks = [raw_rows[i : i + chunk_size] for i in range(0, len(raw_rows), chunk_size)]
    tot_stats = {"invalid": 0, "exact_ik_leak": 0, "tani_leak": 0, "duplicate_ik": 0, "ok": 0}
    seen_iks: Set[str] = set()
    final_rows: List[Tuple[str, str, str]] = []

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers, initializer=_init_worker, initargs=(holdout_iks, holdout_smis, args.tani_thr)) as pool:
        for idx, (kept, st) in enumerate(pool.imap(_audit_chunk, chunks)):
            for k in ("invalid", "exact_ik_leak", "tani_leak"):
                tot_stats[k] += st[k]
            for safe_s, ik, fm in kept:
                if ik in seen_iks:
                    tot_stats["duplicate_ik"] += 1
                    continue
                seen_iks.add(ik)
                final_rows.append((safe_s, ik, fm))
                tot_stats["ok"] += 1
            if (idx + 1) % 50 == 0 or (idx + 1) == len(chunks):
                print(
                    f"  [COCONUT Audit] chunk {idx+1}/{len(chunks)} ({time.perf_counter()-t0:.1f}s) | "
                    f"ok={tot_stats['ok']:,} exact_leak={tot_stats['exact_ik_leak']:,} tani_leak={tot_stats['tani_leak']:,} dup={tot_stats['duplicate_ik']:,}",
                    flush=True,
                )

    assert_zero_leakage(seen_iks, holdout_iks, context="coconut_datasafe_tani070")

    out_tsv = cache_dir / "coconut_datasafe_tani070.tsv"
    tmp_tsv = out_tsv.with_suffix(".tsv.tmp")
    with open(tmp_tsv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["safe", "inchikey14", "formula"])
        w.writerows(final_rows)
    tmp_tsv.replace(out_tsv)

    audit = {
        "source": str(src_path),
        "n_input_rows": len(raw_rows),
        "n_holdout_iks": len(holdout_iks),
        "n_holdout_fps": len(holdout_smis),
        "tani_threshold": args.tani_thr,
        "counts": tot_stats,
        "output_tsv": str(out_tsv),
        "output_sha256": sha256_file(out_tsv),
        "elapsed_sec": time.perf_counter() - t0,
    }
    save_json(audit, cache_dir / "coconut_datasafe_tani070.audit.json")
    print(f"[COCONUT Audit] DONE -> {out_tsv} ({tot_stats['ok']:,} strictly clean natural products!)\n{json.dumps(audit, indent=2)}")


if __name__ == "__main__":
    main()
