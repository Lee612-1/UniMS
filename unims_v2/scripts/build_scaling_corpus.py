"""Build strictly zero-leakage 20M-molecule Canonical 2D SMILES corpus for UniMS 3.0 Scaling.

Strictly filters out 100% of holdout InChIKey14s from:
  - MassSpecGym v1.5 `val` + `test` (`holdout_inchikey14.txt`)
  - NPLIB1 test set (if present)
  - External zero-shot benchmark TSVs (`pairs_msnlib.tsv`, `pairs_massbank.tsv`)

Priority order (deduplicated by InChIKey14, maximizing natural-product & MassSpecGym scaffold diversity):
  1. `msgym4M.tsv` (3.92M MCES-disjoint MassSpecGym molecules)
  2. `coconut.tsv` (731k natural products)
  3. `lotus.tsv`   (275k natural products)
  4. `npatlas.tsv` (36k microbial natural products)
  5. `msgym50.tsv` (up to remaining target budget, e.g. ~15M molecules)

Outputs canonical stereo-free 2D SMILES (`smiles\tinchikey14\tformula\tsource`) so Stage 1 AR
DataLoader reads canonical SMILES directly with zero on-the-fly SAFE conversion overhead, plus
a complete `.audit.json` verifying 0 holdout overlap!
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from rdkit import Chem, RDLogger

from unims_v2.chem import inchikey14, mol_formula, mol_from_smiles
from unims_v2.constants import DEFAULT_DATA_ROOT, DEFAULT_WORKSPACE
from unims_v2.data.manifests import assert_zero_leakage, save_json

RDLogger.DisableLog("rdApp.*")

_HOLDOUT_IKS: Set[str] = set()


def _init_worker(holdout_list: List[str]) -> None:
    global _HOLDOUT_IKS
    RDLogger.DisableLog("rdApp.*")
    _HOLDOUT_IKS = set(holdout_list)


def _process_chunk(chunk: List[Tuple[str, str]]) -> List[Tuple[str, str, str, str]]:
    """Parse SAFE/SMILES chunk -> `(canon_smiles, ik14, formula, source)` strictly excluding holdouts."""
    out: List[Tuple[str, str, str, str]] = []
    hold = _HOLDOUT_IKS
    for raw_s, src in chunk:
        m = mol_from_smiles(raw_s)
        if m is None:
            continue
        nh = m.GetNumHeavyAtoms()
        if nh < 4 or nh > 96:
            continue
        # Reject disconnected salts/mixtures (keep single connected molecules matching MS/MS precursors)
        if len(Chem.GetMolFrags(m)) > 1:
            continue
        ik = inchikey14(m)
        if not ik or ik in hold:
            continue
        csmi = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        if len(csmi) > 220:
            continue
        fm = mol_formula(m)
        if not fm:
            continue
        out.append((csmi, ik, fm, src))
    return out


def _collect_all_holdout_iks(ws: Path, data_root: Path) -> Tuple[Set[str], Dict[str, int]]:
    """Build union blocklist of MassSpecGym val/test + NPLIB1 + MSnLib + MassBank IK14s."""
    hold: Set[str] = set()
    counts: Dict[str, int] = {}

    # 1. MassSpecGym val + test
    p_msg = ws / "data_cache/holdout_inchikey14.txt"
    msg_iks = {x.strip() for x in p_msg.read_text().splitlines() if x.strip()}
    hold.update(msg_iks)
    counts["massspecgym_val_test"] = len(msg_iks)

    # 2. NPLIB1 test (parquet or tsv if cached locally)
    nplib_dir = ws / "data_cache/nplib1"
    nplib_iks: Set[str] = set()
    if nplib_dir.exists():
        for fn in list(nplib_dir.glob("*.parquet")):
            import pandas as pd
            df = pd.read_parquet(fn)
            for col in ("smiles", "SMILES", "canonical_smiles"):
                if col in df.columns:
                    for s in df[col].dropna().astype(str):
                        m = mol_from_smiles(s.strip())
                        if m is not None:
                            ik = inchikey14(m)
                            if ik:
                                nplib_iks.add(ik)
                    break
        for fn in list(nplib_dir.glob("*.tsv")):
            with open(fn, "r", encoding="utf-8", errors="ignore") as f:
                rdr = csv.DictReader(f, delimiter="\t")
                for row in rdr:
                    s = (row.get("smiles") or "").strip()
                    if s:
                        m = mol_from_smiles(s)
                        if m is not None:
                            ik = inchikey14(m)
                            if ik:
                                nplib_iks.add(ik)
    hold.update(nplib_iks)
    counts["nplib1"] = len(nplib_iks)

    # 3. External zero-shot benchmark TSVs (MSnLib & MassBank) — REQUIRED for zero-leakage guarantee!
    for name in ("pairs_msnlib.tsv", "pairs_massbank.tsv"):
        p = data_root / "corpus" / name
        if not p.exists():
            raise FileNotFoundError(f"Required external benchmark holdout file missing: {p}")
        ext_iks: Set[str] = set()
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            rdr = csv.DictReader(f, delimiter="\t")
            for row in rdr:
                # Block BOTH supplied key AND RDKit SMILES-derived key (matching eval_external_tsv.py!)
                ik_raw = (row.get("inchikey14") or row.get("inchikey") or "").strip()[:14]
                if len(ik_raw) == 14:
                    ext_iks.add(ik_raw)
                s = (row.get("smiles") or "").strip()
                if s:
                    m = mol_from_smiles(s)
                    if m is not None:
                        ik = inchikey14(m)
                        if ik:
                            ext_iks.add(ik)
        if not ext_iks:
            raise RuntimeError(f"External holdout file {p} yielded 0 valid IK14 keys!")
        hold.update(ext_iks)
        counts[name] = len(ext_iks)

    counts["union_total"] = len(hold)
    return hold, counts


def _iter_source_chunks(path: Path, src_name: str, chunk_size: int = 8000, max_rows: Optional[int] = None):
    buf: List[Tuple[str, str]] = []
    n_read = 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        hdr = f.readline().rstrip("\n").split("\t")
        s_col = hdr.index("smiles") if "smiles" in hdr else hdr.index("safe")
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= s_col:
                continue
            s = parts[s_col].strip()
            if not s:
                continue
            buf.append((s, src_name))
            n_read += 1
            if len(buf) >= chunk_size:
                yield buf
                buf = []
            if max_rows is not None and n_read >= max_rows:
                break
    if buf:
        yield buf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--target-mols", type=int, default=20_000_000)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ws = Path(args.workspace)
    dr = Path(args.data_root)
    out_path = Path(args.out) if args.out else (ws / "data_cache/mols_20M_datasafe.tsv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    hold_iks, hold_counts = _collect_all_holdout_iks(ws, dr)
    print(f"[Build20M] Collected strict holdout blocklist: {hold_counts}", flush=True)

    coco_audited = ws / "data_cache/coconut_datasafe_tani070.tsv"
    sources = [
        ("msgym4M", dr / "corpus/msgym4M.tsv", None),
        ("coconut_tani070", coco_audited if coco_audited.exists() else (dr / "corpus/coconut.tsv"), None),
        ("lotus", dr / "corpus/lotus.tsv", None),
        ("npatlas", dr / "corpus/npatlas.tsv", None),
        ("msgym50", dr / "corpus/msgym50.tsv", None),
    ]

    seen_iks: Set[str] = set()
    src_counts: Dict[str, int] = {}
    total_written = 0
    tmp_path = out_path.with_suffix(".tsv.tmp")

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers, initializer=_init_worker, initargs=(sorted(hold_iks),)) as pool, open(
        tmp_path, "w", encoding="utf-8"
    ) as fout:
        fout.write("smiles\tinchikey14\tformula\tsource\n")
        for src_name, path, max_r in sources:
            if not path.exists() or total_written >= args.target_mols:
                continue
            t_s = time.perf_counter()
            added_src = 0
            for res in pool.imap_unordered(_process_chunk, _iter_source_chunks(path, src_name, chunk_size=8000, max_rows=max_r), chunksize=1):
                for csmi, ik, fm, src in res:
                    if ik in seen_iks:
                        continue
                    seen_iks.add(ik)
                    fout.write(f"{csmi}\t{ik}\t{fm}\t{src}\n")
                    added_src += 1
                    total_written += 1
                    if total_written >= args.target_mols:
                        break
                if total_written >= args.target_mols:
                    break
                if added_src > 0 and added_src % 1_000_000 < 8000:
                    print(
                        f"  [{src_name}] +{added_src:,} (total={total_written:,}/{args.target_mols:,}, {time.perf_counter()-t0:.0f}s)",
                        flush=True,
                    )
            src_counts[src_name] = added_src
            print(
                f"[Build20M] Source {src_name:10s}: +{added_src:>10,d} unique clean mols (total={total_written:,}, {time.perf_counter()-t_s:.1f}s)",
                flush=True,
            )

    if total_written < args.target_mols:
        raise RuntimeError(
            f"Build20M shortfall: wrote only {total_written:,} < target {args.target_mols:,}; refusing to replace {out_path}!"
        )
    # Strict final leakage assertion before atomic rename
    assert_zero_leakage(seen_iks, hold_iks, context=f"build_scaling_corpus({out_path.name})")
    tmp_path.replace(out_path)

    audit = {
        "out_path": str(out_path),
        "total_unique_ik14": total_written,
        "holdout_counts": hold_counts,
        "overlap_with_holdout": len(seen_iks & hold_iks),
        "source_counts": src_counts,
        "elapsed_sec": time.perf_counter() - t0,
    }
    audit_path = out_path.with_suffix(".audit.json")
    save_json(audit, audit_path)
    print(f"[Build20M] DONE! Wrote {total_written:,} strictly clean mols -> {out_path} ({audit['elapsed_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
