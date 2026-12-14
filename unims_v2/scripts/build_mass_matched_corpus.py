"""Stream SMILES into a quota-matched, IK14-disjoint synthesis corpus.

Example:
    python -m unims_v2.scripts.build_mass_matched_corpus \
        --input-tsv mols_100M.tsv --out matched.tsv --target-mols 3000000 \
        --massspecgym-tsv MassSpecGym1.5.tsv --holdout-iks holdout_inchikey14.txt

Supply a complete val/test/external holdout list. Explicit mass bounds without
a reference use uniform bin weights, with --heavy-boost multiplying bins
starting at 500 Da. Quotas use largest remainders. Within each bin we accept
the first eligible unique molecules in source order, independent of worker speed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import sqlite3
import tempfile
from collections import Counter, deque
from contextlib import closing
from itertools import chain, islice
from pathlib import Path

from unims_v2.chem import canonical_smiles, exact_mol_weight, inchikey14, mol_formula, mol_from_smiles
from unims_v2.constants import DEFAULT_DATA_ROOT, DEFAULT_WORKSPACE, PROTON_MASS, SODIUM_ION_MASS

BINS = range(100, 1000, 50)
HEADER = "smiles\tinchikey14\tformula\texact_mass\n"
KEY = re.compile(r"[A-Z]{14}")
FULL_KEY = re.compile(r"[A-Z]{14}-[A-Z]{10}-[A-Z]")


def _bin(mass):
    return int(mass // 50) * 50


def _train_histogram(path):
    counts = dict.fromkeys(BINS, 0)
    csv.field_size_limit(max(csv.field_size_limit(), 10_000_000))
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f, delimiter="\t")
        for row in rows:
            if row["fold"].strip() != "train":
                continue
            value = row.get("parent_mass") or row.get("exact_mass") or row.get("precursor_mz")
            mass = float(value)
            if not math.isfinite(mass):
                raise ValueError(f"Invalid train mass on line {rows.line_num}")
            if 100 <= mass < 1000:
                counts[_bin(mass)] += 1
    return counts


def _quotas(hist, target, low, high, boost):
    weights = {}
    for b in BINS:
        weight = (hist[b] if hist is not None else 1) * (boost if b >= 500 else 1)
        weights[b] = weight if b < high and b + 50 > low and b + PROTON_MASS < 975 else 0
    total = sum(weights.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError("No eligible target mass bins")
    shares = {b: target * (w / total) for b, w in weights.items()}
    quotas = {b: math.floor(n) for b, n in shares.items()}
    order = sorted(BINS, key=lambda b: shares[b] - quotas[b], reverse=True)
    for b in order[:target - sum(quotas.values())]:
        quotas[b] += 1
    return quotas


def _read_tsv(path, exclusion=False):
    """Support smiles, canonical_smiles, and SAFE columns; exclude ALL present key columns + SMILES."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f, delimiter="\t", strict=True)
        first = next((row for row in rows if row), [])
        cols = [s.strip().lower() for s in first]
        smi = next((cols.index(c) for c in ("smiles", "canonical_smiles", "safe") if c in cols), None)
        ik_cols = [i for i, c in enumerate(cols) if c in ("inchikey14", "inchikey", "inchi_key_2d")]
        if smi is None and not ik_cols and len(first) == 1:
            smi = 0
            rows = chain([first], rows)
        elif smi is None and (not exclusion or not ik_cols):
            raise ValueError(f"Missing SMILES/SAFE column in {path}")
        for row in rows:
            if not row:
                continue
            s = row[smi].strip() if (smi is not None and smi < len(row)) else ""
            supplied = tuple(row[i].strip() for i in ik_cols if i < len(row) and row[i].strip()) if exclusion else ()
            if exclusion and smi is not None and not s and not supplied:
                raise ValueError(f"Missing exclusion SMILES/key in {path}")
            yield s, supplied


def _read_shard(path):
    # Load one local, trusted self-bootstrap shard at a time.
    import torch

    data = torch.load(path, map_location="cpu", weights_only=False)
    smiles = data.get("smiles")
    keys = data.get("inchikey14")
    if smiles is None and keys is None:
        raise ValueError(f"Missing exclusion identities in {path}")
    if smiles is not None and keys is not None and len(smiles) != len(keys):
        raise ValueError(f"Inconsistent exclusion identities in {path}")
    for i in range(len(smiles) if smiles is not None else len(keys)):
        yield smiles[i] if smiles is not None else "", keys[i] if keys is not None else ""


def _exclude_chunk(rows):
    result = set()
    for s, supplied in rows:
        keys_raw = supplied if isinstance(supplied, (tuple, list)) else ((supplied,) if supplied else ())
        for raw_k in keys_raw:
            k_up = raw_k.strip().upper()
            if not (KEY.fullmatch(k_up) or FULL_KEY.fullmatch(k_up)):
                raise ValueError(f"Invalid exclusion key {raw_k!r}")
            result.add(k_up[:14])
        if s:
            key = inchikey14(mol_from_smiles(s))
            if not key or not KEY.fullmatch(key):
                raise ValueError(f"Unresolved exclusion SMILES {s!r}")
            result.add(key)
        elif not keys_raw:
            raise ValueError("Missing exclusion key and SMILES")
    return result


def _process_chunk(rows, low, high, active):
    candidates = []
    rejected = Counter()
    for s, _ in rows:
        mol = mol_from_smiles(s)
        if mol is None or not mol.GetNumAtoms():
            rejected["invalid"] += 1
            continue
        mass = exact_mol_weight(mol)
        # Keep [M+Na]+ safely <= 995.0 Da (matching generate_self_bootstrapped_spectra.py sodium limit!)
        if not (low <= mass < high and mass + PROTON_MASS < 975 and mass + SODIUM_ION_MASS <= 995.0):
            rejected["mass"] += 1
            continue
        b = _bin(mass)
        if b not in active:
            rejected["quota"] += 1
            continue
        key = inchikey14(mol)
        canon = canonical_smiles(mol)
        formula = mol_formula(mol)
        if not key or not KEY.fullmatch(key) or not canon or not formula:
            rejected["invalid"] += 1
            continue
        candidates.append((canon, key, formula, mass, b))
    return candidates, rejected


def _parallel(pool, workers, chunk_size, rows, fn, args):
    # Bounded lookahead. Ordered imap alone can queue an unbounded number of
    # completed chunks behind a slow molecule. Refresh open bins at submission.
    pending = deque()
    while True:
        chunk = list(islice(rows, chunk_size))
        if not chunk:
            break
        pending.append(pool.apply_async(fn, (chunk, *args())))
        if len(pending) >= 2 * workers:
            yield pending.popleft().get()
    while pending:
        yield pending.popleft().get()


def _load_exclusions(db, args, pool):
    # A 20M-row exclusion list must not turn into a Python set per worker.
    db.execute("PRAGMA cache_size=-131072")
    db.execute("CREATE TABLE excluded (ik TEXT PRIMARY KEY) WITHOUT ROWID")
    for path in args.exclude_tsv + args.exclude_shards:
        rows = _read_shard(path) if path in args.exclude_shards else _read_tsv(path, exclusion=True)
        count = 0
        for keys in _parallel(pool, args.workers, args.chunk_size, rows, _exclude_chunk, tuple):
            db.executemany("INSERT OR IGNORE INTO excluded VALUES (?)", ((k,) for k in keys))
            count += len(keys)
        if not count:
            raise ValueError(f"Empty exclusion file {path}")
        db.commit()
    return db.execute("SELECT count(*) FROM excluded").fetchone()[0]


def _sample(args, tmp, pool, db, holdout, quotas):
    remaining = quotas.copy()
    rejected = Counter()
    seen = set()
    n_excluded = _load_exclusions(db, args, pool)
    rows = _read_tsv(args.input_tsv)

    def limits():
        return args.target_min_mass, args.target_max_mass, {b for b in BINS if remaining[b]}

    with tmp.open("w", encoding="utf-8") as f, closing(rows):
        f.write(HEADER)
        for candidates, skipped in _parallel(pool, args.workers, args.chunk_size, rows, _process_chunk, limits):
            rejected.update(skipped)
            for canon, key, formula, mass, b in candidates:
                if not remaining[b]:
                    rejected["quota"] += 1
                elif key in holdout:
                    rejected["holdout"] += 1
                elif key in seen:
                    rejected["duplicate"] += 1
                elif n_excluded and db.execute("SELECT 1 FROM excluded WHERE ik=?", (key,)).fetchone():
                    rejected["excluded"] += 1
                else:
                    f.write(f"{canon}\t{key}\t{formula}\t{mass}\n")
                    seen.add(key)
                    remaining[b] -= 1
            if len(seen) == args.target_mols:
                break
    if any(remaining.values()) or len(seen) != args.target_mols:
        missing = {b: n for b, n in remaining.items() if n}
        raise RuntimeError(f"Mass quota shortfall (bin start in Da to missing count): {missing}")
    return seen, rejected, n_excluded


def _audit(tmp, seen, holdout, quotas):
    """Reconcile every serialized row against the accepted, unique identity set."""
    digest = hashlib.sha256()
    hist = dict.fromkeys(BINS, 0)
    minimum, maximum, total = math.inf, 0, 0
    unique = len(seen)
    overlap = len(holdout.intersection(seen))
    with tmp.open("rb") as f:
        digest.update(next(f))
        for line in f:
            digest.update(line)
            _, key, _, mass = line.decode().split("\t")
            seen.remove(key)
            mass = float(mass)
            hist[_bin(mass)] += 1
            minimum, maximum = min(minimum, mass), max(maximum, mass)
            total += mass
    if seen:
        raise RuntimeError(f"{len(seen)} selected molecules missing from output")
    if overlap or hist != quotas:
        raise RuntimeError("Holdout or mass quota audit failed")
    return dict(total_unique_ik14=unique, overlap_with_holdout=overlap, mass_histogram=hist,
                min_mass=minimum, max_mass=maximum, mean_mass=total / unique, sha256=digest.hexdigest())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-tsv", "--mols-tsv", type=Path, required=True)
    parser.add_argument("--out", "--out-tsv", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path(DEFAULT_DATA_ROOT))
    parser.add_argument("--workspace", type=Path, default=Path(DEFAULT_WORKSPACE))
    parser.add_argument("--massspecgym-tsv", "--msgym-tsv", type=Path)
    parser.add_argument("--holdout-iks", "--holdout-file", type=Path)
    parser.add_argument("--exclude-tsv", type=Path, nargs="+", action="extend", default=[])
    parser.add_argument("--exclude-shards", type=Path, nargs="+", action="extend", default=[])
    parser.add_argument("--target-mols", type=int, default=3_000_000)
    parser.add_argument("--target-min-mass", type=float)
    parser.add_argument("--target-max-mass", type=float)
    parser.add_argument("--heavy-boost", type=float, default=1.0, help="Multiplier for bins >=500 Da")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--chunk-size", type=int, default=2048)
    args = parser.parse_args(argv)
    if min(args.workers, args.chunk_size, args.target_mols) < 1:
        parser.error("Workers, chunk size and target count must be positive")
    if args.target_min_mass is None and args.target_max_mass is None:
        args.target_min_mass, args.target_max_mass = 100, 1000
        args.massspecgym_tsv = args.massspecgym_tsv or args.data_root / "msgym/MassSpecGym1.5.tsv"
    elif args.target_min_mass is None or args.target_max_mass is None:
        parser.error("Supply both target mass bounds")
    if not 100 <= args.target_min_mass < args.target_max_mass <= 1000 or not 0 < args.heavy_boost < math.inf:
        parser.error("Invalid mass interval or heavy boost")
    args.holdout_iks = args.holdout_iks or args.workspace / "data_cache/holdout_inchikey14.txt"
    holdout = set()
    holdout_digest = hashlib.sha256()
    with args.holdout_iks.open("rb") as f:
        for line in f:
            holdout_digest.update(line)
            key = line.decode("utf-8-sig").strip().upper()
            if key:
                holdout.add(key)
    if not holdout or not all(KEY.fullmatch(k) for k in holdout):
        raise ValueError(f"Empty or malformed IK14 holdout list: {args.holdout_iks}")
    hist = _train_histogram(args.massspecgym_tsv) if args.massspecgym_tsv else None
    quotas = _quotas(hist, args.target_mols, args.target_min_mass, args.target_max_mass, args.heavy_boost)
    audit_path = args.out.with_suffix(".audit.json")
    inputs = [args.input_tsv, args.holdout_iks, args.massspecgym_tsv, *args.exclude_tsv, *args.exclude_shards]
    if any(p and p.resolve() in {args.out.resolve(), audit_path.resolve()} for p in inputs):
        parser.error("Output would overwrite an input file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as work:
        tmp = Path(work) / "molecules.tsv"
        with closing(sqlite3.connect(Path(work) / "exclude.db")) as db, mp.get_context("spawn").Pool(args.workers) as pool:
            seen, rejected, excluded = _sample(args, tmp, pool, db, holdout, quotas)
        audit = _audit(tmp, seen, holdout, quotas)
        audit.update(input_tsv=str(args.input_tsv), target_mols=args.target_mols,
                     train_histogram=hist, bin_quotas=quotas, bin_width_da=50,
                     holdout_count=len(holdout), holdout_sha256=holdout_digest.hexdigest(),
                     exclusion_count=excluded, rejected=rejected,
                     rows_processed=sum(rejected.values()) + args.target_mols,
                     settings=vars(args))
        report = Path(work) / "audit.json"
        report.write_text(json.dumps(audit, default=str, indent=2) + "\n", encoding="utf-8")
        tmp.replace(args.out)
        report.replace(audit_path)
    print(f"Wrote {args.target_mols:,} unique molecules to {args.out}, audit at {audit_path}")


if __name__ == "__main__":
    main()
