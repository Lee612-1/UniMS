"""Audit training inputs and/or replay trusted eval_ar_multiband archives.

Run with python -m unims_v2.scripts.audit_provenance_and_parity --help.
Only load local, trusted pickle and torch files. A failed audit writes its
findings and exits nonzero. A sampled shard check is explicitly marked partial.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import itertools
import math
import pickle
import random
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from unims_v2 import evaluator
from unims_v2.chem import inchikey14, mol_from_smiles, normalize_formula, tanimoto_ecfp4
from unims_v2.constants import DEFAULT_DATA_ROOT, DEFAULT_WORKSPACE
from unims_v2.data.manifests import save_json, sha256_file
from unims_v2.scripts.eval_ar_multiband import _rank_items

FULL = "5_full_unified"
RANKER = "6_unified_isomer_ranker"


def tsv_rows(path):
    csv.field_size_limit(max(csv.field_size_limit(), 10_000_000))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", strict=True)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Missing or duplicate TSV columns in {path}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed row in {path} at line {reader.line_num}")
            yield row


def fingerprint(path, fast):
    size = path.stat().st_size
    info = dict(path=str(path), size_bytes=size)
    if not fast:
        return dict(info, sha256=sha256_file(path))
    block = 1 << 20
    offsets = sorted({0, max(0, (size - block) // 2), max(0, size - block)})
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for offset in offsets:
            f.seek(offset)
            digest.update(f.read(block))
    return dict(info, sample_sha256=digest.hexdigest(), offsets=offsets, block_bytes=block)


def recompute(smi):
    # Pass a molecule to avoid the two-million-string LRU in chem.inchikey14.
    return inchikey14(mol_from_smiles(smi))


def stored_key(value):
    key = str(value or "").strip().upper().split("-")[0]
    return key if re.fullmatch("[A-Z]{14}", key) else None


def training_rows(path, kind, sample):
    if kind != "synth_pt":
        for row in tsv_rows(path):
            smi = next((row[k] for k in ("smiles", "SMILES", "canonical_smiles", "safe") if k in row), "")
            keys = [v for k, v in row.items() if k.lower() in ("inchikey14", "ik14", "inchikey", "inchi_key_2d")]
            yield smi, keys, True
        return

    # Torch tensor storage stays file-backed. Legacy numpy payloads are
    # deserialized one shard at a time and released before reading the next.
    data = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    smiles, keys = data["smiles"], data["inchikey14"]
    if isinstance(smiles, str) or isinstance(keys, str):
        raise ValueError(f"Expected molecule lists in {path}")
    n = len(smiles)
    if n != len(keys) or n != data.get("metadata", {}).get("n_mols", n):
        raise ValueError(f"Misaligned molecule columns in {path}")
    del data  # Drop peak arrays before the RDKit scan.
    subset = set(random.Random(42).sample(range(n), sample)) if 0 < sample < n else None
    for i, (smi, key) in enumerate(zip(smiles, keys)):
        yield smi, [key], subset is None or i in subset


def audit_file(path, kind, holdout, args):
    info = dict(fingerprint(path, args.fast_sha), kind=kind, rows=0, recomputed=0,
                invalid=0, key_mismatches=0, overlap_rows=0, examples=[])
    for i, (smi, raw_keys, check) in enumerate(training_rows(path, kind, args.shard_sample), 1):
        keys = {stored_key(k) for k in raw_keys}
        invalid = None in keys or not isinstance(smi, str) or not smi.strip()
        mismatch = False
        if check:
            info["recomputed"] += 1
            actual = recompute(smi)
            invalid |= not actual
            mismatch = bool(keys and keys != {actual})
            keys.add(actual)
        hits = keys & holdout
        info["rows"] = i
        info["invalid"] += int(invalid)
        info["key_mismatches"] += int(mismatch)
        info["overlap_rows"] += int(bool(hits))
        if (hits or invalid or mismatch) and len(info["examples"]) < 5:
            info["examples"].append(dict(row=i, overlaps=sorted(hits), invalid=invalid, mismatch=mismatch))
    info["verification"] = "all" if info["recomputed"] == info["rows"] else "all stored keys, sampled SMILES"
    info["passed"] = info["rows"] > 0 and not any(
        info[k] for k in ("invalid", "key_mismatches", "overlap_rows"))
    return info


def audit_provenance(tsv, args):
    path = args.holdout_iks or args.workspace / "data_cache/holdout_inchikey14.txt"
    listed = {line.strip() for line in path.read_text().splitlines() if line.strip()} if path.is_file() else set()
    malformed = sorted(k for k in listed if stored_key(k) != k)
    expected = set()
    train_iks = set()
    counts = Counter()
    invalid = mismatches = 0
    for row in tsv_rows(tsv):
        fold = row["fold"].strip()
        if fold not in ("train", "val", "test"):
            raise ValueError(f"Unexpected fold {fold!r}")
        if fold == "train":
            counts[fold] += 1
            t_ik = recompute(row["smiles"])
            if t_ik:
                train_iks.add(t_ik)
            continue
        counts[fold] += 1
        actual = recompute(row["smiles"])
        if actual:
            expected.add(actual)
        else:
            invalid += 1
        for key in ("inchikey", "inchikey14"):
            if row.get(key):
                ik = stored_key(row[key])
                mismatches += int(ik != actual or not ik)
                if ik:
                    expected.add(ik)
    train_holdout_overlap = sorted(train_iks & expected)
    missing = sorted(expected - listed)
    identity = fingerprint(path, args.fast_sha) if path.is_file() else dict(path=str(path), error="missing file")
    holdout = dict(identity, fold_rows=dict(counts), required=len(expected),
                   listed=len(listed), missing_count=len(missing), missing_examples=missing[:10],
                   malformed_count=len(malformed), invalid_smiles=invalid, key_mismatches=mismatches,
                   train_holdout_overlap_count=len(train_holdout_overlap),
                   train_holdout_overlap_examples=train_holdout_overlap[:10])
    ok = bool(counts["val"] and counts["test"]) and not (missing or malformed or invalid or mismatches or train_holdout_overlap)
    files = []
    protected = expected | listed
    for kind in ("corpus_tsv", "extra_tsv", "synth_pt"):
        for source in getattr(args, kind):
            try:
                files.append(audit_file(source, kind, protected, args))
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError,
                    csv.Error, pickle.UnpicklingError) as exc:
                files.append(dict(path=str(source), kind=kind, passed=False, error=str(exc)))
    holdout["passed"] = ok
    all_verified = ok and bool(files) and all(f["passed"] and f["recomputed"] == f["rows"] for f in files)
    # Never certify passed=True when shard sampling skipped full SMILES verification!
    return dict(holdout=holdout, files=files,
                passed=ok and all(f["passed"] for f in files) and (args.shard_sample == 0 or all_verified),
                shard_sample=args.shard_sample, sample_seed=42,
                all_smiles_verified=all_verified)


def collision_energy(row):
    value = str(row.get("collision_energy", "")).strip().lower()
    if value in ("", "na", "nan", "none", "null"):
        return None
    ce = float(value)
    if not math.isfinite(ce):
        raise ValueError("Nonfinite collision energy")
    return ce if ce > 0 else None


def load_archive(path, tsv, required_fold=None):
    """Validate labels and recover metadata absent from the v1 archive by ID."""
    with gzip.open(path, "rb") as stream:
        if ".pt" in path.suffixes:
            data = torch.load(stream, map_location="cpu", weights_only=False)
        else:
            data = pickle.load(stream)
    if data.get("schema_version") != 1 or not data.get("queries"):
        raise ValueError("Unsupported or empty candidate archive")
    queries = data["queries"]
    ids = {q["identifier"].strip() for q in queries}
    if "" in ids or len(ids) != len(queries):
        raise ValueError("Archive identifiers must be unique and nonempty")
    rows = {}
    fold_ids_by_fold = defaultdict(set)
    for row in tsv_rows(tsv):
        key = row["identifier"].strip()
        fold_ids_by_fold[row["fold"].strip()].add(key)
        if key in ids:
            if key in rows:
                raise ValueError(f"Duplicate official identifier {key}")
            rows[key] = row
    if ids != rows.keys():
        raise ValueError(f"Unknown archive identifiers: {sorted(ids - rows.keys())[:3]}")
    has_ranker = "ranker_top10_smiles" in queries[0]
    ordered = []
    fold = required_fold or queries[0]["fold"].strip()
    expected_fold_ids = fold_ids_by_fold.get(fold, set())
    missing_fold_ids = sorted(expected_fold_ids - ids)
    data["_expected_fold_count"] = len(expected_fold_ids)
    data["_missing_fold_count"] = len(missing_fold_ids)
    data["_is_complete_fold"] = (len(missing_fold_ids) == 0)
    for q in queries:
        row = rows[q["identifier"].strip()]
        if row["fold"].strip() != fold or q["fold"].strip() != fold or fold not in ("val", "test"):
            raise ValueError(f"Unexpected fold for {q['identifier']}")
        ik = inchikey14(row["smiles"])
        if not ik or ik != q["true_ik14"] or ik != inchikey14(q["true_smiles"]):
            raise ValueError(f"Inconsistent ground truth for {q['identifier']}")
        if (q["adduct"].strip() != row["adduct"].strip()
                or q["instrument"] != (row.get("instrument_type") or row.get("instrument", ""))
                or not math.isfinite(float(row["precursor_mz"]))
                or float(q["precursor_mz"]) != float(row["precursor_mz"])
                or collision_energy(q) != collision_energy(row)
                or (data["known_formula"] and normalize_formula(q["formula"]) != normalize_formula(row["formula"]))):
            raise ValueError(f"Inconsistent query metadata for {q['identifier']}")
        if has_ranker != ("ranker_top10_smiles" in q):
            raise ValueError("Partial ranker archive cannot support paired comparisons")
        ordered.append(row)
    return data, ordered


def fixed_slots(slots):
    if not isinstance(slots, (list, tuple)):
        raise ValueError("Expected a list of prediction slots")
    return [s if isinstance(s, str) else None for s in slots[:10]] + [None] * max(0, 10 - len(slots))


def ar_slots(query):
    # Version 1 archives store only the full and ranker slots. Reconstruct
    # the original AR ablation on the already IK14-deduplicated table.
    if "ar_top10_smiles" in query:
        return fixed_slots(query["ar_top10_smiles"])
    ranked = _rank_items(query["candidates"], (0, 0, 0, 0, 1), False, False, False)
    return fixed_slots([x["smiles"] for x in ranked[:10]])


@lru_cache(maxsize=65536)
def similarity(true, pred):
    return tanimoto_ecfp4(true, pred, n_bits=2048)


@lru_cache(maxsize=32768)
def distance(true, pred):
    if true == pred:
        return 0.
    return min(evaluator.INVALID_MCES_DISTANCE, evaluator.compute_mces(true, pred, time_limit=5.0))


def score_slots(true, slots, mces):
    target = inchikey14(true)
    keys = [inchikey14(s) for s in slots]
    # Upstream MassSpecGym gates Tanimoto on valid RDKit parsing (not IK14 availability)
    scores = [similarity(true, s) if (s and mol_from_smiles(s) is not None) else 0. for s in slots]
    out = dict(top1_acc=float(keys[0] == target), top10_acc=float(target in keys),
               top1_tanimoto=scores[0], top10_tanimoto=max(scores))
    if mces:
        out["top1_mces"] = distance(true, slots[0]) if (slots[0] and mol_from_smiles(slots[0]) is not None) else evaluator.INVALID_MCES_DISTANCE
    return out


def exact_p(delta, clusters):
    """Two-sided paired randomization test on integer hit-count differences.

    Swap arms independently for each molecule. Count subsets in the lower
    tail of the exact null distribution, exploiting sign symmetry.
    """
    sums = Counter()
    for ik, change in zip(clusters, delta):
        sums[ik] += int(change)
    observed = abs(sum(sums.values()))
    if not observed:
        return 1.
    weights = [abs(x) for x in sums.values() if x]
    limit = (sum(weights) - observed) // 2
    ways = [1] + [0] * limit
    for w in weights:
        for i in range(limit, w - 1, -1):
            ways[i] += ways[i - w]
    return 2 * sum(ways) / (1 << len(weights))


def strata(rows, clusters):
    bins = {"adduct": ["[M+H]+", "[M+Na]+"], "has_ce": ["known_ce", "no_ce"],
            "simulation_challenge": ["true", "false"],
            "precursor_mz": ["<300", "300-500", "500-700", ">=700"],
            "replicate_count": ["1", "2-5", "6+"]}
    groups = {key: {label: [] for label in labels} for key, labels in bins.items()}
    counts = Counter(clusters)
    for i, (r, ik) in enumerate(zip(rows, clusters)):
        mz = float(r["precursor_mz"])
        n = counts[ik]
        labels = dict(adduct=r["adduct"].strip(),
                      has_ce="no_ce" if collision_energy(r) is None else "known_ce",
                      simulation_challenge=r["simulation_challenge"].strip().lower(),
                      precursor_mz=bins["precursor_mz"][sum(mz >= t for t in (300, 500, 700))],
                      replicate_count="1" if n == 1 else "2-5" if n <= 5 else "6+")
        for key, label in labels.items():
            groups[key][label].append(i)
    return groups


def summarize(metrics, clusters, groups, ci):
    by_mol = defaultdict(list)
    for i, ik in enumerate(clusters):
        by_mol[ik].append(i)
    first = [idx[0] for idx in by_mol.values()]
    macro = {k: np.array([v[idx].mean() for idx in by_mol.values()]) for k, v in metrics.items()}

    def summary(values, ids):
        return dict(n=len(ids), n_molecules=len(set(ids)),
                    **{k: float(v.mean()) for k, v in values.items()},
                    ci_95={k: ci(v, ids) for k, v in values.items()})

    def subset(idx):
        if not idx:
            return dict(n=0, n_molecules=0)
        return summary({k: v[idx] for k, v in metrics.items()}, [clusters[i] for i in idx])

    return dict(all=summary(metrics, clusters), molecule_macro=summary(macro, list(by_mol)),
                first_spectrum_per_molecule=subset(first),
                strata={key: {label: subset(idx) for label, idx in bins.items()}
                        for key, bins in groups.items()})


def verify_archive(tsv, args):
    data, rows = load_archive(args.verify_archive, tsv)
    if not data.get("_is_complete_fold", True) and not getattr(args, "allow_partial_archive", False):
        raise ValueError(
            f"Incomplete {rows[0]['fold']!r} archive: {len(rows)}/{data['_expected_fold_count']} queries "
            f"(missing {data['_missing_fold_count']}). Pass --allow-partial-archive to permit partial scoring."
        )
    queries = data["queries"]
    clusters = [q["true_ik14"] for q in queries]
    groups = strata(rows, clusters)
    arms = {"ar_only": ar_slots, FULL: lambda q: fixed_slots(q["top10_smiles"])}
    if "ranker_top10_smiles" in queries[0]:
        arms[RANKER] = lambda q: fixed_slots(q["ranker_top10_smiles"])

    def ci(v, ids):
        return evaluator.bootstrap_ci(v, clusters=ids, confidence=.95, n_resamples=args.ci_resamples, seed=42)

    scores = {}
    for name, slots in arms.items():
        values = [score_slots(r["smiles"], slots(q), args.compute_mces) for r, q in zip(rows, queries)]
        scores[name] = {k: np.array([v[k] for v in values]) for k in values[0]}
    deltas = {}
    for base, arm in itertools.combinations(arms, 2):
        comparison = {}
        for metric in scores[base]:
            diff = scores[arm][metric] - scores[base][metric]
            comparison[metric] = ci(diff, clusters)
            if metric.endswith("_acc"):
                comparison[metric]["p"] = exact_p(diff, clusters)
        deltas[f"{arm}_minus_{base}"] = comparison
    return dict(archive=fingerprint(args.verify_archive, args.fast_sha), ckpt_sha256=data["ckpt_sha256"],
                draws=data.get("draws"), weights=data.get("weights"),
                fold=rows[0]["fold"], known_formula=data["known_formula"], ci_resamples=args.ci_resamples,
                is_complete_fold=bool(data.get("_is_complete_fold", True)),
                expected_fold_count=int(data.get("_expected_fold_count", len(rows))),
                missing_fold_count=int(data.get("_missing_fold_count", 0)),
                bootstrap="95% percentile, resample IK14 clusters, seed 42",
                p_method="exact two-sided paired IK14 sign swap on accuracy differences",
                first_spectrum_order="archive", replicate_counts="within archive",
                arms={k: summarize(v, clusters, groups, ci) for k, v in scores.items()},
                paired_deltas=deltas)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit-provenance", action="store_true")
    ap.add_argument("--verify-archive", type=Path)
    ap.add_argument("--data-root", type=Path, default=Path(DEFAULT_DATA_ROOT))
    ap.add_argument("--workspace", type=Path, default=Path(DEFAULT_WORKSPACE))
    ap.add_argument("--massspecgym-tsv", "--msgym-tsv", type=Path)
    ap.add_argument("--holdout-iks", "--holdout-file", type=Path)
    for name in ("--corpus-tsv", "--extra-tsv", "--synth-pt"):
        ap.add_argument(name, type=Path, action="extend", nargs="+", default=[])
    ap.add_argument("--fast-sha", action="store_true", help="Hash three sampled blocks instead of the whole file")
    ap.add_argument("--shard-sample", type=int, default=0, help="Recompute this many per shard, 0 for all")
    ap.add_argument("--compute-mces", action="store_true")
    ap.add_argument("--allow-partial-archive", action="store_true", help="Permit scoring archives that cover a strict subset of the official fold")
    ap.add_argument("--ci-resamples", type=int, default=5000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if not (args.audit_provenance or args.verify_archive):
        ap.error("Select --audit-provenance and/or --verify-archive")
    if args.audit_provenance and not (args.corpus_tsv or args.extra_tsv or args.synth_pt):
        ap.error("Supply at least one file to audit")
    if args.ci_resamples < 1 or args.shard_sample < 0:
        ap.error("Invalid resampling count")
    tsv = args.massspecgym_tsv or args.data_root / "msgym/MassSpecGym1.5.tsv"
    report = dict(massspecgym=fingerprint(tsv, args.fast_sha))
    if args.audit_provenance:
        report["provenance"] = audit_provenance(tsv, args)
    if args.verify_archive:
        report["parity"] = verify_archive(tsv, args)
    save_json(report, args.out)
    if args.audit_provenance and not report["provenance"]["passed"]:
        raise SystemExit(1)
    return report


if __name__ == "__main__":
    main()
