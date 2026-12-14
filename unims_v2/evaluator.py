"""Official MassSpecGym v1.5 evaluation metrics, exact random baselines, and bootstrap CIs."""

from __future__ import annotations

import hashlib
import math
import multiprocessing as mp
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .chem import inchikey14, tanimoto_ecfp4
from .spectra import simulation_spectrum_metrics

INVALID_MCES_DISTANCE: float = 100.0


def compute_mces(
    smiles_a: str, smiles_b: str, threshold: int = 15, time_limit: Optional[float] = 5.0,
) -> float:
    """Official MassSpecGym MCES (threshold=15, always_stronger_bound=True, 5s CBC limit).

    Propagates import and solver errors rather than masking broken environments as finite penalties.
    """
    if not smiles_a or not smiles_b or not smiles_a.strip() or not smiles_b.strip():
        return INVALID_MCES_DISTANCE
    from myopic_mces.myopic_mces import MCES

    options = {"msg": 0}
    if time_limit is not None:
        options["timeLimit"] = float(time_limit)
    _, dist, _, _ = MCES(
        0, smiles_a, smiles_b, threshold=threshold, solver="PULP_CBC_CMD",
        solver_options=options, always_stronger_bound=True,
    )
    distance = float(dist)
    if not math.isfinite(distance) or distance < 0:
        raise ValueError(f"Non-finite MCES distance ({dist!r}) for ({smiles_a!r}, {smiles_b!r})")
    return distance


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 20000,
    confidence: float = 0.999,
    seed: int = 42,
    clusters: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Compute mean and percentile bootstrap CI (standard or molecule-cluster bootstrap)."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    mean = float(arr.mean())
    rng = np.random.default_rng(seed)
    alpha = (1.0 - confidence) / 2.0

    if clusters is None:
        # Chunked vectorized bootstrap to keep RAM tiny even for n=17556, B=20000
        means = np.empty(n_resamples, dtype=np.float64)
        chunk = 1000
        for start in range(0, n_resamples, chunk):
            b = min(chunk, n_resamples - start)
            idx = rng.integers(0, n, size=(b, n))
            means[start : start + b] = arr[idx].mean(axis=1)
    else:
        # Cluster-level bootstrap (resampling unique molecules, weighted by cluster size)
        c_to_idx: Dict[str, List[int]] = {}
        for i, c in enumerate(clusters):
            c_to_idx.setdefault(str(c), []).append(i)
        c_sums = np.array([arr[idxs].sum() for idxs in c_to_idx.values()], dtype=np.float64)
        c_cnts = np.array([len(idxs) for idxs in c_to_idx.values()], dtype=np.float64)
        n_c = len(c_sums)
        means = np.empty(n_resamples, dtype=np.float64)
        chunk = 1000
        for start in range(0, n_resamples, chunk):
            b = min(chunk, n_resamples - start)
            idx = rng.integers(0, n_c, size=(b, n_c))
            means[start : start + b] = c_sums[idx].sum(axis=1) / c_cnts[idx].sum(axis=1)

    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return {"mean": mean, "ci_low": float(lo), "ci_high": float(hi), "n": int(n)}


def exact_random_hit_rates(
    pool_sizes: Sequence[int],
    pos_counts: Optional[Sequence[int]] = None,
    ks: Tuple[int, ...] = (1, 5, 20),
) -> Dict[str, float]:
    """Exact expected random Hit@K via hypergeometric probability: 1 - C(N - m, k) / C(N, k)."""
    n_q = len(pool_sizes)
    if n_q == 0:
        return {f"random_hit@{k}": 0.0 for k in ks}
    m_list = list(pos_counts) if pos_counts is not None else [1] * n_q
    out = {}
    for k in ks:
        probs = []
        for N, m in zip(pool_sizes, m_list):
            N, m = int(N), int(m)
            if N <= 0:
                raise ValueError("Candidate pool sizes must be positive")
            if m <= 0:
                probs.append(0.0)
            elif k >= N - m + 1:
                probs.append(1.0)
            else:
                p_miss = math.comb(N - m, k) / math.comb(N, k)
                probs.append(1.0 - p_miss)
        out[f"random_hit@{k}"] = float(np.mean(probs))
    return out


def _deterministic_tie_key(tie_seed: int, query_id: str, cand_ik: Optional[str], fallback_idx: int) -> int:
    payload = f"{tie_seed}|{query_id}|{cand_ik if cand_ik is not None else f'NONE_{fallback_idx}'}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def evaluate_retrieval_predictions(
    query_ids: Sequence[str],
    true_smiles: Sequence[str],
    candidate_smiles_list: Sequence[Sequence[str]],
    candidate_scores_list: Sequence[Sequence[float]],
    ks: Tuple[int, ...] = (1, 5, 20),
    tie_seed: int = 0,
    compute_mces1: bool = False,
    clusters: Optional[Sequence[str]] = None,
    ci_confidence: float = 0.95,
    ci_resamples: int = 5000,
) -> Dict[str, object]:
    """Official MassSpecGym retrieval evaluator with cross-process deterministic tie-breaking & exact random baseline."""
    n = len(query_ids)
    assert len(true_smiles) == n == len(candidate_smiles_list) == len(candidate_scores_list)
    hits = {k: np.zeros(n, dtype=np.float64) for k in ks}
    pool_sizes = np.zeros(n, dtype=np.int64)
    pos_counts = np.zeros(n, dtype=np.int64)
    mces1 = np.zeros(n, dtype=np.float64)
    true_in_pool = 0

    for i in range(n):
        cands = list(candidate_smiles_list[i])
        scores = np.asarray(candidate_scores_list[i], dtype=np.float64)
        if len(cands) != len(scores) or len(cands) == 0:
            raise ValueError(f"Invalid candidate/score lengths for query {query_ids[i]}")
        pool_sizes[i] = len(cands)
        true_ik = inchikey14(true_smiles[i])
        cand_iks = [inchikey14(c) for c in cands]
        m_pos = sum(1 for ik in cand_iks if true_ik is not None and ik == true_ik)
        pos_counts[i] = m_pos
        if m_pos > 0:
            true_in_pool += 1

        order_keys = [
            (
                float(scores[j]) if np.isfinite(scores[j]) else -1e30,
                _deterministic_tie_key(tie_seed, str(query_ids[i]), cand_iks[j], j),
            )
            for j in range(len(cands))
        ]
        ranked_idx = sorted(range(len(cands)), key=lambda j: order_keys[j], reverse=True)
        ranked_iks = [cand_iks[j] for j in ranked_idx]

        for k in ks:
            if true_ik is not None and true_ik in ranked_iks[:k]:
                hits[k][i] = 1.0
        if compute_mces1:
            top1_smi = cands[ranked_idx[0]]
            if ranked_iks[0] is None:
                mces1[i] = INVALID_MCES_DISTANCE
            elif top1_smi == true_smiles[i]:
                mces1[i] = 0.0
            else:
                mces1[i] = min(compute_mces(true_smiles[i], top1_smi), INVALID_MCES_DISTANCE)

    out: Dict[str, float] = {
        "n_queries": float(n),
        "true_in_pool_rate": float(true_in_pool / max(n, 1)),
    }
    for k in ks:
        out[f"hit@{k}"] = float(hits[k].mean()) if n else 0.0
    out.update(exact_random_hit_rates(pool_sizes, pos_counts=pos_counts, ks=ks))
    if compute_mces1:
        out["mces@1"] = float(mces1.mean()) if n else 0.0
    if clusters is not None and n > 0:
        out["ci_95"] = {
            f"hit@{k}": bootstrap_ci(hits[k], n_resamples=ci_resamples, confidence=ci_confidence, clusters=clusters)
            for k in ks
        }
    return out


def _mces_pair_worker(pair: Tuple[str, str]) -> float:
    return compute_mces(pair[0], pair[1])


def _valid_ranked(
    smiles: Sequence[Optional[str]], iks: Optional[Sequence[Optional[str]]], limit: int,
    *, count_all: bool = True,
) -> Tuple[List[Tuple[str, str]], set]:
    """Count the entire deduplicated pool but retain only the prefix needed for metrics."""
    if iks is not None and len(iks) != len(smiles):
        raise ValueError("Ranked SMILES and IK14 lengths differ")
    seen = set()
    prefix = []
    for j, smi in enumerate(smiles):
        if not count_all and len(prefix) == limit:
            break
        if not smi:
            continue
        ik = iks[j] if iks is not None else inchikey14(smi)
        if not ik or ik in seen:
            continue
        seen.add(ik)
        if len(prefix) < limit:
            prefix.append((smi, ik))
    return prefix, seen


def materialize_fixed_slots(
    ranked_smiles: Sequence[Optional[str]],
    ranked_iks: Optional[Sequence[Optional[str]]],
    k: int = 10,
) -> List[Optional[str]]:
    """First k valid IK14-distinct predictions in rank order, then empty slots."""
    if k < 0:
        raise ValueError("k must be nonnegative")
    prefix, _ = _valid_ranked(ranked_smiles, ranked_iks, k, count_all=False)
    return [s for s, _ in prefix] + [None] * (k - len(prefix))


def evaluate_denovo_predictions(
    true_smiles: Sequence[str],
    ranked_pred_smiles: Sequence[Sequence[Optional[str]]],
    raw_valid_counts: Optional[Sequence[int]] = None,
    raw_formula_match_counts: Optional[Sequence[int]] = None,
    raw_draw_budget: Optional[int] = None,
    ks: Tuple[int, ...] = (1, 10),
    compute_mces_flag: bool = False,
    mces_ks: Tuple[int, ...] = (1,),
    mces_workers: int = 16,
    clusters: Optional[Sequence[str]] = None,
    ci_confidence: float = 0.95,
    ci_resamples: int = 5000,
    ranked_pred_iks: Optional[Sequence[Sequence[Optional[str]]]] = None,
    true_iks: Optional[Sequence[Optional[str]]] = None,
    mces_pair_cache: Optional[Dict[Tuple[str, str], float]] = None,
    tanimoto_pair_cache: Optional[Dict[Tuple[str, str], float]] = None,
) -> Dict[str, object]:
    """Official MassSpecGym de novo evaluator (14-char InChIKey exact, 2048-bit ECFP4 Tanimoto, MCES).

    Every query stays in the denominator (invalid/empty predictions earn 0 accuracy, 0 Tanimoto, MCES=100).
    Precomputed keys must align one-to-one with the SMILES. None denotes an invalid key.
    Reuse the optional (true SMILES, predicted SMILES) dictionaries across rerankings.
    """
    n = len(true_smiles)
    assert len(ranked_pred_smiles) == n
    acc = {k: np.zeros(n, dtype=np.float64) for k in ks}
    tani = {k: np.zeros(n, dtype=np.float64) for k in ks}
    mces = {k: np.full(n, INVALID_MCES_DISTANCE, dtype=np.float64) for k in ks}
    raw_hit = np.zeros(n, dtype=np.float64)
    unique_valid_counts = np.zeros(n, dtype=np.float64)

    if ranked_pred_iks is not None and len(ranked_pred_iks) != n:
        raise ValueError("Expected one ranked IK14 sequence per query")
    if true_iks is not None and len(true_iks) != n:
        raise ValueError("Expected one true IK14 per query")
    limit = max(ks, default=0)
    mces_targets = [k for k in ks if compute_mces_flag and k in mces_ks]
    mces_prefixes = []
    for i in range(n):
        t_smi = true_smiles[i]
        t_ik = true_iks[i] if true_iks is not None else inchikey14(t_smi)
        valid_ranked, seen = _valid_ranked(
            ranked_pred_smiles[i], None if ranked_pred_iks is None else ranked_pred_iks[i], limit,
        )
        if mces_targets:
            mces_prefixes.append(valid_ranked)
        unique_valid_counts[i] = len(seen)
        raw_hit[i] = t_ik in seen

        # Cache by SMILES, since distinct tautomers can share an IK14.
        similarities = []
        for p_smi, _ in valid_ranked:
            pair = (t_smi, p_smi)
            if p_smi == t_smi:
                value = 1.0
            elif tanimoto_pair_cache is not None and pair in tanimoto_pair_cache:
                value = tanimoto_pair_cache[pair]
            else:
                value = tanimoto_ecfp4(t_smi, p_smi, n_bits=2048)
                if tanimoto_pair_cache is not None:
                    tanimoto_pair_cache[pair] = value
            similarities.append(value)
        for k in ks:
            acc[k][i] = any(pik == t_ik for _, pik in valid_ranked[:k])
            tani[k][i] = max(similarities[:k], default=0.0)

    if mces_targets:
        pair_jobs: List[Tuple[int, int, str, str]] = []
        for i, valid_ranked in enumerate(mces_prefixes):
            t_smi = true_smiles[i]
            for k in mces_targets:
                topk = valid_ranked[:k]
                if not topk:
                    continue
                if any(p_smi == t_smi for p_smi, _ in topk):
                    mces[k][i] = 0.0
                    continue
                for p_smi, _ in topk:
                    pair_jobs.append((k, i, t_smi, p_smi))

        if pair_jobs:
            pmap = mces_pair_cache if mces_pair_cache is not None else {}
            uniq_pairs = list({(t, p) for _, _, t, p in pair_jobs if (t, p) not in pmap})
            if mces_workers > 1 and len(uniq_pairs) > 8:
                ctx = mp.get_context("spawn")
                with ctx.Pool(processes=min(mces_workers, len(uniq_pairs))) as pool:
                    dists = pool.map(_mces_pair_worker, uniq_pairs)
            else:
                dists = [_mces_pair_worker(pr) for pr in uniq_pairs]
            pmap.update(zip(uniq_pairs, dists))
            for k, i, t_s, p_s in pair_jobs:
                mces[k][i] = min(mces[k][i], pmap[(t_s, p_s)])

    out: Dict[str, float] = {
        "n_queries": float(n),
        "raw_hit_any": float(raw_hit.mean()) if n else 0.0,
        "mean_unique_valid": float(unique_valid_counts.mean()) if n else 0.0,
    }
    if raw_valid_counts is not None and raw_draw_budget:
        out["raw_validity"] = float(np.mean(raw_valid_counts) / raw_draw_budget)
    if raw_formula_match_counts is not None and raw_draw_budget:
        out["raw_formula_match"] = float(np.mean(raw_formula_match_counts) / raw_draw_budget)
    for k in ks:
        out[f"top{k}_acc"] = float(acc[k].mean()) if n else 0.0
        out[f"top{k}_tanimoto"] = float(tani[k].mean()) if n else 0.0
        if compute_mces_flag and k in mces_ks:
            out[f"top{k}_mces"] = float(mces[k].mean()) if n else INVALID_MCES_DISTANCE
    if clusters is not None and n > 0:
        ci_map = {
            "raw_hit_any": bootstrap_ci(raw_hit, n_resamples=ci_resamples, confidence=ci_confidence, clusters=clusters),
        }
        for k in ks:
            ci_map[f"top{k}_acc"] = bootstrap_ci(acc[k], n_resamples=ci_resamples, confidence=ci_confidence, clusters=clusters)
            ci_map[f"top{k}_tanimoto"] = bootstrap_ci(tani[k], n_resamples=ci_resamples, confidence=ci_confidence, clusters=clusters)
            if compute_mces_flag and k in mces_ks:
                ci_map[f"top{k}_mces"] = bootstrap_ci(mces[k], n_resamples=ci_resamples, confidence=ci_confidence, clusters=clusters)
        out["ci_95"] = ci_map
    return out


def evaluate_simulation_predictions(
    pred_mzs: Sequence[np.ndarray],
    pred_ints: Sequence[np.ndarray],
    true_mzs: Sequence[np.ndarray],
    true_ints: Sequence[np.ndarray],
    precursor_mzs: Sequence[float],
    clusters: Optional[Sequence[str]] = None,
    ci_confidence: float = 0.95,
    ci_resamples: int = 5000,
) -> Dict[str, object]:
    """Evaluate simulation predictions under BOTH precursor-retained (official) and precursor-removed."""
    n = len(true_mzs)
    cos_keep = np.zeros(n, dtype=np.float64)
    js_keep = np.zeros(n, dtype=np.float64)
    cos_noprec = np.zeros(n, dtype=np.float64)
    js_noprec = np.zeros(n, dtype=np.float64)
    empty_preds = 0

    for i in range(n):
        r1 = simulation_spectrum_metrics(
            pred_mzs[i], pred_ints[i], true_mzs[i], true_ints[i],
            precursor_mz=precursor_mzs[i], remove_precursor=False,
        )
        r2 = simulation_spectrum_metrics(
            pred_mzs[i], pred_ints[i], true_mzs[i], true_ints[i],
            precursor_mz=precursor_mzs[i], remove_precursor=True,
        )
        cos_keep[i] = r1["cosine"]
        js_keep[i] = r1["js_similarity"]
        cos_noprec[i] = r2["cosine"]
        js_noprec[i] = r2["js_similarity"]
        if r1["empty_prediction"]:
            empty_preds += 1

    out: Dict[str, object] = {
        "n_queries": float(n),
        "cosine": float(cos_keep.mean()) if n else 0.0,
        "js_similarity": float(js_keep.mean()) if n else 0.0,
        "cosine_no_precursor": float(cos_noprec.mean()) if n else 0.0,
        "js_no_precursor": float(js_noprec.mean()) if n else 0.0,
        "empty_prediction_rate": float(empty_preds / max(n, 1)),
    }
    if clusters is not None and n > 0:
        out["ci_95"] = {
            "cosine": bootstrap_ci(cos_keep, n_resamples=ci_resamples, confidence=ci_confidence, clusters=clusters),
            "js_similarity": bootstrap_ci(js_keep, n_resamples=ci_resamples, confidence=ci_confidence, clusters=clusters),
            "cosine_no_precursor": bootstrap_ci(cos_noprec, n_resamples=ci_resamples, confidence=ci_confidence, clusters=clusters),
        }
    return out
