"""Build & audit strictly leak-free train-only PubChem hard decoy cache on SSD."""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from unims_v2.constants import DEFAULT_DATA_ROOT, DEFAULT_WORKSPACE
from unims_v2.data.datasets import build_clean_train_pubchem_decoys
from unims_v2.data.manifests import load_massspecgym_tsv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.perf_counter()
    data_root = Path(args.data_root)
    cache_dir = Path(args.workspace) / "data_cache"
    rows = load_massspecgym_tsv(data_root / "msgym" / "MassSpecGym1.5.tsv")
    train_rows = [r for r in rows if r["fold"].strip() == "train"]
    holdout_iks = set((cache_dir / "holdout_inchikey14.txt").read_text().splitlines())
    mass_cands = json.loads((data_root / "msgym" / "MassSpecGym1.5_retrieval_candidates_mass.json").read_text())
    form_cands = json.loads((data_root / "msgym" / "MassSpecGym1.5_retrieval_candidates_formula.json").read_text())

    cp = cache_dir / "train_pubchem_decoys_clean.pkl"
    decoys = build_clean_train_pubchem_decoys(
        train_rows, mass_cands, form_cands, holdout_iks, cache_path=cp, workers=args.workers
    )
    with open(cp, "rb") as f:
        meta = pickle.load(f)
    f_lens = [len(v["formula"]) for v in decoys.values()]
    m_lens = [len(v["mass"]) for v in decoys.values()]
    print(f"[PubChemDecoys] Built in {time.perf_counter()-t0:.1f}s -> {cp} ({cp.stat().st_size/1e6:.1f} MB)")
    print(f"[PubChemDecoys] Train SMILES covered: {len(decoys)}")
    print(f"[PubChemDecoys] Unique clean decoy IKs: {meta['n_unique_kept_iks']:,}")
    print(f"[PubChemDecoys] Holdout (val+test) decoy hits caught & stripped: {meta['n_removed_holdout_hits']:,}")
    print(f"[PubChemDecoys] Formula decoys/mol: median={np.median(f_lens):.0f}, mean={np.mean(f_lens):.1f}, pct>=10={100*np.mean([x>=10 for x in f_lens]):.1f}%")
    print(f"[PubChemDecoys] Mass decoys/mol:    median={np.median(m_lens):.0f}, mean={np.mean(m_lens):.1f}, pct>=10={100*np.mean([x>=10 for x in m_lens]):.1f}%")


if __name__ == "__main__":
    main()
