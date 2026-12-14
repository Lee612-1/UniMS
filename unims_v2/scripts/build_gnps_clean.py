"""Build strictly audited Zero-Leakage High-Resolution GNPS TSV (Orbitrap/QTOF/FT, [M+H]+/[M+Na]+).

Excludes 100% of BOTH supplied and RDKit-derived InChIKey-14s from:
  - MassSpecGym v1.5 val + test (`holdout_inchikey14.txt`)
  - NPLIB1 test (`nplib1_test.parquet`)
  - External zero-shot benchmarks (`pairs_msnlib.tsv`, `pairs_massbank.tsv`)

Outputs exact MassSpecGym1.5-compatible TSV columns (`identifier, mzs, intensities, smiles,
inchikey, formula, precursor_mz, adduct, instrument_type, collision_energy, fold, simulation_challenge`)
plus `.audit.json` proving `overlap_with_holdout == 0`!
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Dict, Set

csv.field_size_limit(10_000_000)

from rdkit import Chem, RDLogger

from unims_v2.chem import inchikey14, mol_formula, mol_from_smiles
from unims_v2.constants import DEFAULT_DATA_ROOT, DEFAULT_WORKSPACE, normalize_instrument
from unims_v2.data.manifests import assert_zero_leakage, save_json
from unims_v2.scripts.build_scaling_corpus import _collect_all_holdout_iks

RDLogger.DisableLog("rdApp.*")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ws = Path(args.workspace)
    dr = Path(args.data_root)
    out_path = Path(args.out) if args.out else (ws / "data_cache/gnps_hires_datasafe.tsv")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    hold_iks, hold_counts = _collect_all_holdout_iks(ws, dr)
    src_path = dr / "corpus/pairs_gnps.tsv"
    if not src_path.exists():
        raise FileNotFoundError(f"Missing {src_path}")

    cols = [
        "identifier", "mzs", "intensities", "smiles", "inchikey", "formula",
        "precursor_mz", "adduct", "instrument_type", "collision_energy", "fold", "simulation_challenge",
    ]
    kept_iks: Set[str] = set()
    kept_rows = 0
    total_rows = 0
    tmp = out_path.with_suffix(".tsv.tmp")

    with open(src_path, "r", encoding="utf-8", errors="ignore") as fin, open(tmp, "w", encoding="utf-8", newline="") as fout:
        rdr = csv.DictReader(fin, delimiter="\t")
        wtr = csv.DictWriter(fout, fieldnames=cols, delimiter="\t")
        wtr.writeheader()
        for r in rdr:
            total_rows += 1
            ad = (r.get("adduct") or "").strip()
            if ad not in ("[M+H]+", "[M+Na]+"):
                continue
            ins_raw = (r.get("instrument") or r.get("instrument_type") or "").strip()
            ins = normalize_instrument(ins_raw)
            if ins not in ("orbitrap", "qtof", "ft"):
                continue
            ik_sup = (r.get("inchikey") or r.get("inchikey14") or "").strip()[:14]
            if ik_sup and ik_sup in hold_iks:
                continue
            smi = (r.get("smiles") or "").strip()
            if not smi:
                continue
            m = mol_from_smiles(smi)
            if m is None or m.GetNumHeavyAtoms() < 4 or m.GetNumHeavyAtoms() > 96:
                continue
            if len(Chem.GetMolFrags(m)) > 1:
                continue
            ik = inchikey14(m)
            if not ik or ik in hold_iks:
                continue
            pmz_s = (r.get("precursor_mz") or "").strip()
            try:
                pmz = float(pmz_s)
            except ValueError:
                continue
            if not (50.0 <= pmz <= 1005.0):
                continue
            mzs = (r.get("mzs") or "").strip()
            ints = (r.get("intensities") or "").strip()
            if not mzs or not ints or mzs.count(",") < 2:
                continue
            fm = (r.get("formula") or "").strip() or mol_formula(m)
            if not fm:
                continue
            ce_s = (r.get("collision_energy") or "").strip()
            if ce_s in ("NA", "nan", "None"):
                ce_s = ""
            csmi = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
            kept_rows += 1
            kept_iks.add(ik)
            wtr.writerow({
                "identifier": f"GNPS_CLEAN_{kept_rows:07d}",
                "mzs": mzs,
                "intensities": ints,
                "smiles": csmi,
                "inchikey": ik,
                "formula": fm,
                "precursor_mz": f"{pmz:.6f}",
                "adduct": ad,
                "instrument_type": ins_raw,
                "collision_energy": ce_s,
                "fold": "train",
                "simulation_challenge": "True",
            })

    assert_zero_leakage(kept_iks, hold_iks, context=f"build_gnps_clean({out_path.name})")
    tmp.replace(out_path)
    audit = {
        "out_path": str(out_path),
        "total_scanned": total_rows,
        "kept_spectra": kept_rows,
        "kept_unique_ik14": len(kept_iks),
        "holdout_counts": hold_counts,
        "overlap_with_holdout": len(kept_iks & hold_iks),
        "elapsed_sec": time.perf_counter() - t0,
    }
    save_json(audit, out_path.with_suffix(".audit.json"))
    print(f"[BuildGNPS] Kept {kept_rows:,} high-res zero-leakage spectra ({len(kept_iks):,} unique IKs) in {audit['elapsed_sec']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
