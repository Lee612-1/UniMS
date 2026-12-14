"""Export Figure 4 data from a locked Known-F official test archive.

Use only trusted local .pt/.pkl archives. Atom and peak indices are zero-based.
Matched ions are model-supported hypotheses. Rescues describe a rank change
and do not establish which verifier caused it.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from rdkit import DataStructs
from rdkit.Chem import rdDepictor

from unims_v2.chem import canonical_formula, canonical_smiles, inchikey14, mol_formula, morgan_fp, normalize_formula
from unims_v2.constants import DEFAULT_DATA_ROOT, MZ_MAX
from unims_v2.data.manifests import save_json, sha256_file
from unims_v2.fragments import DH_SHIFTS, N_DH
from unims_v2.models.unims import load_unims2_checkpoint
from unims_v2.scripts.audit_provenance_and_parity import (
    FULL, RANKER, ar_slots, collision_energy, fixed_slots, load_archive,
)
from unims_v2.scripts.bench_single_gpu_latency import (
    MIN_INTENSITY, canonical_mol, forward_sim, predicted_peaks, prepare_sim, spectrum_inputs,
)
from unims_v2.scripts.eval_benchmark import _peak_intensity_features
from unims_v2.spectra import parse_peak_csv, simulation_reference_peaks, simulation_spectrum_metrics

TOLERANCE = .02


def eligible(queries, rows):
    for q, row in zip(queries, rows):
        ik = q["true_ik14"]
        full = fixed_slots(q["top10_smiles"])[0]
        ranker = fixed_slots(q.get("ranker_top10_smiles", []))[0]
        solved = [name for name, s in ((FULL, full), (RANKER, ranker)) if inchikey14(s) == ik]
        if not solved or row["adduct"].strip() not in ("[M+H]+", "[M+Na]+"):
            continue
        mol = canonical_mol(row["smiles"])
        if not 14 <= mol.GetNumHeavyAtoms() <= 30:
            continue
        if normalize_formula(row["formula"]) != mol_formula(mol):
            raise ValueError(f"Formula mismatch for {q['identifier']}")
        mz, it = parse_peak_csv(row["mzs"], row["intensities"])
        if not 6 <= len(mz) <= 35 or not ((mz > 0) & (mz < MZ_MAX) & (it > 0) & np.isfinite(it)).all():
            continue
        ar = ar_slots(q)[0]
        ar_ik = inchikey14(ar)
        rescued = bool(ar_ik and ar_ik != ik)
        isomer = rescued and mol_formula(ar) == mol_formula(mol)
        yield dict(row=row, mol=mol, true_ik14=ik, solved_by=solved, ar_top1_smiles=ar,
                   rescued=rescued, isomer_rescue=isomer)


def diverse_order(candidates):
    """Prefer isomer rescues, then maximize minimum ECFP4 distance."""
    remaining = list(candidates)
    fps = {}
    distances = {}
    for case in remaining:
        ik = case["true_ik14"]
        if ik not in fps:
            fps[ik] = morgan_fp(case["mol"], n_bits=2048, as_numpy=False)
            distances[ik] = 1.
    while remaining:
        index = max(range(len(remaining)), key=lambda i: (
            remaining[i]["isomer_rescue"], remaining[i]["rescued"], distances[remaining[i]["true_ik14"]]))
        case = remaining.pop(index)
        yield case
        selected = fps[case["true_ik14"]]
        for ik, score in zip(fps, DataStructs.BulkTanimotoSimilarity(selected, list(fps.values()))):
            distances[ik] = min(distances[ik], 1. - score)


def matches(mol, frags, ion, values, mz):
    """Top predicted non-parent ion per experimental peak within 20 mDa."""
    masses, feasible = ion
    keep = feasible & (values > MIN_INTENSITY) & (frags.cut_depths[:, None] > 0)
    found = []
    for peak, observed in enumerate(mz):
        hit = keep & (np.abs(masses - observed) <= TOLERANCE)
        if not hit.any():
            continue
        f, c = np.unravel_index(np.where(hit, values, -1.).argmax(), masses.shape)
        atoms = np.flatnonzero(frags.masks[f]).tolist()
        counts = Counter(mol.GetAtomWithIdx(a).GetSymbol() for a in atoms)
        shift = int(DH_SHIFTS[c % N_DH])
        counts["H"] += int(frags.base_h_counts[f]) + shift
        neutral = canonical_formula(counts) if counts["H"] >= 0 else None
        carrier = "H" if c < N_DH else "Na"
        counts[carrier] += 1
        predicted = float(masses[f, c])
        error = predicted - float(observed)
        found.append(dict(peak_index=peak, exp_mz=float(observed), pred_mz=predicted,
                          pred_intensity=float(values[f, c]), frag_atoms=atoms, fragment_index=int(f),
                          cut_depth=int(frags.cut_depths[f]), delta_h=shift, ion_channel=int(c),
                          adduct=f"[M+{carrier}]+", subformula=neutral, ion_formula=canonical_formula(counts) + "+",
                          error_mda=error * 1000., error_ppm=error * 1e6 / observed))
    return sorted(found, key=lambda x: -x["pred_intensity"])


def extract(model, device, case):
    row, mol = case["row"], case["mol"]
    inputs, kwargs, mz, it = spectrum_inputs(row, model, device, known=True)
    order = np.argsort(mz)
    peaks = np.column_stack([mz[order], it[order] / it.max()])
    prec = float(row["precursor_mz"])
    mols = [mol]
    if case["rescued"]:
        mols.append(canonical_mol(case["ar_top1_smiles"]))
    batch = prepare_sim(mols, row, model, device)
    predictions = forward_sim(model, batch).float().cpu().numpy()
    ref = simulation_reference_peaks(mz, it)

    def diagnostics(i):
        pm, pi = predicted_peaks(batch.ions[i], predictions[i])
        cosine = simulation_spectrum_metrics(pm, pi, mz, it)["cosine"]
        return dict(sim_cosine=float(cosine), **_peak_intensity_features(pm, pi, *ref, prec))

    truth = diagnostics(0)
    decoy = None
    contrast = False
    if case["rescued"]:
        decoy = dict(smiles=case["ar_top1_smiles"], **diagnostics(1))
        contrast = (decoy["sim_cosine"] < truth["sim_cosine"]
                    and decoy["unexplained_exp_int"] > truth["unexplained_exp_int"])

    # Use the retrieval trunk without simulation conditioning or FP LoRA.
    # project_mol is the atom projection in this version of MaxSimRetrievalHead.
    spec = model.encode_spectrum(*inputs, **kwargs, for_fp=False)
    head = model.retrieval_head
    peak_z = head.project_spec(spec["peak_emb"], inputs[2])[0, 1:]  # strip synthetic precursor token
    h_atom, _ = model.encode_molecule(**batch.graphs, for_sim=False)
    project_atom = head.project_atom if hasattr(head, "project_atom") else head.project_mol
    atom_z = project_atom(h_atom, batch.graphs["atom_mask"])[0, :mol.GetNumAtoms()]
    matrix = peak_z @ atom_z.T
    if len(matrix) != len(peaks) or not torch.isfinite(matrix).all():
        raise ValueError("Invalid peak/atom projection")
    rdDepictor.Compute2DCoords(mol)
    frags = batch.fragments[0]
    fragments = matches(mol, frags, batch.ions[0], predictions[0, :len(frags.masks)], peaks[:, 0])
    return dict(identifier=row["identifier"], true_ik14=case["true_ik14"], solved_by=case["solved_by"],
                rescued=case["rescued"], isomer_rescue=case["isomer_rescue"], forward_contrast=contrast,
                ar_top1_smiles=case["ar_top1_smiles"], ar_decoy=decoy, **truth,
                canonical_smiles=canonical_smiles(mol, isomeric=False), formula=mol_formula(mol),
                adduct=row["adduct"], collision_energy=collision_energy(row),
                instrument=row.get("instrument_type") or row.get("instrument"), precursor_mz=prec,
                n_heavy=mol.GetNumHeavyAtoms(), atom_symbols=[a.GetSymbol() for a in mol.GetAtoms()],
                atom_coords=mol.GetConformer().GetPositions()[:, :2].tolist(),
                bonds=[[b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondTypeAsDouble()] for b in mol.GetBonds()],
                n_exp_peaks=len(peaks), experimental_peaks=peaks.tolist(),
                matched_fragments=fragments, maxsim_matrix=matrix.cpu().tolist())


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=Path(DEFAULT_DATA_ROOT))
    ap.add_argument("--massspecgym-tsv", "--msgym-tsv", type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-cases", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.n_cases < 1:
        ap.error("--n-cases must be positive")
    tsv = args.massspecgym_tsv or args.data_root / "msgym/MassSpecGym1.5.tsv"
    data, rows = load_archive(args.candidates, tsv, required_fold="test")
    digest = sha256_file(args.ckpt)
    if data.get("known_formula") is not True or data.get("ckpt_sha256") != digest:
        raise ValueError("Expected a Known-F archive locked to this checkpoint SHA-256")
    candidates = list(eligible(data["queries"], rows))
    del data
    device = torch.device(args.device)
    model = load_unims2_checkpoint(args.ckpt, device)[0]
    selected, fallback = {}, {}
    for case in diverse_order(candidates):
        ik = case["true_ik14"]
        if ik in selected:
            continue
        if not case["isomer_rescue"] and len(selected) + len(fallback) >= args.n_cases:
            break
        result = extract(model, device, case)
        if result["isomer_rescue"] and result["forward_contrast"] and result["matched_fragments"]:
            selected[ik] = result
            fallback.pop(ik, None)
            if len(selected) == args.n_cases:
                break
        elif ik not in fallback or (not fallback[ik]["matched_fragments"] and result["matched_fragments"]):
            fallback[ik] = result
    cases = [*selected.values(), *fallback.values()][:args.n_cases]
    report = dict(ckpt_sha256=digest, archive_sha256=sha256_file(args.candidates),
                  massspecgym_sha256=sha256_file(tsv), fold="test", known_formula=True,
                  n_eligible=len(candidates), n_requested=args.n_cases, n_cases=len(cases),
                  n_confirmed_isomer_contrasts=len(selected), sim_max_cuts=3, sim_max_frags=model.cfg.sim_max_frags,
                  selection="isomer rescues with matched ions and both forward contrasts first, then solved examples",
                  index_base=0, match_tolerance_da=TOLERANCE, error_sign="predicted minus experimental",
                  peak_columns=["mz", "rel_intensity"], bond_columns=["u", "v", "order"],
                  unexplained_exp_int_definition="unmatched major peaks (>5% of non-precursor TIC), fraction of that TIC",
                  cases=cases)
    save_json(report, args.out)
    return report


if __name__ == "__main__":
    main()
