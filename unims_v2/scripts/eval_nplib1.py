"""External Natural-Product Benchmark Evaluator (NPLIB1 / CANOPUS) with Strict Fail-Closed Overlap Auditing.

Codex Gate 3 Audited Hygiene:
  - Fails closed if ANY required pretraining TSV, extra corpus TSV, or synthetic `.pt` shard is missing or
    contains malformed/missing 14-char InChIKeys or shard length mismatches; recomputes IK14 from SMILES
    for any MassSpecGym train row missing a valid `inchikey` column!
  - Verifies that `nplib1_test.parquet` entries are `[M+H]+` AND that `formula_mass_no_adduct` matches
    `precursor_mz` protonated ion convention (records exact input, rejected, and scored counts!).
  - Generates predictions ONCE per unique molecule with deterministic per-query seeding (`base_seed`), then
    aggregates into ALL THREE audited cohorts with 95% molecule-cluster bootstrap CIs:
      1. `strictly_unseen_zero_shot`: absent from MassSpecGym train AND all pretraining TSVs AND all synthetic shards.
      2. `unseen_msg_train`: absent from MassSpecGym train.
      3. `all_nplib1_test`: full NPLIB1 test set (with exact overlap disclosure).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

from unims_v2.chem import inchikey14, mol_formula, mol_from_smiles, normalize_formula
from unims_v2.constants import (
    ADDUCT_TO_ID,
    ADDUCT_UNK_ID,
    DEFAULT_DATA_ROOT,
    DEFAULT_WORKSPACE,
    INSTRUMENT_UNK_ID,
    ce_to_bin,
)
from unims_v2.data.manifests import load_massspecgym_tsv, save_json
from unims_v2.evaluator import bootstrap_ci
from unims_v2.fragments import extract_fragments, fragment_ion_masses
from unims_v2.models.ar_decoder import compute_vocab_paren_tables
from unims_v2.models.mol_encoder import collate_mol_graphs, featurize_mol_graph
from unims_v2.models.unims import UniMS2, load_unims2_checkpoint
from unims_v2.scripts.eval_ar_multiband import _fit_train_active_bit_rule, _rank_and_eval, generate_and_score_panel
from unims_v2.scripts.eval_benchmark import run_closed_loop_denovo
from unims_v2.spectra import simulation_spectrum_metrics
from unims_v2.tokenizer import SafeBPETokenizer


def _is_valid_ik14(s: str) -> bool:
    return len(s) == 14 and s.isalpha() and s.isupper()


def _load_corpus_iks_strict(path: Path) -> Set[str]:
    """Fail-closed reader for audited TSV corpus files (recomputes IK14 from SMILES if needed, raises on malformed!)."""
    if not path.exists():
        raise FileNotFoundError(f"Required audited corpus file missing for overlap check: {path}")
    iks: Set[str] = set()
    n_rows = 0
    with open(path, "r", encoding="utf-8") as f:
        rdr = csv.DictReader(f, delimiter="\t")
        if rdr.fieldnames is None or ("inchikey14" not in rdr.fieldnames and "smiles" not in rdr.fieldnames):
            raise ValueError(f"Audited corpus {path} missing required 'inchikey14'/'smiles' columns!")
        for i, row in enumerate(rdr):
            n_rows += 1
            ik = (row.get("inchikey14") or "").strip()
            if not _is_valid_ik14(ik):
                smi = (row.get("smiles") or row.get("safe") or "").strip()
                ik = inchikey14(smi) or ""
            if not _is_valid_ik14(ik):
                raise ValueError(f"Audited corpus {path} row {i} has unresolved inchikey14 (fail-closed)!")
            iks.add(ik)
    if n_rows == 0 or not iks:
        raise ValueError(f"Audited corpus {path} yielded 0 valid inchikey14 entries!")
    return iks


def _load_synth_shard_iks_strict(paths: List[Path]) -> Set[str]:
    """Fail-closed reader for synthetic `.pt` shards verifying length alignment and 100% valid 14-char IK14s."""
    iks: Set[str] = set()
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Required synthetic shard missing for overlap audit: {p}")
        obj = torch.load(p, map_location="cpu", weights_only=False)
        shard_iks = obj.get("inchikey14")
        shard_smis = obj.get("smiles")
        if not shard_iks:
            raise ValueError(f"Synthetic shard {p} missing 'inchikey14' list!")
        if shard_smis is not None and len(shard_smis) != len(shard_iks):
            raise ValueError(f"Synthetic shard {p} length mismatch: smiles={len(shard_smis)} vs inchikey14={len(shard_iks)}!")
        for idx, ik in enumerate(shard_iks):
            s = str(ik).strip()
            if not _is_valid_ik14(s):
                raise ValueError(f"Synthetic shard {p} entry {idx} has malformed inchikey14={s!r} (fail-closed)!")
            iks.add(s)
    return iks


def _parquet_to_msg_rows(df: pd.DataFrame) -> Tuple[List[Dict[str, str]], Dict[str, object]]:
    """Convert NPLIB1 parquet rows to MassSpecGym schema, verifying [M+H]+ protonated ion mass convention."""
    out: List[Dict[str, str]] = []
    rejected_empty = 0
    prec_diffs: List[float] = []
    for i, row in df.iterrows():
        ad = str(row.get("adduct") or "").strip()
        if ad != "[M+H]+":
            raise ValueError(f"Unsupported NPLIB1 adduct {ad!r} at row {i}: only verified for [M+H]+!")
        smi = str(row["smiles"]).strip()
        pf = row["peak_formula"]
        mzs = np.asarray(pf["formula_mass_no_adduct"], dtype=np.float64)
        ints = np.asarray(pf["inten"], dtype=np.float64)
        if len(mzs) == 0 or len(mzs) != len(ints):
            rejected_empty += 1
            continue
        prec = float(row["precursor_mz"])
        # Verify protonated ion m/z convention: closest peak to precursor_mz (when precursor is present) should be within ~0.02 Da, NOT ~1.007 Da!
        min_d = float(np.min(np.abs(mzs - prec)))
        if min_d < 1.5:
            prec_diffs.append(min_d)
        supplied = row.get("formula")
        formula = "" if pd.isna(supplied) else (normalize_formula(str(supplied)) or "")
        ce = row.get("collision_energy")
        ce_s = "" if pd.isna(ce) else str(float(ce))
        out.append(
            {
                "identifier": str(row.get("identifier") or f"NPLIB1_{i}"),
                "smiles": smi,
                "formula": formula or mol_formula(smi),
                "inchikey": str(row.get("inchikey") or ""),
                "precursor_mz": str(prec),
                "adduct": ad,
                "instrument_type": "",
                "collision_energy": ce_s,
                "mzs": ",".join(f"{x:.6f}" for x in mzs),
                "intensities": ",".join(f"{x:.6f}" for x in ints),
            }
        )
    if not prec_diffs:
        raise ValueError("NPLIB1 mass convention check FAILED: 0 spectra had any peak within 1.5 Da of precursor_mz!")
    med_prec_err = float(np.median(prec_diffs))
    if med_prec_err > 0.05:
        raise ValueError(f"NPLIB1 mass convention check FAILED: median |mz - precursor_mz| = {med_prec_err:.4f} Da (> 0.05 Da)!")
    stats = {
        "n_input_rows": int(len(df)),
        "n_rejected_empty_or_mismatch": int(rejected_empty),
        "n_valid_rows": int(len(out)),
        "median_precursor_mz_abs_diff_da": med_prec_err,
    }
    return out, stats


@torch.no_grad()
def evaluate_nplib1_simulation(
    model: UniMS2,
    rows: List[Dict[str, str]],
    device: torch.device,
) -> Dict[str, object]:
    """Evaluate internal forward exact-mass simulation on [M+H]+ NPLIB1 spectra with 95% IK14 cluster CIs."""
    cos_list, js_list, nprec_list, clusters = [], [], [], []
    mc_cuts = int(getattr(model.cfg, "sim_max_cuts", 2))
    mc_frags = int(getattr(model.cfg, "sim_max_frags", 192))
    for i, r in enumerate(rows):
        mol = mol_from_smiles(r["smiles"])
        if mol is None:
            continue
        cmol = Chem.MolFromSmiles(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False))
        if cmol is None or cmol.GetNumAtoms() == 0:
            continue
        g = featurize_mol_graph(cmol)
        fr = extract_fragments(cmol, max_cuts=mc_cuts, max_fragments=mc_frags)
        ad_str = r["adduct"]
        if ad_str != "[M+H]+":
            raise ValueError(f"Unexpected adduct in NPLIB1 simulation: {ad_str!r}")
        ion_m, feas = fragment_ion_masses(fr, adduct="[M+H]+")

        gb = {k: v.to(device) for k, v in collate_mol_graphs([g]).items()}
        fl, al = len(fr.cut_depths), fr.n_atoms
        fm = torch.from_numpy(fr.masks).unsqueeze(0).to(device)
        fv = torch.ones((1, fl), dtype=torch.bool, device=device)
        fd = torch.from_numpy(fr.cut_depths.astype(np.int64)).unsqueeze(0).to(device)
        bm = fr.base_masses.astype(np.float32)
        pm = float(bm[0])
        fmn = torch.from_numpy((bm / 1005.0).astype(np.float32)).unsqueeze(0).to(device)
        fmf = torch.from_numpy((bm / max(pm, 1.0)).astype(np.float32)).unsqueeze(0).to(device)
        faf = torch.from_numpy((fr.atom_counts / max(al, 1)).astype(np.float32)).unsqueeze(0).to(device)
        fip = torch.zeros((1, fl), dtype=torch.float32, device=device)
        fip[0, 0] = 1.0
        feas_t = torch.from_numpy(feas).unsqueeze(0).to(device)

        ad_t = torch.tensor([ADDUCT_TO_ID.get(ad_str, ADDUCT_UNK_ID)], device=device)
        in_t = torch.tensor([INSTRUMENT_UNK_ID], device=device)
        ce_v = float(r["collision_energy"]) if r["collision_energy"] else None
        ce_t = torch.tensor([ce_to_bin(ce_v)], device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ha, hg = model.encode_molecule(**gb, adduct_id=ad_t, inst_id=in_t, ce_bin=ce_t)
            pi = model.sim_head(
                ha, hg, fm, fv, fd, fmn, fmf, faf, fip, ad_t, in_t, ce_t, feas_t,
                atom_mask=gb["atom_mask"], bond_mat=gb["bond_mat"], atomic_nums=gb["atomic_nums"],
            )[0].cpu().numpy()

        keep = feas & (pi > 1e-4) & (ion_m >= 0.0) & (ion_m < 1005.0)
        pred_mz = ion_m[keep].astype(np.float32) if keep.any() else np.empty(0, dtype=np.float32)
        pred_in = pi[keep].astype(np.float64) if keep.any() else np.empty(0, dtype=np.float64)
        exp_mz = np.fromstring(r["mzs"], sep=",", dtype=np.float64)
        exp_in = np.fromstring(r["intensities"], sep=",", dtype=np.float64)
        prec = float(r["precursor_mz"])
        met = simulation_spectrum_metrics(pred_mz, pred_in, exp_mz, exp_in, precursor_mz=prec, remove_precursor=False)
        met_np = simulation_spectrum_metrics(pred_mz, pred_in, exp_mz, exp_in, precursor_mz=prec, remove_precursor=True)
        cos_list.append(float(met["cosine"]))
        js_list.append(float(met["js_similarity"]))
        nprec_list.append(float(met_np["cosine"]))
        clusters.append(inchikey14(cmol) or f"NP_{i}")

    return {
        "n_spectra": len(cos_list),
        "cosine": float(np.mean(cos_list)) if cos_list else 0.0,
        "js_similarity": float(np.mean(js_list)) if js_list else 0.0,
        "cosine_no_precursor": float(np.mean(nprec_list)) if nprec_list else 0.0,
        "ci_95": (
            {
                "cosine": bootstrap_ci(cos_list, n_resamples=5000, confidence=0.95, clusters=clusters),
                "js_similarity": bootstrap_ci(js_list, n_resamples=5000, confidence=0.95, clusters=clusters),
                "cosine_no_precursor": bootstrap_ci(nprec_list, n_resamples=5000, confidence=0.95, clusters=clusters),
            }
            if cos_list else {}
        ),
    }


def _slice_panel(panel: Dict[str, object], idxs: List[int]) -> Dict[str, object]:
    return {
        "trues": [panel["trues"][i] for i in idxs],
        "cand_tables": [panel["cand_tables"][i] for i in idxs],
        "raw_valid_cnts": [panel["raw_valid_cnts"][i] for i in idxs],
        "raw_form_cnts": [panel["raw_form_cnts"][i] for i in idxs],
        "total_draws": panel["total_draws"],
        "unk_form_recall": 1.0,
        "elapsed_sec": panel["elapsed_sec"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--parquet", type=str, default="data_cache/nplib1/nplib1_test.parquet")
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--extra-corpus-tsvs", nargs="*", default=[], help="Any extra pretraining TSVs to include in strict-unseen audit")
    ap.add_argument("--draws", type=int, default=512)
    ap.add_argument("--denovo-weights", type=str, default="1.5,1.0,1.0,0.4,1.0", help="Frozen 5-signal weights from MassSpecGym val")
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--modes", nargs="+", default=["open_loop"])
    ap.add_argument("--include-all-test", action="store_true", help="Also score all_nplib1_test (explicitly annotated with MSG-train overlap!)")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ws = Path(args.workspace)
    data_root = Path(args.data_root)

    model, ck = load_unims2_checkpoint(args.ckpt, device)
    rep_mode = ck.get("repr", "smiles")
    strict_smiles = (rep_mode == "smiles")
    tok = SafeBPETokenizer.load(ws / "data_cache" / ("smiles_bpe_2048.json" if strict_smiles else "safe_bpe_2048.json"))

    # Fail-closed overlap audit against MassSpecGym train + ALL pretraining TSVs + ALL synthetic .pt shards!
    msg_rows = load_massspecgym_tsv(data_root / "msgym/MassSpecGym1.5.tsv")
    msg_train_rows = [r for r in msg_rows if r["fold"].strip() == "train"]
    msg_train_iks: Set[str] = set()
    for i, r in enumerate(msg_train_rows):
        ik = (r.get("inchikey") or "").strip()[:14]
        if not _is_valid_ik14(ik):
            ik = inchikey14(r["smiles"].strip()) or ""
        if not _is_valid_ik14(ik):
            raise ValueError(f"MassSpecGym train row {i} has unresolved inchikey14 (fail-closed)!")
        msg_train_iks.add(ik)

    corpus_paths = [
        ws / "data_cache/mols_2.5M_datasafe.tsv",
        ws / "data_cache/coconut_datasafe_tani070.tsv",
    ] + [Path(p) for p in (args.extra_corpus_tsvs or []) if p]
    tsv_iks: Set[str] = set()
    for cp in corpus_paths:
        tsv_iks |= _load_corpus_iks_strict(cp)

    shard_iks = _load_synth_shard_iks_strict([
        ws / "data_cache/synth_v3_2.5m_shard0.pt",
        ws / "data_cache/synth_v3_2.5m_shard1.pt",
        ws / "data_cache/synth_v3_2.5m_shard2.pt",
        ws / "data_cache/synth_v3_coconut_full.pt",
    ])
    all_seen_iks = msg_train_iks | tsv_iks | shard_iks

    df = pd.read_parquet(args.parquet)
    all_rows, parse_stats = _parquet_to_msg_rows(df)
    unseen_msg_rows, strictly_unseen_rows = [], []
    uniq_all, uniq_unseen_msg, uniq_strict = set(), set(), set()
    for r in all_rows:
        ik = inchikey14(r["smiles"])
        if not ik:
            raise ValueError(f"NPLIB1 test row {r['identifier']} has invalid SMILES (fail-closed)!")
        uniq_all.add(ik)
        if ik not in msg_train_iks:
            unseen_msg_rows.append(r)
            uniq_unseen_msg.add(ik)
        if ik not in all_seen_iks:
            strictly_unseen_rows.append(r)
            uniq_strict.add(ik)

    overlap_audit = {
        "parse_stats": parse_stats,
        "audited_corpora": [str(p) for p in corpus_paths],
        "total_spectra": len(all_rows),
        "total_unique_ik14": len(uniq_all),
        "overlap_msg_train_ik14": len(uniq_all & msg_train_iks),
        "overlap_pretrain_or_synth_ik14": len(uniq_all & (tsv_iks | shard_iks)),
        "unseen_msg_train_spectra": len(unseen_msg_rows),
        "unseen_msg_train_unique_ik14": len(uniq_unseen_msg),
        "strictly_unseen_all_spectra": len(strictly_unseen_rows),
        "strictly_unseen_all_unique_ik14": len(uniq_strict),
    }
    print("[NPLIB1 Fail-Closed Overlap Audit]", json.dumps(overlap_audit, indent=2), flush=True)

    eval_groups = [
        ("strictly_unseen_zero_shot", strictly_unseen_rows),
        ("unseen_msg_train", unseen_msg_rows),
    ]
    if args.include_all_test:
        eval_groups.append(("all_nplib1_test", all_rows))

    use_ar = bool(model.cfg.use_ar_decoder)
    full_panel = None
    ik_to_panel_idx: Dict[str, int] = {}
    if use_ar:
        bit_a, bit_b = _fit_train_active_bit_rule(msg_train_rows)
        v_atoms = torch.from_numpy(tok.compute_vocab_heavy_atom_table()).to(device)
        pd_np, pm_np = compute_vocab_paren_tables(tok)
        p_delta = torch.from_numpy(pd_np).to(device)
        p_min = torch.from_numpy(pm_np).to(device)
        w5_parts = [float(x.strip()) for x in args.denovo_weights.split(",") if x.strip()]
        if len(w5_parts) != 5:
            raise ValueError(f"Expected 5 weights in --denovo-weights, got {w5_parts}")
        w5 = (w5_parts[0], w5_parts[1], w5_parts[2], w5_parts[3], w5_parts[4])

        # Generate ONCE per unique molecule across all requested cohorts (zero stochastic regeneration drift!)
        req_rows = all_rows if args.include_all_test else unseen_msg_rows
        uniq_master: List[Dict[str, str]] = []
        for r in req_rows:
            ik = inchikey14(r["smiles"])
            if ik and ik not in ik_to_panel_idx:
                ik_to_panel_idx[ik] = len(uniq_master)
                uniq_master.append(r)
        if uniq_master:
            print(f"[NPLIB1] Generating ONCE for {len(uniq_master)} unique molecules (draws={args.draws}, seed={args.seed})...", flush=True)
            full_panel = generate_and_score_panel(
                model, tok, uniq_master, device, v_atoms, p_delta, p_min, bit_a, bit_b,
                total_draws=args.draws, known_formula=True, temperature=args.temperature, base_seed=args.seed,
            )

    report: Dict[str, object] = {
        "ckpt": args.ckpt,
        "use_ar_decoder": use_ar,
        "seed": args.seed,
        "draws": args.draws,
        "overlap_audit": overlap_audit,
        "subsets": {},
    }
    for sub_name, sub_rows in eval_groups:
        if not sub_rows:
            continue
        t0 = time.perf_counter()
        sim_res = evaluate_nplib1_simulation(model, sub_rows, device)
        print(f"[NPLIB1 {sub_name}] Sim ({sim_res['n_spectra']} specs): Cos={sim_res['cosine']:.4f} JS={sim_res['js_similarity']:.4f} noPrec={sim_res['cosine_no_precursor']:.4f}", flush=True)
        seen_ik, uniq_rows, sub_idxs = set(), [], []
        for r in sub_rows:
            ik = inchikey14(r["smiles"])
            if ik and ik not in seen_ik:
                seen_ik.add(ik)
                uniq_rows.append(r)
                if ik in ik_to_panel_idx:
                    sub_idxs.append(ik_to_panel_idx[ik])
        dn_res = {}
        if use_ar and full_panel is not None:
            sub_panel = _slice_panel(full_panel, sub_idxs)
            for name, w in (
                ("1_ar_logp_only", (0.0, 0.0, 0.0, 0.0, 1.0)),
                ("5_full_unified_5signal", w5),
            ):
                ev = _rank_and_eval(sub_panel, w, compute_mces_flag=True, with_ci=(name == "5_full_unified_5signal"))
                dn_res[name] = {"weights": list(w), "metrics": ev}
                print(
                    f"  [NPLIB1 {sub_name} | {name:24s}] ({len(uniq_rows)} mols) Top1={100*ev['top1_acc']:.2f}% "
                    f"Top10={100*ev['top10_acc']:.2f}% RawHit={100*ev['raw_hit_any']:.2f}% "
                    f"Tani={ev['top1_tanimoto']:.4f} MCES={ev['top1_mces']:.2f} "
                    f"Valid={100*ev['raw_validity']:.1f}% Form={100*ev['raw_formula_match']:.1f}%",
                    flush=True,
                )
        else:
            r0_cache: Dict = {}
            for mode in args.modes:
                ev = run_closed_loop_denovo(
                    model, tok, uniq_rows, device, mode=mode,
                    total_draws=args.draws, n_steps=(None if strict_smiles else 32),
                    use_live_peaks=model.cfg.use_live_peaks, known_formula=True,
                    strict_smiles=strict_smiles, r0_cache=r0_cache,
                    compute_mces_flag=True,
                )
                fm = ev["final_metrics"]
                dn_res[mode] = ev
        report["subsets"][sub_name] = {
            "simulation": sim_res,
            "denovo_unique_mols": len(uniq_rows),
            "denovo": dn_res,
            "elapsed_sec": time.perf_counter() - t0,
        }

    if args.out:
        save_json(report, args.out)
        print(f"Saved NPLIB1 audit report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
