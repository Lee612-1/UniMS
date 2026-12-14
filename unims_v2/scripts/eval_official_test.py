"""Phase 4 Official ONE-SHOT MassSpecGym v1.5 Test Fold Evaluator (UniMS 2.5 + Legacy MDLM).

STRICT DATA HYGIENE & ATOMIC ONE-SHOT GUARDRAILS (Codex Gate 3 Audited):
  - Supports `--dry-run-val` using the exact same `--manifest-json` parser on `val_debug_500` (zero test scoring).
  - For official test evaluation (`--confirm-one-shot-test`), requires `--manifest-json <path>`, forbids
    `--skip-retrieval-sim` / `--skip-denovo`, verifies checkpoint + tokenizer SHA256 digests and runs a live
    non-identical MCES CBC solver preflight BEFORE atomically acquiring the benchmark-fixed exclusive lockfile
    (`os.O_CREAT | os.O_EXCL` at `<workspace>/runs/OFFICIAL_TEST_MASSSPECGYM15.consumed.lock`) prior to reading
    any test rows!
  - Uses per-query deterministic seeding `(seed, track, qid)` so 1-GPU and 4-GPU `--denovo-gpus` runs produce
    identical samples regardless of GPU count or shard order.
  - Evaluates ALL 4 official MassSpecGym v1.5 test tracks from ONE unified checkpoint (zero external tools),
    complete with 95% molecule-cluster bootstrap CIs:
      1. Mass Retrieval (strictly `has_formula=False`: Direct MaxSim, 2-Way Bidirectional, 3-Way Unified)
      2. Formula Retrieval (`has_formula=True + subform`: Direct MaxSim, 2-Way, 3-Way Unified, + `simulation_challenge` subset)
      3. Exact-Mass Simulation (`simulation_challenge == True`: Cosine, JS, noPrec Cosine, Sim-Ret Formula Hit@1/5/20)
      4. Molecule-Level Unique-IK14 De Novo (Known-Formula & Unknown-Formula, Multi-Band Heavy-Atom-Constrained AR +
         Beam-16 + 5-Signal Unified Reranking, reporting Top-1/Top-10/RawHit/Tanimoto/MCES@1/Validity/FormMatch + 95% CIs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from unims_v2.chem import inchikey14
from unims_v2.constants import DEFAULT_DATA_ROOT, DEFAULT_WORKSPACE
from unims_v2.data.manifests import load_massspecgym_tsv, save_json
from unims_v2.evaluator import compute_mces
from unims_v2.models.ar_decoder import compute_vocab_paren_tables
from unims_v2.models.unims import load_unims2_checkpoint
from unims_v2.scripts.eval_ar_multiband import _fit_train_active_bit_rule, _rank_and_eval, generate_and_score_panel
from unims_v2.scripts.eval_benchmark import run_closed_loop_denovo
from unims_v2.scripts.eval_bidirectional_retrieval import _fuse_and_eval, _score_panel, _subset_panel
from unims_v2.scripts.train_pilot_ret_sim import build_mol_feature_cache, evaluate_pilot
from unims_v2.tokenizer import SafeBPETokenizer


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _denovo_gpu_worker(
    gpu_id: int,
    ckpt_path: str,
    tok_path: str,
    shard_rows: List[Dict[str, str]],
    bit_a: float,
    bit_b: float,
    total_draws: int,
    known_formula: bool,
    temperature: float,
    seed: int,
) -> Dict[str, object]:
    dev = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    m, _ = load_unims2_checkpoint(ckpt_path, dev)
    tok = SafeBPETokenizer.load(Path(tok_path))
    va = torch.from_numpy(tok.compute_vocab_heavy_atom_table()).to(dev)
    pd_np, pm_np = compute_vocab_paren_tables(tok)
    return generate_and_score_panel(
        m, tok, shard_rows, dev, va, torch.from_numpy(pd_np).to(dev), torch.from_numpy(pm_np).to(dev),
        bit_a, bit_b, total_draws=total_draws, known_formula=known_formula, temperature=temperature,
        base_seed=seed,
    )


def _merge_denovo_shards(shards: List[Dict[str, object]], n_total: int, total_draws: int, known_formula: bool) -> Dict[str, object]:
    trues: List[str] = [""] * n_total
    cand_tables: List[List[Dict[str, object]]] = [[] for _ in range(n_total)]
    raw_v: List[int] = [0] * n_total
    raw_f: List[int] = [0] * n_total
    n_g = len(shards)
    unk_hits = 0.0
    max_t = 0.0
    for g, sh in enumerate(shards):
        max_t = max(max_t, float(sh["elapsed_sec"]))
        unk_hits += float(sh["unk_form_recall"]) * len(sh["trues"])
        for j in range(len(sh["trues"])):
            idx = g + j * n_g
            trues[idx] = sh["trues"][j]
            cand_tables[idx] = sh["cand_tables"][j]
            raw_v[idx] = sh["raw_valid_cnts"][j]
            raw_f[idx] = sh["raw_form_cnts"][j]
    return {
        "trues": trues,
        "cand_tables": cand_tables,
        "raw_valid_cnts": raw_v,
        "raw_form_cnts": raw_f,
        "total_draws": total_draws,
        "unk_form_recall": (unk_hits / max(n_total, 1)) if not known_formula else 1.0,
        "elapsed_sec": max_t,
    }


def _dedup_by_ik14(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    seen, out = set(), []
    for r in rows:
        ik = inchikey14(r["smiles"].strip())
        if ik and ik not in seen:
            seen.add(ik)
            out.append(r)
    return out


def _parse_w5(val: object, default: Tuple[float, float, float, float, float]) -> Tuple[float, float, float, float, float]:
    if val is None or val == "":
        return default
    if isinstance(val, str):
        parts = [float(x.strip()) for x in val.split(",") if x.strip()]
    else:
        parts = [float(x) for x in val]
    if len(parts) != 5:
        raise ValueError(f"Expected 5 reranking weights (ret, sim, fp, freq, logp), got {parts}")
    return (parts[0], parts[1], parts[2], parts[3], parts[4])


def _acquire_atomic_lock(lock_path: Path, payload: Dict[str, object]) -> None:
    """Atomically create benchmark-fixed one-shot lockfile (fails if ANY concurrent or prior run exists!)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        raise SystemExit(f"ONE-SHOT LOCK VIOLATION: {lock_path} already exists! Refusing to re-run official test.")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run-val", action="store_true", help="End-to-end call-chain dry-run on 32 val_debug_500 rows")
    ap.add_argument("--confirm-one-shot-test", action="store_true", help="Explicit guardrail for official one-shot test evaluation")
    ap.add_argument("--manifest-json", type=str, default="", help="Frozen run manifest JSON (supported in both dry-run and official test)")
    ap.add_argument("--ckpt", type=str, default="", help="Unified checkpoint (overridden by manifest if provided)")
    ap.add_argument("--verifier-ckpt", type=str, default="", help="Optional separate verifier checkpoint ONLY if explicitly specified")
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--alpha-mass", type=float, default=0.85)
    ap.add_argument("--alpha-mass-2way", type=float, default=-1.0)
    ap.add_argument("--beta-fp-mass", type=float, default=0.0)
    ap.add_argument("--alpha-form", type=float, default=0.75)
    ap.add_argument("--alpha-form-2way", type=float, default=-1.0)
    ap.add_argument("--beta-fp-form", type=float, default=0.25)
    ap.add_argument("--alpha-denovo", type=float, default=0.60, help="Legacy MDLM rerank alpha")
    ap.add_argument("--denovo-weights-known", type=str, default="1.5,1.0,1.0,0.4,1.0")
    ap.add_argument("--denovo-weights-unknown", type=str, default="0.8,0.6,1.0,0.3,1.5")
    ap.add_argument("--denovo-temperature", type=float, default=0.85)
    ap.add_argument("--fp-thr", type=float, default=0.25, help="Strictly frozen validation FP threshold")
    ap.add_argument("--topk-rerank", type=int, default=32)
    ap.add_argument("--denovo-draws", type=int, default=512)
    ap.add_argument("--denovo-gpus", type=int, default=1, help="Number of GPUs to shard De Novo generation across")
    ap.add_argument("--denovo-modes", nargs="+", default=["raw_unranked", "open_loop", "dual"])
    ap.add_argument("--skip-denovo", action="store_true")
    ap.add_argument("--skip-retrieval-sim", action="store_true")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    if args.dry_run_val and args.confirm_one_shot_test:
        raise SystemExit("Specify either --dry-run-val OR --confirm-one-shot-test, not both!")
    if (not args.dry_run_val) and (not args.confirm_one_shot_test):
        raise SystemExit("Refusing to run: specify --dry-run-val or --confirm-one-shot-test!")

    w5_known = _parse_w5(args.denovo_weights_known, (1.5, 1.0, 1.0, 0.4, 1.0))
    w5_unknown = _parse_w5(args.denovo_weights_unknown, (0.8, 0.6, 1.0, 0.3, 1.5))
    mf: Dict[str, object] = {}

    if args.manifest_json:
        mpath = Path(args.manifest_json)
        if not mpath.exists():
            raise FileNotFoundError(f"Missing frozen manifest: {mpath}")
        mf = json.loads(mpath.read_text())
        args.ckpt = str(mf["ckpt"])
        args.verifier_ckpt = str(mf.get("verifier_ckpt", ""))
        args.alpha_mass = float(mf["alpha_mass"])
        args.alpha_mass_2way = float(mf.get("alpha_mass_2way", args.alpha_mass))
        args.beta_fp_mass = float(mf.get("beta_fp_mass", 0.0))
        args.alpha_form = float(mf["alpha_form"])
        args.alpha_form_2way = float(mf.get("alpha_form_2way", args.alpha_form))
        args.beta_fp_form = float(mf.get("beta_fp_form", 0.0))
        args.alpha_denovo = float(mf.get("alpha_denovo", 0.60))
        w5_known = _parse_w5(mf.get("denovo_weights_known"), w5_known)
        w5_unknown = _parse_w5(mf.get("denovo_weights_unknown"), w5_unknown)
        args.denovo_temperature = float(mf.get("denovo_temperature", 0.85))
        args.fp_thr = float(mf["fp_thr"])
        args.topk_rerank = int(mf.get("topk_rerank", 32))
        if not args.dry_run_val:
            args.denovo_draws = int(mf.get("denovo_draws", 512))
        args.seed = int(mf.get("seed", 42))

    if args.alpha_mass_2way < 0:
        args.alpha_mass_2way = args.alpha_mass
    if args.alpha_form_2way < 0:
        args.alpha_form_2way = args.alpha_form

    if not args.ckpt:
        raise SystemExit("Missing --ckpt!")

    ws = Path(args.workspace)
    data_root = Path(args.data_root)

    # Pre-lock validation of ALL artifacts, digests, flags, and live MCES CBC solver!
    if args.confirm_one_shot_test:
        if not args.manifest_json:
            raise SystemExit("Official one-shot test requires --manifest-json!")
        if args.skip_denovo or args.skip_retrieval_sim:
            raise SystemExit("Refusing official one-shot test with --skip-denovo or --skip-retrieval-sim!")
        ckpt_p = Path(args.ckpt)
        if not ckpt_p.exists():
            raise FileNotFoundError(f"Checkpoint missing: {ckpt_p}")
        if not mf.get("ckpt_sha256"):
            raise SystemExit("Official one-shot manifest MUST specify non-empty 'ckpt_sha256'!")
        got_sha = _sha256_file(ckpt_p)
        if got_sha != str(mf["ckpt_sha256"]):
            raise SystemExit(f"Checkpoint SHA256 mismatch! expected={mf['ckpt_sha256']} got={got_sha}")
        ck_meta = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        tok_check = ws / "data_cache" / ("smiles_bpe_2048.json" if ck_meta.get("repr", "smiles") == "smiles" else "safe_bpe_2048.json")
        del ck_meta
        if not tok_check.exists():
            raise FileNotFoundError(f"Tokenizer missing: {tok_check}")
        if not mf.get("tokenizer_sha256"):
            raise SystemExit("Official one-shot manifest MUST specify non-empty 'tokenizer_sha256'!")
        got_tsha = _sha256_file(tok_check)
        if got_tsha != str(mf["tokenizer_sha256"]):
            raise SystemExit(f"Tokenizer SHA256 mismatch! expected={mf['tokenizer_sha256']} got={got_tsha}")
        # Live non-identical CBC MCES preflight BEFORE taking the irreversible lock!
        d_preflight = compute_mces("CCO", "CCN")
        if not (0.0 < d_preflight < 100.0):
            raise RuntimeError(f"MCES preflight returned unexpected distance {d_preflight} for CCO vs CCN!")
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        lock_path = ws / "runs/OFFICIAL_TEST_MASSSPECGYM15.consumed.lock"
        _acquire_atomic_lock(
            lock_path,
            {
                "consumed_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                "manifest_path": str(Path(args.manifest_json).resolve()),
                "out_path": str(out_p.resolve()),
                "mces_preflight_cco_ccn": d_preflight,
                "manifest": mf,
            },
        )
        print(f"[OFFICIAL TEST] Atomically acquired benchmark-fixed lockfile {lock_path} (MCES preflight={d_preflight:.2f})", flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    t_global = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, ck = load_unims2_checkpoint(args.ckpt, device)
    rep_mode = ck.get("repr", "smiles")
    strict_smiles = (rep_mode == "smiles")
    tok_path = ws / "data_cache" / ("smiles_bpe_2048.json" if strict_smiles else "safe_bpe_2048.json")
    tok = SafeBPETokenizer.load(tok_path)

    ver_model = model
    if args.verifier_ckpt:
        ver_model, _ = load_unims2_checkpoint(args.verifier_ckpt, device)

    rows = load_massspecgym_tsv(data_root / "msgym/MassSpecGym1.5.tsv")
    train_rows = [r for r in rows if r["fold"].strip() == "train"]
    if args.dry_run_val:
        panels = json.loads((ws / "data_cache/val_panels.json").read_text())
        dbg_set = set(panels["val_debug_500"])
        eval_rows = [r for r in rows if r["fold"].strip() == "val" and r["identifier"].strip() in dbg_set][:32]
        eval_uniq_mols = _dedup_by_ik14(eval_rows)[:8]
        cache_name = "mol_cache_dryrun_val_c2_f192_canon.pkl"
        split_label = "DRY_RUN_VAL_DEBUG"
    else:
        eval_rows = [r for r in rows if r["fold"].strip() == "test"]
        eval_uniq_mols = _dedup_by_ik14(eval_rows)
        cache_name = "mol_cache_test_c2_f192_canon.pkl"
        split_label = "OFFICIAL_TEST"

    print(
        f"[{split_label}] Loaded {len(eval_rows):,} spectra across {len(eval_uniq_mols):,} unique InChIKey-14 molecules "
        f"(use_ar_decoder={bool(model.cfg.use_ar_decoder)}, use_subform={bool(ver_model.cfg.use_subform)}, "
        f"use_dag_sim={bool(ver_model.cfg.use_dag_sim)}, sim_c={ver_model.cfg.sim_max_cuts}, sim_f={ver_model.cfg.sim_max_frags}).",
        flush=True,
    )

    report: Dict[str, object] = {
        "split": split_label,
        "ckpt": args.ckpt,
        "verifier_ckpt": args.verifier_ckpt or args.ckpt,
        "repr": rep_mode,
        "use_ar_decoder": bool(model.cfg.use_ar_decoder),
        "use_subform": bool(ver_model.cfg.use_subform),
        "use_dag_sim": bool(ver_model.cfg.use_dag_sim),
        "denovo_unit": "molecule_level_unique_ik14_first_spectrum",
        "frozen_hyperparams": {
            "alpha_mass": args.alpha_mass,
            "alpha_mass_2way": args.alpha_mass_2way,
            "beta_fp_mass": args.beta_fp_mass,
            "alpha_form": args.alpha_form,
            "alpha_form_2way": args.alpha_form_2way,
            "beta_fp_form": args.beta_fp_form,
            "alpha_denovo": args.alpha_denovo,
            "denovo_weights_known": list(w5_known),
            "denovo_weights_unknown": list(w5_unknown),
            "denovo_temperature": args.denovo_temperature,
            "fp_thr": args.fp_thr,
            "topk_rerank": args.topk_rerank,
            "denovo_draws": args.denovo_draws,
            "seed": args.seed,
        },
        "counts": {
            "n_spectra": len(eval_rows),
            "n_unique_ik14": len(eval_uniq_mols),
            "n_sim_challenge": sum(1 for r in eval_rows if str(r.get("simulation_challenge", "")).strip().lower() == "true"),
        },
    }

    if not args.skip_retrieval_sim:
        mass_cands = json.loads((data_root / "msgym/MassSpecGym1.5_retrieval_candidates_mass.json").read_text())
        form_cands = json.loads((data_root / "msgym/MassSpecGym1.5_retrieval_candidates_formula.json").read_text())
        eval_smiles = sorted({r["smiles"].strip() for r in eval_rows})
        mc_cuts = int(getattr(ver_model.cfg, "sim_max_cuts", 2))
        mc_frags = int(getattr(ver_model.cfg, "sim_max_frags", 192))
        cache_name_eff = cache_name.replace("c2_f192", f"c{mc_cuts}_f{mc_frags}")
        mol_cache = build_mol_feature_cache(
            eval_smiles,
            max_cuts=mc_cuts,
            max_fragments=mc_frags,
            workers=args.workers,
            cache_path=ws / "data_cache" / cache_name_eff,
        )

        # 1. Official Simulation + Direct Retrieval + Sim-Ret (strictly frozen fp_thr + 95% IK14 cluster CIs!)
        print(f"[{split_label} 1/3] Running Direct Retrieval + Exact-Mass Simulation + Sim-Ret (frozen fp_thr={args.fp_thr})...", flush=True)
        ev_base = evaluate_pilot(
            ver_model, eval_rows, mass_cands, form_cands, mol_cache, device,
            run_audits=False, run_sim_retrieval=True, fixed_fp_thr=args.fp_thr,
            max_cuts=mc_cuts, max_frags=mc_frags, workers=args.workers,
            with_ci=True,
        )
        report["direct_and_simulation"] = ev_base
        sr_h1 = ev_base["sim_retrieval_formula"]["hit@1"] if ev_base.get("sim_retrieval_formula") else 0.0
        print(
            f"  [{split_label} Direct+Sim] Mass@1={100*ev_base['retrieval_mass']['hit@1']:.2f}% "
            f"Form@1={100*ev_base['retrieval_formula']['hit@1']:.2f}% | "
            f"Sim Cos={ev_base['simulation']['cosine']:.4f} JS={ev_base['simulation']['js_similarity']:.4f} "
            f"noPrec={ev_base['simulation']['cosine_no_precursor']:.4f} "
            f"SimRet@1={100*sr_h1:.2f}% | FP({args.fp_thr})={ev_base['fp_bridge']['fp_tanimoto']:.4f}",
            flush=True,
        )

        # 2. Unified Bidirectional & 3-Way Retrieval (strictly FROZEN validation weights + 95% IK14 cluster CIs!)
        print(
            f"[{split_label} 2/3] Running Unified Retrieval (mass a={args.alpha_mass}, b_fp={args.beta_fp_mass}; "
            f"form a={args.alpha_form}, b_fp={args.beta_fp_form})...",
            flush=True,
        )
        bidir_raw = _score_panel(
            ver_model, eval_rows, mass_cands, form_cands, mol_cache, device,
            topk_rerank=args.topk_rerank, workers=args.workers,
        )
        report["bidirectional_retrieval"] = {
            "mass_direct_maxsim": _fuse_and_eval(bidir_raw, "mass", 1.0, beta_fp=0.0, with_ci=True),
            "mass_sim_only_shortlist": _fuse_and_eval(bidir_raw, "mass", 0.0, beta_fp=0.0, with_ci=True),
            "mass_bidirectional": _fuse_and_eval(bidir_raw, "mass", args.alpha_mass_2way, beta_fp=0.0, with_ci=True),
            "mass_unified_3way": _fuse_and_eval(bidir_raw, "mass", args.alpha_mass, beta_fp=args.beta_fp_mass, with_ci=True),
            "formula_direct_maxsim": _fuse_and_eval(bidir_raw, "form", 1.0, beta_fp=0.0, with_ci=True),
            "formula_sim_only_shortlist": _fuse_and_eval(bidir_raw, "form", 0.0, beta_fp=0.0, with_ci=True),
            "formula_bidirectional": _fuse_and_eval(bidir_raw, "form", args.alpha_form_2way, beta_fp=0.0, with_ci=True),
            "formula_unified_3way": _fuse_and_eval(bidir_raw, "form", args.alpha_form, beta_fp=args.beta_fp_form, with_ci=True),
            "elapsed_sec": bidir_raw["elapsed_sec"],
        }
        bm = report["bidirectional_retrieval"]["mass_unified_3way"]
        bf = report["bidirectional_retrieval"]["formula_unified_3way"]
        sim_idxs = [i for i, r in enumerate(eval_rows) if str(r.get("simulation_challenge", "")).strip().lower() == "true"]
        if sim_idxs:
            sub_raw = _subset_panel(bidir_raw, sim_idxs)
            report["bidirectional_retrieval_sim_challenge"] = {
                "n_queries": len(sim_idxs),
                "mass_direct_maxsim": _fuse_and_eval(sub_raw, "mass", 1.0, beta_fp=0.0, with_ci=True),
                "mass_bidirectional": _fuse_and_eval(sub_raw, "mass", args.alpha_mass_2way, beta_fp=0.0, with_ci=True),
                "mass_unified_3way": _fuse_and_eval(sub_raw, "mass", args.alpha_mass, beta_fp=args.beta_fp_mass, with_ci=True),
                "formula_direct_maxsim": _fuse_and_eval(sub_raw, "form", 1.0, beta_fp=0.0, with_ci=True),
                "formula_bidirectional": _fuse_and_eval(sub_raw, "form", args.alpha_form_2way, beta_fp=0.0, with_ci=True),
                "formula_unified_3way": _fuse_and_eval(sub_raw, "form", args.alpha_form, beta_fp=args.beta_fp_form, with_ci=True),
            }
        print(
            f"  [{split_label} Unified 3-Way] Mass@1={100*bm['hit@1']:.2f}% (@5={100*bm['hit@5']:.2f}% @20={100*bm['hit@20']:.2f}%) | "
            f"Form@1={100*bf['hit@1']:.2f}% (@5={100*bf['hit@5']:.2f}% @20={100*bf['hit@20']:.2f}%)",
            flush=True,
        )

    if not args.skip_denovo:
        print(f"[{split_label} 3/3] Running Molecule-Level De Novo on {len(eval_uniq_mols)} unique IK14 molecules (N={args.denovo_draws}, gpus={args.denovo_gpus})...", flush=True)
        if bool(model.cfg.use_ar_decoder):
            bit_a, bit_b = _fit_train_active_bit_rule(train_rows)
            v_atoms = torch.from_numpy(tok.compute_vocab_heavy_atom_table()).to(device)
            pd_np, pm_np = compute_vocab_paren_tables(tok)
            p_delta = torch.from_numpy(pd_np).to(device)
            p_min = torch.from_numpy(pm_np).to(device)
            report["train_bit_rule"] = {"a": bit_a, "b": bit_b}

            for label, kf, w5 in (
                ("denovo_known_formula_unique_ik14", True, w5_known),
                ("denovo_unknown_formula_unique_ik14", False, w5_unknown),
            ):
                n_gpus = max(1, min(int(args.denovo_gpus), torch.cuda.device_count() if torch.cuda.is_available() else 1, len(eval_uniq_mols)))
                if n_gpus > 1:
                    import multiprocessing as _mp
                    ctx = _mp.get_context("spawn")
                    jobs = [
                        (g, args.ckpt, str(tok_path), eval_uniq_mols[g::n_gpus], bit_a, bit_b, args.denovo_draws, kf, args.denovo_temperature, args.seed)
                        for g in range(n_gpus)
                    ]
                    with ctx.Pool(processes=n_gpus) as pool:
                        shards = pool.starmap(_denovo_gpu_worker, jobs)
                    panel = _merge_denovo_shards(shards, len(eval_uniq_mols), args.denovo_draws, kf)
                else:
                    panel = generate_and_score_panel(
                        model, tok, eval_uniq_mols, device, v_atoms, p_delta, p_min, bit_a, bit_b,
                        total_draws=args.denovo_draws, known_formula=kf, temperature=args.denovo_temperature,
                        base_seed=args.seed,
                    )
                abl = {}
                for name, w in (
                    ("1_ar_logp_only", (0.0, 0.0, 0.0, 0.0, 1.0)),
                    ("2_plus_consensus", (0.0, 0.0, 0.0, 0.3, 1.0)),
                    ("3_plus_fp_posterior", (0.0, 0.0, 1.0, 0.0, 1.2)),
                    ("4_plus_inverse_maxsim", (1.5, 0.0, 1.0, 0.0, 1.2)),
                    ("5_full_unified_5signal", w5),
                ):
                    ev = _rank_and_eval(
                        panel, w,
                        compute_mces_flag=(name in ("1_ar_logp_only", "3_plus_fp_posterior", "5_full_unified_5signal")),
                        with_ci=(name == "5_full_unified_5signal"),
                    )
                    abl[name] = {"weights": list(w), "metrics": ev}
                    mces_s = f" MCES={ev['top1_mces']:.2f}" if "top1_mces" in ev else ""
                    print(
                        f"  [{split_label} {'Known-F' if kf else 'Unk-F  '} | {name:24s}] "
                        f"Top1={100*ev['top1_acc']:.2f}% Top10={100*ev['top10_acc']:.2f}% "
                        f"RawHit={100*ev['raw_hit_any']:.2f}% Tani={ev['top1_tanimoto']:.4f}{mces_s} "
                        f"Valid={100*ev['raw_validity']:.1f}% Form={100*ev['raw_formula_match']:.1f}%",
                        flush=True,
                    )
                report[label] = {
                    "unk_form_recall": panel["unk_form_recall"],
                    "elapsed_sec": panel["elapsed_sec"],
                    "ablation": abl,
                }
        else:
            dn_known, dn_unk = {}, {}
            r0_known: Dict = {}
            for mode in args.denovo_modes:
                ev_k = run_closed_loop_denovo(
                    model, tok, eval_uniq_mols, device, mode=mode,
                    total_draws=args.denovo_draws, n_steps=(None if strict_smiles else 32),
                    alpha_ret=args.alpha_denovo, fp_threshold=args.fp_thr,
                    use_live_peaks=model.cfg.use_live_peaks, known_formula=True,
                    strict_smiles=strict_smiles, r0_cache=r0_known,
                    compute_mces_flag=True,
                )
                dn_known[mode] = ev_k
            r0_unk: Dict = {}
            for mode in [m for m in args.denovo_modes if m in ("raw_unranked", "open_loop", "dual")]:
                ev_u = run_closed_loop_denovo(
                    model, tok, eval_uniq_mols, device, mode=mode,
                    total_draws=args.denovo_draws, n_steps=(None if strict_smiles else 32),
                    alpha_ret=args.alpha_denovo, fp_threshold=args.fp_thr,
                    use_live_peaks=model.cfg.use_live_peaks, known_formula=False,
                    strict_smiles=strict_smiles, r0_cache=r0_unk,
                    compute_mces_flag=True,
                )
                dn_unk[mode] = ev_u
            report["denovo_known_formula_unique_ik14"] = dn_known
            report["denovo_unknown_formula_unique_ik14"] = dn_unk

    report["total_elapsed_sec"] = time.perf_counter() - t_global
    save_json(report, args.out)
    print(f"[{split_label}] Saved full audited report to {args.out} ({report['total_elapsed_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
