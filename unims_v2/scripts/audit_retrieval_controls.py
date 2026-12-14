"""Comprehensive Matched-Slice Retrieval Audit (Codex Gate 1 P0).

Re-featurizes ALL candidates with strictly canonical, SMILES-spelling-invariant `featurize_mol_graph`
(zero old cache contamination) and evaluates BOTH Mass & Formula pools on the EXACT SAME query slice
across:
  1. real_spectrum (full experimental peaks + metadata)
  2. precursor_only (token 0 only: precursor m/z + metadata, zero fragment peaks)
  3. metadata_only_no_mz (constant precursor m/z=200.0 + real adduct/inst/ce, zero peaks)
  4. train_anchor_mean (average across 3 distinct train-fold anchor spectra)
  5. shuffled_diff_ik (permuted val spectrum strictly from a DIFFERENT inchikey14 & formula)
Reports BOTH spectrum-row Hit@1 AND molecule-macro Hit@1, plus distinct winning molecules and
overlap with `train_pubchem_decoys_clean.pkl` distractors!
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pickle
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from unims_v2.chem import inchikey14, mol_from_smiles
from unims_v2.constants import (
    ADDUCT_TO_ID,
    ADDUCT_UNK_ID,
    DEFAULT_DATA_ROOT,
    DEFAULT_WORKSPACE,
    INSTRUMENT_TO_ID,
    INSTRUMENT_UNK_ID,
    ce_to_bin,
    normalize_instrument,
)
from unims_v2.data.manifests import load_massspecgym_tsv, save_json
from unims_v2.evaluator import evaluate_retrieval_predictions
from unims_v2.models.mol_encoder import collate_mol_graphs, featurize_mol_graph
from unims_v2.models.retrieval import MaxSimRetrievalHead
from unims_v2.models.unims import UniMS2, UniMS2Config
from unims_v2.spectra import parse_peak_csv, select_and_featurize_peaks


def _canon_graph_worker(smi: str) -> Tuple[str, Optional[Dict[str, np.ndarray]]]:
    mol = mol_from_smiles(smi)
    if mol is None or mol.GetNumAtoms() == 0:
        return smi, None
    return smi, featurize_mol_graph(mol)


def _encode_rows(
    model: UniMS2,
    rows: List[Dict[str, str]],
    device: torch.device,
    mode: str = "real",  # real | precursor_only | metadata_only_no_mz
    batch_size: int = 128,
) -> List[torch.Tensor]:
    out_list: List[torch.Tensor] = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        pfs, pmzs, ads, insts, ces = [], [], [], [], []
        for r in chunk:
            prec = 200.0 if mode == "metadata_only_no_mz" else float(r["precursor_mz"])
            if mode == "real":
                mzs, ints = parse_peak_csv(r["mzs"], r["intensities"])
            else:
                mzs, ints = np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
            pf, pm = select_and_featurize_peaks(mzs, ints, prec)
            pfs.append(pf); pmzs.append(pm)
            ads.append(ADDUCT_TO_ID.get((r.get("adduct") or "").strip(), ADDUCT_UNK_ID))
            inorm = normalize_instrument(r.get("instrument_type"))
            insts.append(INSTRUMENT_TO_ID.get(inorm, INSTRUMENT_UNK_ID) if inorm else INSTRUMENT_UNK_ID)
            ce_raw = r.get("collision_energy")
            ce_v = float(ce_raw) if (ce_raw is not None and str(ce_raw).strip() not in ("", "nan", "None")) else None
            ces.append(ce_to_bin(ce_v))

        B = len(chunk)
        max_p = max(len(m) for m in pmzs)
        pf_t = torch.zeros((B, max_p, pfs[0].shape[1]), dtype=torch.float32, device=device)
        pmz_t = torch.zeros((B, max_p), dtype=torch.float32, device=device)
        pmask_t = torch.zeros((B, max_p), dtype=torch.bool, device=device)
        for i in range(B):
            p = len(pmzs[i])
            pf_t[i, :p] = torch.from_numpy(pfs[i]).to(device)
            pmz_t[i, :p] = torch.from_numpy(pmzs[i]).to(device)
            pmask_t[i, :p] = True
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            so = model.encode_spectrum(
                pf_t, pmz_t, pmask_t,
                torch.tensor(ads, device=device),
                torch.tensor(insts, device=device),
                torch.tensor(ces, device=device),
            )
            sp = model.retrieval_head.project_spec(so["peak_emb"], pmask_t).cpu()
        for i in range(B):
            out_list.append(sp[i, : len(pmzs[i])])
    return out_list


def _score_and_summarize(
    qids: List[str],
    trues: List[str],
    true_iks: List[str],
    cands_per_q: List[List[str]],
    spec_list: List[torch.Tensor],
    cand_proj: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, object]:
    scores_all: List[List[float]] = []
    win_iks: List[Optional[str]] = []
    hits_bin: List[float] = []

    for i, clist in enumerate(cands_per_q):
        s = spec_list[i].to(device).unsqueeze(0)
        s_mask = torch.ones((1, s.shape[1]), dtype=torch.bool, device=device)
        embs = [cand_proj.get(c) for c in clist]
        K = len(clist)
        max_a = max((e.shape[0] for e in embs if e is not None), default=1)
        m_t = torch.zeros((K, max_a, s.shape[-1]), dtype=torch.float32, device=device)
        m_mask = torch.zeros((K, max_a), dtype=torch.bool, device=device)
        for j, e in enumerate(embs):
            if e is not None:
                a = e.shape[0]
                m_t[j, :a] = e.to(device)
                m_mask[j, :a] = True
        with torch.no_grad():
            sc = MaxSimRetrievalHead.pairwise_maxsim(s, s_mask, m_t, m_mask)[0].cpu().numpy()
        out_sc = [float(sc[j]) if embs[j] is not None else -1e9 for j in range(K)]
        scores_all.append(out_sc)
        best_j = int(np.argmax(out_sc))
        wik = inchikey14(clist[best_j])
        win_iks.append(wik)
        hits_bin.append(1.0 if (wik is not None and wik == true_iks[i]) else 0.0)

    ev = evaluate_retrieval_predictions(qids, trues, cands_per_q, scores_all, ks=(1, 5, 20))
    # Molecule-macro Hit@1 & distinct winning molecules
    ik_to_hits: Dict[str, List[float]] = defaultdict(list)
    for ik, h in zip(true_iks, hits_bin):
        ik_to_hits[ik].append(h)
    mol_macro_hit1 = float(np.mean([np.mean(v) for v in ik_to_hits.values()]))
    n_distinct_hit_mols = sum(1 for v in ik_to_hits.values() if max(v) > 0.5)
    return {
        "row_hit@1": ev["hit@1"],
        "row_hit@5": ev["hit@5"],
        "row_hit@20": ev["hit@20"],
        "random_hit@1": ev["random_hit@1"],
        "mol_macro_hit@1": mol_macro_hit1,
        "n_unique_mols": len(ik_to_hits),
        "n_distinct_hit_mols": n_distinct_hit_mols,
        "n_row_hits": int(sum(hits_bin)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--panel", type=str, default="val_confirm_3k")
    ap.add_argument("--n-queries", type=int, default=500)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ws = Path(args.workspace); cache_dir = ws / "data_cache"
    data_root = Path(args.data_root)

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = UniMS2(UniMS2Config(**ck["cfg"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    rows = load_massspecgym_tsv(data_root / "msgym" / "MassSpecGym1.5.tsv")
    train_rows = [r for r in rows if r["fold"].strip() == "train"]
    panels = json.loads((cache_dir / "val_panels.json").read_text())
    panel_ids = set(panels[args.panel])
    val_rows = [r for r in rows if r["fold"].strip() == "val" and r["identifier"].strip() in panel_ids][: args.n_queries]

    mass_cands = json.loads((data_root / "msgym" / "MassSpecGym1.5_retrieval_candidates_mass.json").read_text())
    form_cands = json.loads((data_root / "msgym" / "MassSpecGym1.5_retrieval_candidates_formula.json").read_text())

    qids = [r["identifier"].strip() for r in val_rows]
    trues = [r["smiles"].strip() for r in val_rows]
    true_iks = [inchikey14(s) or "" for s in trues]
    true_forms = [(r.get("formula") or "").strip() for r in val_rows]
    q_mass = [mass_cands[s] for s in trues]
    q_form = [form_cands[s] for s in trues]

    # Freshly featurize EVERY unique candidate using strictly canonical, spelling-invariant featurize_mol_graph!
    uniq_cands = sorted({c for cl in (q_mass + q_form) for c in cl})
    print(f"[Audit] Re-featurizing {len(uniq_cands)} unique candidates strictly canonically ({args.workers} workers)...")
    ctx = mp.get_context("spawn")
    valid_graphs: List[Tuple[str, Dict[str, np.ndarray]]] = []
    with ctx.Pool(processes=args.workers) as pool:
        for cs, g in pool.imap(_canon_graph_worker, uniq_cands, chunksize=256):
            if g is not None:
                valid_graphs.append((cs, g))

    cand_proj: Dict[str, torch.Tensor] = {}
    for st in range(0, len(valid_graphs), 256):
        sub = valid_graphs[st : st + 256]
        gb = {k: v.to(device) for k, v in collate_mol_graphs([g for _, g in sub]).items()}
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ha, _ = model.encode_molecule(**gb)
            mp_t = model.retrieval_head.project_mol(ha, gb["atom_mask"]).cpu()
        for i, (cs, g) in enumerate(sub):
            cand_proj[cs] = mp_t[i, : len(g["atomic_nums"])]

    # Measure distractor overlap with train_pubchem_decoys_clean.pkl (diagnostic)
    train_neg_overlap = {}
    pc_path = cache_dir / "train_pubchem_decoys_clean.pkl"
    if pc_path.exists():
        with open(pc_path, "rb") as f:
            pc_data = pickle.load(f)["decoys"]
        train_neg_smis: Set[str] = set()
        for v in pc_data.values():
            train_neg_smis.update(v.get("formula", ()))
            train_neg_smis.update(v.get("mass", ()))
        f_negs = [c for i, cl in enumerate(q_form) for c in cl if c != trues[i]]
        m_negs = [c for i, cl in enumerate(q_mass) for c in cl if c != trues[i]]
        train_neg_overlap = {
            "formula_val_distractors_seen_as_train_neg_rate": float(np.mean([c in train_neg_smis for c in f_negs])),
            "mass_val_distractors_seen_as_train_neg_rate": float(np.mean([c in train_neg_smis for c in m_negs])),
            "val_positives_seen_as_train_neg_rate": float(np.mean([s in train_neg_smis for s in trues])),
        }

    # Encode all spectrum control modes
    spec_real = _encode_rows(model, val_rows, device, mode="real")
    spec_prec = _encode_rows(model, val_rows, device, mode="precursor_only")
    spec_meta = _encode_rows(model, val_rows, device, mode="metadata_only_no_mz")

    # 3 distinct train-fold anchors (NEVER val[0]!)
    anchor_rows = [train_rows[0], train_rows[len(train_rows) // 3], train_rows[(2 * len(train_rows)) // 3]]
    anchor_specs = _encode_rows(model, anchor_rows, device, mode="real")

    # Shuffled spectra strictly from a DIFFERENT inchikey14 AND different formula!
    N = len(val_rows)
    spec_shuf: List[torch.Tensor] = []
    for i in range(N):
        j = (i + N // 2) % N
        step = 0
        while (true_iks[j] == true_iks[i] or true_forms[j] == true_forms[i]) and step < N:
            j = (j + 1) % N
            step += 1
        spec_shuf.append(spec_real[j])

    report: Dict[str, object] = {
        "ckpt": args.ckpt,
        "panel": args.panel,
        "n_queries": N,
        "n_unique_mols": len(set(true_iks)),
        "canonical_featurization": True,
        "train_neg_overlap": train_neg_overlap,
        "mass_pool": {},
        "formula_pool": {},
    }

    for pool_name, cands in (("mass_pool", q_mass), ("formula_pool", q_form)):
        res = {}
        res["real_spectrum"] = _score_and_summarize(qids, trues, true_iks, cands, spec_real, cand_proj, device)
        res["precursor_only"] = _score_and_summarize(qids, trues, true_iks, cands, spec_prec, cand_proj, device)
        res["metadata_only_no_mz"] = _score_and_summarize(qids, trues, true_iks, cands, spec_meta, cand_proj, device)
        res["shuffled_diff_ik"] = _score_and_summarize(qids, trues, true_iks, cands, spec_shuf, cand_proj, device)
        anc_res = [
            _score_and_summarize(qids, trues, true_iks, cands, [a] * N, cand_proj, device)
            for a in anchor_specs
        ]
        res["train_anchor_3mean"] = {
            "row_hit@1": float(np.mean([x["row_hit@1"] for x in anc_res])),
            "mol_macro_hit@1": float(np.mean([x["mol_macro_hit@1"] for x in anc_res])),
            "per_anchor_row_hit@1": [x["row_hit@1"] for x in anc_res],
            "random_hit@1": anc_res[0]["random_hit@1"],
        }
        report[pool_name] = res

    report["elapsed_sec"] = time.perf_counter() - t0
    print(json.dumps(report, indent=2))
    if args.out:
        save_json(report, args.out)


if __name__ == "__main__":
    main()
