"""Time one real test query per call on a single CUDA device (or CPU for tests).

Run with python -m unims_v2.scripts.bench_single_gpu_latency --help.
Retrieval uses a pre-indexed 256-member mass pool. Only the index construction
is offline. Top-32 DAG extraction, simulation, spectral scoring and fusion
are online. Candidate and draw dimensions are internal to one query.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import sys
import time
from pathlib import Path
from typing import NamedTuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from rdkit import Chem

from unims_v2.chem import canonical_smiles, formula_to_vector, morgan_fp
from unims_v2.constants import (
    ADDUCT_TO_ID, DEFAULT_DATA_ROOT, DEFAULT_WORKSPACE, INSTRUMENT_TO_ID,
    INSTRUMENT_UNK_ID, ce_to_bin, normalize_instrument,
)
from unims_v2.data.manifests import save_json, sha256_file
from unims_v2.fragments import extract_fragments, fragment_ion_masses
from unims_v2.models.ar_decoder import compute_vocab_paren_tables, compute_vocab_ring_tables
from unims_v2.models.mol_encoder import collate_mol_graphs, featurize_mol_graph
from unims_v2.models.unims import load_unims2_checkpoint
from unims_v2.scripts import eval_ar_multiband as mb
from unims_v2.scripts.audit_provenance_and_parity import tsv_rows
from unims_v2.spectra import (
    annotate_peaks_subformula, parse_peak_csv, select_and_featurize_peaks,
    simulation_spectrum_metrics,
)
from unims_v2.tokenizer import SafeBPETokenizer

WEIGHTS = (1.5, 1., 1., .4, 1.)
ALPHA, BETA_FP = .75, .25
MIN_INTENSITY = 1e-4


def conditions(row, n, device):
    inst = normalize_instrument(row.get("instrument_type"))
    ids = (ADDUCT_TO_ID[row["adduct"].strip()], INSTRUMENT_TO_ID.get(inst, INSTRUMENT_UNK_ID),
           ce_to_bin(row.get("collision_energy")))
    return tuple(torch.full((n,), value, device=device, dtype=torch.long) for value in ids)


def spectrum_inputs(row, model, device, known=False):
    mz, it = parse_peak_csv(row["mzs"], row["intensities"])
    feats, peaks = select_and_featurize_peaks(mz, it, float(row["precursor_mz"]))

    def batch(x):
        return torch.from_numpy(x).unsqueeze(0).to(device)

    inputs = (batch(feats), batch(peaks), torch.ones((1, len(peaks)), device=device, dtype=torch.bool),
              *conditions(row, 1, device))
    kwargs = {}
    if known:
        vec, valid = formula_to_vector(row["formula"])
        if not valid:
            raise ValueError("Unsupported supplied formula")
        kwargs.update(formula_vec=batch(vec), has_formula=torch.tensor([True], device=device))
        if model.cfg.use_subform:
            kwargs["subform_feats"] = batch(annotate_peaks_subformula(peaks, vec, adduct=row["adduct"]))
    return inputs, kwargs, mz, it


def canonical_mol(smiles):
    smi = canonical_smiles(smiles, isomeric=False)
    if not smi:
        raise ValueError(f"Invalid molecule {smiles!r}")
    return Chem.MolFromSmiles(smi)


def graph_batch(mols, device):
    graphs = collate_mol_graphs([featurize_mol_graph(m) for m in mols])
    return {k: v.to(device) for k, v in graphs.items()}


class Simulation(NamedTuple):
    graphs: dict
    conditions: tuple
    features: tuple
    feasible: torch.Tensor
    fragments: list
    ions: list


def prepare_sim(mols, row, model, device):
    """Collate graph and DAG tensors in the same canonical atom order."""
    graphs = graph_batch(mols, device)
    max_cuts = int(getattr(model.cfg, "sim_max_cuts", 3))
    frags = [extract_fragments(m, max_cuts=max_cuts, max_fragments=model.cfg.sim_max_frags) for m in mols]
    ions = [fragment_ion_masses(f, adduct=row["adduct"]) for f in frags]
    n = len(mols)
    shape = (n, max(len(f.masks) for f in frags))
    masks = np.zeros((*shape, graphs["atom_mask"].shape[1]), bool)
    valid = np.zeros(shape, bool)
    depth = np.zeros(shape, np.int64)
    mass, fraction, size, parent = [np.zeros(shape, np.float32) for _ in range(4)]
    feasible = np.zeros((*shape, ions[0][0].shape[1]), bool)
    for i, f in enumerate(frags):
        length = len(f.masks)
        masks[i, :length, :f.n_atoms] = f.masks
        valid[i, :length] = True
        depth[i, :length] = f.cut_depths
        mass[i, :length] = f.base_masses / 1005.
        fraction[i, :length] = f.base_masses / max(f.base_masses[0], 1.)
        size[i, :length] = f.atom_counts / f.n_atoms
        parent[i, 0] = 1.
        feasible[i, :length] = ions[i][1]
    features = tuple(torch.from_numpy(x).to(device) for x in (masks, valid, depth, mass, fraction, size, parent))
    return Simulation(graphs, conditions(row, n, device), features, torch.from_numpy(feasible).to(device),
                      frags, ions)


def forward_sim(model, batch):
    g = batch.graphs
    ad, inst, ce = batch.conditions
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=ad.is_cuda):
        atoms, glob = model.encode_molecule(**g, adduct_id=ad, inst_id=inst, ce_bin=ce, for_sim=True)
        return model.sim_head(atoms, glob, *batch.features, ad, inst, ce, batch.feasible,
                              atom_mask=g["atom_mask"], bond_mat=g["bond_mat"], atomic_nums=g["atomic_nums"])


def predicted_peaks(ion, intensity):
    masses, feasible = ion
    values = intensity[:len(masses)]
    keep = feasible & (values > MIN_INTENSITY)
    return masses[keep], values[keep]


def raw_sim(model, row, device):
    batch = prepare_sim([canonical_mol(row["smiles"])], row, model, device)
    return predicted_peaks(batch.ions[0], forward_sim(model, batch)[0].float().cpu().numpy())


def build_index(model, candidates, device):
    mols = [canonical_mol(s) for s in candidates]
    g = graph_batch(mols, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        atoms, _ = model.encode_molecule(**g, for_sim=False)
        proj = model.retrieval_head.project_mol(atoms, g["atom_mask"])
    fps = np.stack([morgan_fp(m, n_bits=model.cfg.fp_dim, radius=2, as_numpy=True) for m in mols])
    return mols, proj.float(), g["atom_mask"], torch.from_numpy(fps).float().to(device)


def retrieve(model, query, index, device):
    mols, proj, mask, fps = index
    inputs, _, mz, it = spectrum_inputs(query, model, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        main = model.encode_spectrum(*inputs, for_fp=False)
        peaks = model.retrieval_head.project_spec(main["peak_emb"], inputs[2])
        fp = model.encode_spectrum(*inputs, for_fp=True) if model.cfg.use_spec_fp_lora else main
    scores = model.retrieval_head.pairwise_maxsim(peaks.float(), inputs[2], proj, mask)[0]
    ret, idx = scores.topk(32)
    posterior = fp["fp_logits"].float().sigmoid()
    fp_scores = torch.nn.functional.cosine_similarity(fps[idx], posterior).cpu().numpy()
    ids = idx.tolist()
    batch = prepare_sim([mols[j] for j in ids], query, model, device)
    predictions = forward_sim(model, batch).float().cpu().numpy()
    sim = np.array([simulation_spectrum_metrics(*predicted_peaks(ion, p), mz, it)["cosine"]
                    for ion, p in zip(batch.ions, predictions)])

    def z(x):
        return (x - x.mean()) / max(x.std(), 1e-6)

    fused = (1 - BETA_FP) * (ALPHA * z(ret.cpu().numpy()) + (1 - ALPHA) * z(sim)) + BETA_FP * z(fp_scores)
    return np.asarray(ids)[np.argsort(-fused)].tolist()


class Prediction(NamedTuple):
    smiles: list
    verified: int


def decoder(model, tok, train, args, device):
    if tok.vocab_size != model.cfg.vocab_size or not model.cfg.use_ar_decoder:
        raise ValueError("Expected a unified AR checkpoint and matching tokenizer")
    if not train:
        raise ValueError("The active fingerprint bit rule requires MassSpecGym train rows")
    a, b = mb._fit_train_active_bit_rule(train)
    tables = (tok.compute_vocab_heavy_atom_table(), *compute_vocab_paren_tables(tok))
    vocab = tuple(torch.from_numpy(t).to(device) for t in tables)
    rings = None
    if args.ring_track:
        rings = {k: torch.from_numpy(t).to(device) for k, t in compute_vocab_ring_tables(tok).items()}

    def predict(query, budget):
        panel = mb._generate_and_score_queries(
            model, tok, [query], device, *vocab, a, b, total_draws=budget,
            known_formula=True, base_seed=args.seed, shortlist_k=args.shortlist_k,
            dense_bands=args.dense_bands, vocab_ring_tables=rings)
        items = panel["cand_tables"][0]
        if model.isomer_ranker is not None:
            ranked = mb._rank_native(items, model.isomer_ranker, dict(query, known_formula=True))
        else:
            ranked = mb._rank_items(items, WEIGHTS, True, False, False)
        return Prediction([x["smiles"] for x in ranked[:10]], sum(x["has_sim_score"] for x in items))

    return predict, [a, b]


def measure(rows, prepare, run, warmup, device):
    """Prepare at most one query at once and exclude setup from peak stats."""
    cuda = device.type == "cuda"
    times, peak, verified = [], 0, []
    for i in range(-warmup, len(rows)):
        inputs = prepare(rows[i % len(rows)])
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter_ns()
        result = run(inputs)
        if cuda:
            torch.cuda.synchronize(device)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if i >= 0:
            times.append(elapsed)
            if cuda:
                peak = max(peak, torch.cuda.max_memory_allocated(device))
            if isinstance(result, Prediction):
                verified.append(result.verified)
        del inputs, result
    out = dict(n_queries=len(times), mean_ms=float(np.mean(times)), median_ms=float(np.median(times)),
               p95_ms=float(np.percentile(times, 95)), peak_vram_gb=peak / 1e9 if cuda else None,
               query_ids=[r["identifier"] for r in rows], samples_ms=times)
    if verified:
        out["verified_candidates"] = verified
    return out


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=Path(DEFAULT_DATA_ROOT))
    ap.add_argument("--workspace", type=Path, default=Path(DEFAULT_WORKSPACE))
    ap.add_argument("--massspecgym-tsv", "--msgym-tsv", type=Path)
    ap.add_argument("--tokenizer", type=Path)
    ap.add_argument("--mass-candidates", type=Path)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-queries", type=int, help="Override defaults of 200 sim/retrieval and 50 de novo")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--draw-budgets", default="64,128,256,512")
    ap.add_argument("--shortlist-k", type=int, default=12)
    ap.add_argument("--ring-track", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--dense-bands", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    budgets = [int(x) for x in args.draw_budgets.split(",")]
    if (args.n_queries is not None and args.n_queries <= 0) or args.warmup < 0 or args.shortlist_k < 1:
        ap.error("Invalid query, warmup or shortlist count")
    if min(budgets) < 1 or len(set(budgets)) != len(budgets):
        ap.error("Draw budgets must be positive and unique")
    device = torch.device(args.device)
    if device.type not in ("cuda", "cpu"):
        ap.error("Use a single CUDA device or cpu")
    model = load_unims2_checkpoint(args.ckpt, device)[0]
    tsv = args.massspecgym_tsv or args.data_root / "msgym/MassSpecGym1.5.tsv"
    tok_path = args.tokenizer or args.workspace / "data_cache/smiles_bpe_2048.json"
    bank_path = args.mass_candidates or tsv.with_name("MassSpecGym1.5_retrieval_candidates_mass.json")
    train, test = [], []
    seen = set()
    for row in tsv_rows(tsv):
        if row["fold"].strip() == "train":
            smi = row["smiles"].strip()
            if len(train) < 8000 and smi not in seen:
                train.append({"smiles": smi})
                seen.add(smi)
        elif row["fold"].strip() == "test" and row["adduct"].strip() in ("[M+H]+", "[M+Na]+"):
            test.append(row)
    rng = random.Random(args.seed)
    rng.shuffle(test)
    n = args.n_queries or 200
    sim = [r for r in test if r["simulation_challenge"].strip().lower() == "true"][:n]
    pools = json.loads(bank_path.read_text())
    retrieval = []
    for row in test:
        # Official mass JSON is keyed by reference SMILES. Never pass this
        # key, a positive index or a target formula to the retrieval model.
        pool = list(dict.fromkeys(pools.get(row["smiles"].strip(), [])))
        if len(pool) >= 256:
            query = mb._inference_rows([row])[0]
            query.pop("formula", None)
            query["pool"] = rng.sample(pool, 256)
            retrieval.append(query)
            if len(retrieval) == n:
                break
    del pools
    if not sim or not retrieval:
        raise ValueError("Need test simulation_challenge queries and test mass pools with >=256 candidates")
    dn = test[:args.n_queries or 50]
    mb._audit_formulas(dn)
    predict, rule = decoder(model, SafeBPETokenizer.load(tok_path), train, args, device)
    report = dict(ckpt_sha256=sha256_file(args.ckpt), tokenizer_sha256=sha256_file(tok_path),
                  massspecgym_sha256=sha256_file(tsv), mass_candidates_sha256=sha256_file(bank_path),
                  device=str(device), gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  batch_size=1, warmup=args.warmup, seed=args.seed, fold="test", train_bit_rule=rule,
                  shortlist_k=args.shortlist_k, dense_bands=args.dense_bands, ring_track=args.ring_track,
                  use_spec_fp_lora=model.cfg.use_spec_fp_lora, use_isomer_ranker=model.isomer_ranker is not None,
                  denovo_weights=None if model.isomer_ranker is not None else WEIGHTS,
                  retrieval=dict(bank_size=256, top_k=32, offline=["candidate graph and atom projection", "ECFP4"],
                                 alpha=ALPHA, beta_fp=BETA_FP, pool="uniform sample without replacement from mass pool"),
                  sim_max_cuts=3, verifier_max_cuts=model.cfg.sim_max_cuts, sim_max_frags=model.cfg.sim_max_frags,
                  torch_version=str(torch.__version__), simulation_subset="simulation_challenge=true",
                  peak_vram_definition="peak allocated CUDA bytes / 1e9, including resident model and inputs")
    report["simulation_raw_smiles"] = measure(
        sim, lambda r: r, lambda r: raw_sim(model, r, device), args.warmup, device)
    report["simulation_cached_mol"] = measure(
        sim, lambda r: prepare_sim([canonical_mol(r["smiles"])], r, model, device),
        lambda batch: forward_sim(model, batch), args.warmup, device)
    report["retrieval_3way"] = measure(
        retrieval, lambda q: (q, build_index(model, q["pool"], device)),
        lambda pair: retrieve(model, *pair, device), args.warmup, device)
    with contextlib.redirect_stdout(io.StringIO()):
        report["denovo_known"] = {
            str(b): measure(mb._inference_rows(dn), lambda q: q, lambda q: predict(q, b), args.warmup, device)
            for b in budgets}
    save_json(report, args.out)
    return report


if __name__ == "__main__":
    main()
