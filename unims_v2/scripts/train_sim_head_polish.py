"""UniMS 2.5 Exact-Mass Simulation Head v2 Polish (Frozen Shared Trunk + DAG Bias + Continuous CE + 3-Cut 384 Frags).

Preserves 100% bit-for-bit Retrieval (`spec_encoder`, `mol_adapter`, `mol_trunk`, `retrieval_head`) and
De Novo (`trunk`, `ar_head`) weights of a unified UniMS2 checkpoint while upgrading ONLY `sim_head` to:
  - `max_cuts=3, max_frags=384` (Oracle Cos 0.8620 vs 0.8241!)
  - 4-channel Pairwise Fragment-DAG Containment Attention Bias (`[i⊂j, j⊂i, Jaccard, Δm]`)
  - Smooth Continuous Sinusoidal + Polynomial Collision Energy Conditioning
  - Exact Fragment & Neutral-Loss Elemental Composition (`-H2O`, `-CO`, `-CO2`, `-NH3`, etc.)
  - Stronger regularization (`dropout=0.20`, `weight_decay=5e-2`, EMA decay `0.995`) + calibrated Cosine+JS loss!
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import time
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Sampler, WeightedRandomSampler

from unims_v2.chem import inchikey14
from unims_v2.constants import CE_N_BINS, CE_UNK_ID, DEFAULT_DATA_ROOT, DEFAULT_WORKSPACE, N_CE_BINS
from unims_v2.data.datasets import PairedMSDataset, build_mol_feature_cache, collate_paired_ms
from unims_v2.data.manifests import assert_zero_leakage, load_massspecgym_tsv, save_json
from unims_v2.evaluator import evaluate_simulation_predictions
from unims_v2.models.ar_decoder import inject_lora_into_trunk
from unims_v2.models.mol_encoder import DualModeLoRALinear
from unims_v2.models.unims import UniMS2, UniMS2Config
from unims_v2.scripts.train_pilot_ret_sim import evaluate_pilot
from unims_v2.spectra import parse_peak_csv


class DistributedMolBalancedSampler(Sampler):
    """Per-epoch deterministic inverse-sqrt molecule-balanced sampler sharded cleanly across DDP ranks."""

    def __init__(self, weights: list[float], num_replicas: int, rank: int, seed: int = 42):
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        self.num_samples = int(math.ceil(len(weights) / float(self.num_replicas)))
        self.total_size = self.num_samples * self.num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch * 1009)
        idx = torch.multinomial(self.weights, self.total_size, replacement=True, generator=g).tolist()
        return iter(idx[self.rank:self.total_size:self.num_replicas])

    def __len__(self) -> int:
        return self.num_samples


def remap_state_dict_for_sim_lora(raw_sd: Dict[str, torch.Tensor], cur_sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Preserve existing adapters and map plain trunk weights only on first injection."""
    out: Dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k in cur_sd and cur_sd[k].shape == v.shape:
            out[k] = v
        elif k.startswith("mol_trunk.layers.") and k.endswith(".weight"):
            # e.g. mol_trunk.layers.0.qkv.weight -> mol_trunk.layers.0.qkv.base.weight
            cand = k[:-len(".weight")] + ".base.weight"
            if cand in cur_sd and cur_sd[cand].shape == v.shape:
                out[cand] = v
    missing_base = [k for k in cur_sd if k.startswith("mol_trunk.") and k.endswith(".base.weight") and k not in out]
    if missing_base:
        raise RuntimeError(f"SimLoRA base weight remap missed {len(missing_base)} keys: {missing_base[:4]}")
    return out


def _init_dist() -> Tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45))
        return rank, world, local_rank, torch.device(f"cuda:{local_rank}")
    return 0, 1, 0, torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _move_dict(d: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in d.items()}


@torch.no_grad()
def evaluate_sim_quadrants(
    model: UniMS2,
    val_rows: Sequence[Dict[str, str]],
    mol_cache: Dict[str, Dict[str, object]],
    device: torch.device,
    max_cuts: int,
    max_frags: int,
    *,
    official_metrics: Optional[Dict[str, object]] = None,
) -> Dict[str, Dict[str, object]]:
    """Score the three acquisition groups, reusing pilot metrics when already computed."""
    model.eval()
    missing = {r["smiles"].strip() for r in val_rows} - mol_cache.keys()
    if missing:
        mol_cache.update(build_mol_feature_cache(sorted(missing), max_cuts, max_frags, workers=1))
        if missing - mol_cache.keys():
            raise ValueError("Could not featurize all validation molecules")
    ds = PairedMSDataset(val_rows, mol_cache, is_train=False, include_all_sim=True)
    groups = {"sim_challenge": [], "mh_noce": [], "mna_all": []}
    for i, rec in enumerate(ds.records):
        if rec["adduct"] == "[M+Na]+":
            groups["mna_all"].append(i)
        elif rec["adduct"] == "[M+H]+":
            if rec["is_sim_challenge"]:
                groups["sim_challenge"].append(i)
            elif rec["ce_bin"] == CE_UNK_ID:
                groups["mh_noce"].append(i)

    results = {}
    for group, indices in groups.items():
        if group == "sim_challenge" and official_metrics is not None:
            results[group] = official_metrics
            continue
        pred_mzs, pred_ints, true_mzs, true_ints, precursors = [], [], [], [], []
        ion_key = "ion_na" if group == "mna_all" else "ion_h"
        for start in range(0, len(indices), 128):
            items = [ds[i] for i in indices[start:start + 128]]
            batch = collate_paired_ms(items, mol_cache)
            mol = _move_dict(batch["mol"], device)
            ad, inst, ce = (batch[k].to(device) for k in ("adduct_id", "inst_id", "ce_bin"))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                atoms, glob = model.encode_molecule(**mol, adduct_id=ad, inst_id=inst, ce_bin=ce, for_sim=True)
                pred = model.sim_head(
                    atoms, glob, batch["frag_masks"].to(device), batch["frag_valid"].to(device),
                    batch["frag_depths"].to(device), batch["frag_mass_norm"].to(device),
                    batch["frag_mass_frac"].to(device), batch["frag_atom_frac"].to(device),
                    batch["frag_is_parent"].to(device), ad, inst, ce, batch["feasible_mask"].to(device),
                    atom_mask=mol["atom_mask"], bond_mat=mol["bond_mat"], atomic_nums=mol["atomic_nums"],
                )
            pred = pred.float().cpu().numpy()
            if not np.isfinite(pred).all():
                raise ValueError(f"Non-finite predicted simulation intensities in quadrant {group!r}")
            valid = (batch["feasible_mask"] & (batch["pred_bins"] >= 0)).numpy()
            for i, item in enumerate(items):
                ions = item["mc"][ion_key]
                intensities = pred[i, :len(ions)]
                keep = valid[i, :len(ions)] & (intensities > 1e-4)
                pred_mzs.append(ions[keep])
                pred_ints.append(intensities[keep])
                rec = item["rec"]
                mzs, ints = parse_peak_csv(rec["mzs_str"], rec["ints_str"])
                true_mzs.append(mzs)
                true_ints.append(ints)
                precursors.append(rec["precursor_mz"])
        results[group] = evaluate_simulation_predictions(pred_mzs, pred_ints, true_mzs, true_ints, precursors)
    return results


def _eligible_row(row: Dict[str, str], include_all: bool) -> bool:
    return (row.get("adduct") or "").strip() in ("[M+H]+", "[M+Na]+") and (
        include_all or str(row.get("simulation_challenge", "")).strip().lower() == "true"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=str, required=True, help="Unified or verifier checkpoint whose trunk/retrieval stay 100% frozen")
    ap.add_argument("--run-name", type=str, default="unims25_sim_dag3_polish")
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--extra-train-tsv", nargs="*", default=[], help="Optional strictly zero-leakage extra real train TSVs (e.g. gnps_hires_datasafe.tsv)")
    ap.add_argument("--max-cuts", type=int, default=None, help="Default: inherit from checkpoint cfg (else 3)")
    ap.add_argument("--max-frags", type=int, default=None, help="Default: inherit from checkpoint cfg (else 384)")
    ap.add_argument("--frag-dim", type=int, default=None, help="Default: inherit from checkpoint cfg (else 512)")
    ap.add_argument("--frag-layers", type=int, default=None, help="Default: inherit from checkpoint cfg (else 6)")
    ap.add_argument("--dropout", type=float, default=0.20)
    ap.add_argument("--js-weight", type=float, default=0.35)
    ap.add_argument("--sqrt-cos-weight", type=float, default=0.25)
    ap.add_argument("--include-all-adducts", action="store_true", help="Train on all [M+H]+ and [M+Na]+ spectra, including unknown CE")
    ap.add_argument("--sim-chal-weight", type=float, default=1.0, help="Sampling multiplier for official challenge rows with --mol-balanced")
    ap.add_argument("--noprec-cos-weight", type=float, default=0.0)
    ap.add_argument("--ce-drop-prob", type=float, default=0.0, help="Replace known CE with unknown CE during training")
    ap.add_argument("--use-sim-lora", action="store_true", help="Enable Dual-Mode LoRA on mol_trunk (zero retrieval interference!)")
    ap.add_argument("--sim-lora-rank", type=int, help="Default: existing SimLoRA rank, otherwise 32")
    ap.add_argument("--sim-lora-alpha", type=float, help="Default: existing SimLoRA alpha, otherwise 64")
    ap.add_argument("--sim-lora-lr", type=float, default=3e-4)
    ap.add_argument("--mol-balanced", action="store_true", help="Use inverse-sqrt molecule-balanced sampling across all DDP ranks")
    ap.add_argument("--ce-jitter-prob", type=float, default=0.0, help="Randomly jitter known CE bin by +/-1 with this probability")
    ap.add_argument("--atom-emb-dropout", type=float, default=0.0, help="Feature dropout on atom/global embeddings entering sim_head (fights 20k-mol memorization)")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-2)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if not 0.0 <= args.ce_drop_prob <= 1.0:
        ap.error("--ce-drop-prob must be in [0, 1]")
    for weight in (args.sim_chal_weight, args.noprec_cos_weight):
        if not math.isfinite(weight) or weight < 0.0:
            ap.error("Simulation weights must be finite and nonnegative")

    rank, world, local_rank, device = _init_dist()
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    ws = Path(args.workspace)
    cache_dir = ws / "data_cache"
    run_dir = ws / "runs" / args.run_name
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    ck = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    cfg_d = dict(ck["cfg"])
    warm_sim_lora = bool(cfg_d.get("use_sim_lora", False))
    args.max_cuts = int(args.max_cuts if args.max_cuts is not None else cfg_d.get("sim_max_cuts", 3))
    args.max_frags = int(args.max_frags if args.max_frags is not None else cfg_d.get("sim_max_frags", 384))
    args.frag_dim = int(args.frag_dim if args.frag_dim is not None else cfg_d.get("frag_dim", 512))
    args.frag_layers = int(args.frag_layers if args.frag_layers is not None else cfg_d.get("frag_layers", 6))

    rows = load_massspecgym_tsv(Path(args.data_root) / "msgym/MassSpecGym1.5.tsv")
    # Pre-filter so every DDP rank executes the same number of simulation steps.
    train_rows = [
        r for r in rows if r["fold"].strip() == "train" and _eligible_row(r, args.include_all_adducts)
    ]
    n_msg_train = len(train_rows)
    holdout_iks = set((cache_dir / "holdout_inchikey14.txt").read_text().splitlines())
    for etsv in (args.extra_train_tsv or []):
        if etsv:
            erows = []
            e_iks = set()
            for r in load_massspecgym_tsv(Path(etsv)):
                if "fold" in r and (r.get("fold") or "").strip() != "train":
                    continue
                if not _eligible_row(r, args.include_all_adducts):
                    continue
                ik = inchikey14((r.get("smiles") or "").strip())
                if not ik:
                    continue
                e_iks.add(ik)
                erows.append(r)
            assert_zero_leakage(e_iks, holdout_iks, context=f"train_sim_head_polish.extra_train_tsv({etsv})")
            train_rows.extend(erows)
            if rank == 0:
                print(f"[SimPolish] Appended {len(erows):,} zero-leakage extra sim spectra ({len(e_iks):,} uniq IKs) from {etsv}", flush=True)
    # Tag official MassSpecGym simulation_challenge rows unambiguously via row index (never collides with extra IDs)
    msg_sim_chal_mask = [
        (idx < n_msg_train)
        and str(r.get("simulation_challenge", "")).strip().lower() == "true"
        and (r.get("adduct") or "").strip() == "[M+H]+"
        for idx, r in enumerate(train_rows)
    ]
    val_rows = [r for r in rows if r["fold"].strip() == "val"]
    panels = json.loads((cache_dir / "val_panels.json").read_text())
    val_debug = [r for r in val_rows if r["identifier"].strip() in set(panels["val_debug_500"])]
    val_confirm = [r for r in val_rows if r["identifier"].strip() in set(panels["val_confirm_3k"])]
    mass_cands = json.loads((Path(args.data_root) / "msgym/MassSpecGym1.5_retrieval_candidates_mass.json").read_text())
    form_cands = json.loads((Path(args.data_root) / "msgym/MassSpecGym1.5_retrieval_candidates_formula.json").read_text())

    all_smiles = sorted({r["smiles"].strip() for r in train_rows + val_rows})
    mc_path = cache_dir / f"mol_cache_c{args.max_cuts}_f{args.max_frags}_canon.pkl"
    if rank == 0:
        t_c = time.perf_counter()
        mol_cache = build_mol_feature_cache(all_smiles, max_cuts=args.max_cuts, max_fragments=args.max_frags, workers=args.workers, cache_path=mc_path)
        print(f"[SimPolish] Built/loaded {mc_path.name} ({len(mol_cache):,} mols) in {time.perf_counter()-t_c:.1f}s.", flush=True)
    if world > 1:
        dist.barrier()
    if rank != 0:
        mol_cache = build_mol_feature_cache(all_smiles, max_cuts=args.max_cuts, max_fragments=args.max_frags, workers=1, cache_path=mc_path)

    train_ds = PairedMSDataset(
        train_rows, mol_cache, n_hard_neg=0, is_train=True, augment_spectrum=False,
        include_all_sim=args.include_all_adducts,
    )
    # Map original train_rows indices to retained PairedMSDataset records cleanly
    is_msg_sim_chal_by_obj = {id(r): flag for r, flag in zip(train_rows, msg_sim_chal_mask)}
    # Rebuild per-record official challenge flag matching PairedMSDataset filtering (smiles in mol_cache)
    retained_chal = [
        is_msg_sim_chal_by_obj.get(id(r), False)
        for r in train_rows
        if r["smiles"].strip() in mol_cache
    ]
    assert len(retained_chal) == len(train_ds.records), "Sampler mask length mismatch with PairedMSDataset"
    ik_cnt = Counter(r["inchikey14"] for r in train_ds.records)
    use_weighted = bool(args.mol_balanced or args.sim_chal_weight != 1.0)
    mol_w = [
        (args.sim_chal_weight if is_chal else 1.0)
        / (math.sqrt(ik_cnt[r["inchikey14"]]) if args.mol_balanced else 1.0)
        for r, is_chal in zip(train_ds.records, retained_chal)
    ]
    if use_weighted and not any(w > 0.0 for w in mol_w):
        raise ValueError("No positive sampling weights for eligible simulation rows")
    if world > 1:
        if use_weighted:
            sampler = DistributedMolBalancedSampler(mol_w, num_replicas=world, rank=rank, seed=args.seed)
        else:
            sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed)
    else:
        if use_weighted:
            sampler = WeightedRandomSampler(mol_w, num_samples=len(train_ds), replacement=True)
        else:
            sampler = None

    loader_workers = min(6, args.workers)
    loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler, shuffle=(sampler is None),
        num_workers=loader_workers, pin_memory=device.type == "cuda", drop_last=True,
        persistent_workers=loader_workers > 0,
        collate_fn=partial(
            collate_paired_ms, mol_cache=mol_cache, preserve_target_precision=args.noprec_cos_weight > 0.0,
        ),
    )

    cfg_d["frag_dim"] = args.frag_dim
    cfg_d["frag_layers"] = args.frag_layers
    cfg_d["dropout"] = args.dropout
    cfg_d["use_dag_sim"] = True
    cfg_d["sim_max_cuts"] = args.max_cuts
    cfg_d["sim_max_frags"] = args.max_frags
    if args.use_sim_lora:
        cfg_d["shared_trunk"] = False  # isolate mol_trunk from decoder trunk (safe even with AR-LoRA!)
        cfg_d["use_sim_lora"] = True
        if args.sim_lora_rank is not None or not warm_sim_lora:
            cfg_d["sim_lora_rank"] = args.sim_lora_rank if args.sim_lora_rank is not None else 32
        if args.sim_lora_alpha is not None or not warm_sim_lora:
            cfg_d["sim_lora_alpha"] = args.sim_lora_alpha if args.sim_lora_alpha is not None else 64.0
    cfg = UniMS2Config(**cfg_d)
    model = UniMS2(cfg).to(device)
    if ck.get("decoder") == "ar_lora":
        inject_lora_into_trunk(
            model.trunk, rank=int(ck.get("lora_rank", 32)), alpha=float(ck.get("lora_alpha", 64.0)),
            dropout=0.0, adapt_self_attn=True, adapt_cross_attn=True, train_peak_branch=bool(cfg.use_live_peaks),
        )
        model = model.to(device)

    raw_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in ck["model"].items()}
    # If source checkpoint had shared_trunk=True and we isolated mol_trunk, materialize effective weights
    # (merging AR-LoRA delta into base weights and clearing any aliased mol_trunk.* LoRA keys so retrieval stays exact!)
    src_was_shared = bool(ck["cfg"].get("shared_trunk", False))
    if args.use_sim_lora and not warm_sim_lora and (src_was_shared or not any(k.startswith("mol_trunk.") for k in raw_sd)):
        for k in list(raw_sd.keys()):
            if k.startswith("mol_trunk."):
                del raw_sd[k]
        scale_lora = float(ck.get("lora_alpha", 64.0)) / float(ck.get("lora_rank", 32))
        for k, v in list(raw_sd.items()):
            if not k.startswith("trunk."):
                continue
            if k.endswith(".base.weight"):
                stem = k[:-len(".base.weight")]
                la, lb = raw_sd.get(stem + ".lora_a"), raw_sd.get(stem + ".lora_b")
                w_eff = (v.float() + scale_lora * (lb.float() @ la.float())).to(v.dtype) if (la is not None and lb is not None) else v
                raw_sd[stem.replace("trunk.", "mol_trunk.", 1) + ".weight"] = w_eff
            elif not (k.endswith(".lora_a") or k.endswith(".lora_b")):
                raw_sd[k.replace("trunk.", "mol_trunk.", 1)] = v
    cur_sd = model.state_dict()
    load_sd = remap_state_dict_for_sim_lora(raw_sd, cur_sd)
    head_keys = {k for k in cur_sd if k.startswith("sim_head.")}
    adapter_keys = {k for k in cur_sd if k.startswith("mol_trunk.") and k.endswith((".lora_a", ".lora_b"))}
    if warm_sim_lora:
        required = {k for k in cur_sd if not k.startswith("sim_head.")}
        if all(ck["cfg"].get(k) == cfg_d[k] for k in ("frag_dim", "frag_layers", "use_dag_sim")):
            required.update(head_keys)
        missing = sorted(required - load_sd.keys())
        if missing:
            raise RuntimeError(f"Incomplete SimLoRA warm start, missing or mismatched {len(missing)} tensors: {missing[:4]}")
    model.load_state_dict(load_sd, strict=False)

    # Freeze EVERYTHING except `sim_head` (+ optional DualModeLoRALinear adapters on mol_trunk)!
    # Retrieval (`for_sim=False`), FP Bridge, & AR De Novo remain 100% bit-for-bit preserved!
    for p in model.parameters():
        p.requires_grad_(False)
    sim_head_params = list(model.sim_head.parameters())
    for p in sim_head_params:
        p.requires_grad_(True)
    lora_params = []
    if args.use_sim_lora:
        for mod in model.mol_trunk.modules():
            if isinstance(mod, DualModeLoRALinear):
                mod.lora_a.requires_grad_(True)
                mod.lora_b.requires_grad_(True)
                lora_params.extend([mod.lora_a, mod.lora_b])
    train_params = sim_head_params + lora_params
    if rank == 0:
        print(
            f"[SimPolish] Loaded {len(load_sd)}/{len(cur_sd)} tensors from {args.base_ckpt} | "
            f"loaded sim_head={len(head_keys & load_sd.keys())}/{len(head_keys)} "
            f"sim_lora={len(adapter_keys & load_sd.keys())}/{len(adapter_keys)} tensors | "
            f"trainable sim_head={sum(p.numel() for p in sim_head_params)/1e6:.2f}M "
            f"+ sim_lora={sum(p.numel() for p in lora_params)/1e6:.2f}M "
            f"(DAG+ContCE+NL, c={args.max_cuts}, f={args.max_frags}, {args.frag_layers}Lx{args.frag_dim}d, "
            f"mol_balanced={args.mol_balanced}, ce_jitter={args.ce_jitter_prob})",
            flush=True,
        )

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=False) if world > 1 else model

    param_groups = [{"params": sim_head_params, "lr": args.lr}]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": args.sim_lora_lr})
    opt = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    total_steps = args.epochs * len(loader)
    warmup = min(400, total_steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / max(warmup, 1) if s < warmup else 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(total_steps - warmup, 1))),
    )

    step = 0
    best_sc = -1.0
    for ep in range(1, args.epochs + 1):
        ddp_model.train()
        raw_m = ddp_model.module if world > 1 else ddp_model
        raw_m.spec_encoder.eval()
        raw_m.mol_adapter.eval()
        if raw_m.mol_trunk is not None:
            raw_m.mol_trunk.eval()
            if args.use_sim_lora:
                for mod in raw_m.mol_trunk.modules():
                    if isinstance(mod, DualModeLoRALinear):
                        mod.drop.train()
        raw_m.trunk.eval()
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(ep)
        c_tr, j_tr, np_tr = [], [], []
        t0 = time.perf_counter()
        for batch in loader:
            sim_idx = batch["sim_eligible"].nonzero(as_tuple=True)[0]
            if len(sim_idx) == 0:
                continue
            opt.zero_grad(set_to_none=True)
            mol_b = _move_dict(batch["mol"], device)
            # Slice to sim_eligible entries only
            if len(sim_idx) < len(batch["adduct_id"]):
                mol_b = {k: v[sim_idx] for k, v in mol_b.items()}
                ad = batch["adduct_id"][sim_idx].to(device, non_blocking=True)
                inst = batch["inst_id"][sim_idx].to(device, non_blocking=True)
                ce = batch["ce_bin"][sim_idx].to(device, non_blocking=True)
                f_m = batch["frag_masks"][sim_idx].to(device, non_blocking=True)
                f_v = batch["frag_valid"][sim_idx].to(device, non_blocking=True)
                f_d = batch["frag_depths"][sim_idx].to(device, non_blocking=True)
                f_mn = batch["frag_mass_norm"][sim_idx].to(device, non_blocking=True)
                f_mf = batch["frag_mass_frac"][sim_idx].to(device, non_blocking=True)
                f_af = batch["frag_atom_frac"][sim_idx].to(device, non_blocking=True)
                f_ip = batch["frag_is_parent"][sim_idx].to(device, non_blocking=True)
                f_fe = batch["feasible_mask"][sim_idx].to(device, non_blocking=True)
                f_bn = batch["pred_bins"][sim_idx].to(device, non_blocking=True)
                tb = [batch["target_bins_list"][int(i)] for i in sim_idx]
                tv = [batch["target_vals_list"][int(i)] for i in sim_idx]
            else:
                ad = batch["adduct_id"].to(device, non_blocking=True)
                inst = batch["inst_id"].to(device, non_blocking=True)
                ce = batch["ce_bin"].to(device, non_blocking=True)
                f_m = batch["frag_masks"].to(device, non_blocking=True)
                f_v = batch["frag_valid"].to(device, non_blocking=True)
                f_d = batch["frag_depths"].to(device, non_blocking=True)
                f_mn = batch["frag_mass_norm"].to(device, non_blocking=True)
                f_mf = batch["frag_mass_frac"].to(device, non_blocking=True)
                f_af = batch["frag_atom_frac"].to(device, non_blocking=True)
                f_ip = batch["frag_is_parent"].to(device, non_blocking=True)
                f_fe = batch["feasible_mask"].to(device, non_blocking=True)
                f_bn = batch["pred_bins"].to(device, non_blocking=True)
                tb = batch["target_bins_list"]
                tv = batch["target_vals_list"]

            pbin = batch["precursor_bin"][sim_idx].to(device, non_blocking=True) if args.noprec_cos_weight > 0 else None
            if args.ce_drop_prob > 0.0:
                drop = (ce != CE_UNK_ID) & (torch.rand(ce.shape, device=device) < args.ce_drop_prob)
                ce = ce.masked_fill(drop, CE_UNK_ID)
            if args.ce_jitter_prob > 0.0:
                known_ce = ce < CE_N_BINS
                jit_m = known_ce & (torch.rand(ce.shape, device=device) < args.ce_jitter_prob)
                if jit_m.any():
                    delta = torch.where(torch.rand(ce.shape, device=device) < 0.5, -1, 1)
                    ce = torch.where(jit_m, (ce + delta).clamp(0, CE_N_BINS - 1), ce)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, st = ddp_model(
                    mode="sim_only", mol=mol_b, adduct_id=ad, inst_id=inst, ce_bin=ce,
                    frag_masks=f_m, frag_valid=f_v, frag_depths=f_d,
                    frag_mass_norm=f_mn, frag_mass_frac=f_mf, frag_atom_frac=f_af, frag_is_parent=f_ip,
                    frag_feasible=f_fe, frag_bins=f_bn, target_bins=tb, target_vals=tv,
                    js_weight=args.js_weight, sqrt_cos_weight=args.sqrt_cos_weight,
                    noprec_cos_weight=args.noprec_cos_weight, precursor_bins=pbin,
                    atom_emb_dropout=args.atom_emb_dropout,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            sched.step()
            step += 1
            c_tr.append(st["sim_cos_train"])
            j_tr.append(st["sim_js_train"])
            if "sim_noprec_cos_train" in st:
                np_tr.append(st["sim_noprec_cos_train"])
            ema_d = min(0.995, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema_model.sim_head.parameters(), raw_m.sim_head.parameters()):
                    pe.mul_(ema_d).add_(pm, alpha=1.0 - ema_d)
                if args.use_sim_lora:
                    for (ne, pe), (nm, pm) in zip(
                        ema_model.mol_trunk.named_parameters(), raw_m.mol_trunk.named_parameters()
                    ):
                        if "lora_" in ne:
                            pe.mul_(ema_d).add_(pm, alpha=1.0 - ema_d)

        if rank == 0:
            np_log = f" train_noPrec={np.mean(np_tr):.4f}" if np_tr else ""
            print(f"[SimPolish Ep {ep:02d}/{args.epochs} ({time.perf_counter()-t0:.0f}s)] train_cos={np.mean(c_tr):.4f} train_js={np.mean(j_tr):.4f}{np_log}", flush=True)
            if ep % args.eval_every == 0 or ep == args.epochs:
                ev = evaluate_pilot(
                    ema_model, val_debug, mass_cands, form_cands, mol_cache, device,
                    run_audits=False, run_sim_retrieval=(ep == args.epochs), skip_direct_retrieval=True,
                    max_cuts=args.max_cuts, max_frags=args.max_frags, workers=args.workers,
                )
                sm = ev["simulation"]
                sr = ev["sim_retrieval_formula"]["hit@1"] if ev.get("sim_retrieval_formula") else 0.0
                print(
                    f"  [VAL debug_500 Sim] Cos={sm['cosine']:.4f} JS={sm['js_similarity']:.4f} "
                    f"noPrec={sm['cosine_no_precursor']:.4f}" + (f" SimRet={100*sr:.2f}%" if sr > 0 else ""),
                    flush=True,
                )
                payload = dict(ck)
                payload["cfg"] = cfg.__dict__
                payload["model"] = ema_model.state_dict()
                payload["sim_polish_epoch"] = ep
                torch.save(payload, run_dir / "latest_ema.pt")
                sc = float(sm["cosine"]) + 0.5 * float(sm["js_similarity"])
                if sc > best_sc:
                    best_sc = sc
                    torch.save(payload, run_dir / "best.pt")

    if rank == 0:
        best_ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        ema_model.load_state_dict(best_ck["model"], strict=True)
        ev3 = evaluate_pilot(
            ema_model, val_confirm, mass_cands, form_cands, mol_cache, device,
            run_audits=False, run_sim_retrieval=True, skip_direct_retrieval=True,
            max_cuts=args.max_cuts, max_frags=args.max_frags, workers=args.workers,
        )
        ev3["simulation_quadrants"] = evaluate_sim_quadrants(
            ema_model, val_confirm, mol_cache, device, args.max_cuts, args.max_frags,
            official_metrics=ev3["simulation"],
        )
        print("[VAL confirm_3k SimPolish]", json.dumps(ev3, indent=2), flush=True)
        save_json(ev3, run_dir / "eval_confirm_3k_sim.json")

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
