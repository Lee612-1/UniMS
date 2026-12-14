"""Phase 3 Joint Unified Co-Training (DDP-ready, supports Shared vs Unshared & Live-Peaks ON vs OFF ablations).

Loads Stage 1 pretrained MDLM weights + Stage 1A/1B Retrieval/Bridge/Simulation weights into ONE
UniMS2 checkpoint, opens the zero-initialized gated live-peak cross-attention layers, and jointly
co-trains ALL tasks end-to-end on paired MS/MS data:
  1. De Novo BPE SAFE MDLM (conditioned on live predicted FP bridge + formula + live per-peak cross-attn!)
  2. Fine-Grained Peak<->Atom MaxSim Retrieval (in-batch + hard isomeric/isobaric decoys, spectrum-blind mol!)
  3. Exact-Mass Connected-Fragment Simulation (0.01 Da Cosine + JS loss)
  4. Internal Compositional Bridge + Formula + Length supervision
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import json
import math
import os
import random
import time
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Dict, List, Sequence, Set

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from unims_v2.chem import formula_to_vector
from unims_v2.constants import CE_UNK_ID, DEFAULT_DATA_ROOT, DEFAULT_WORKSPACE, INSTRUMENT_UNK_ID, MAX_PEAKS
from unims_v2.data.datasets import (
    PairedMSDataset,
    augment_spectrum_peaks,
    build_clean_train_pubchem_decoys,
    build_mol_feature_cache,
    collate_paired_ms,
)
from unims_v2.data.manifests import assert_zero_leakage, load_massspecgym_tsv, save_json
from unims_v2.models.mdlm import extract_active_fp_tokens
from unims_v2.models.simulator import FragmentSimulationHead
from unims_v2.models.unims import UniMS2, UniMS2Config
from unims_v2.scripts.eval_benchmark import run_closed_loop_denovo
from unims_v2.scripts.train_pilot_ret_sim import (
    _build_train_hard_decoy_pools,
    _move_dict_to,
    evaluate_pilot,
    precompute_val_cand_graphs,
)
from unims_v2.spectra import PEAK_FEAT_DIM, select_and_featurize_peaks
from unims_v2.tokenizer import SafeBPETokenizer


class SelfBootstrappedMDLMDataset(Dataset):
    """Self-bootstrapped (synthetic MS/MS spectrum -> canonical 2D SMILES) dataset for Stage 3 Live-Peak MDLM!

    Expands unique (spectrum, molecule) training diversity for live-peak cross-attention by 20x-125x
    (483k-2.84M strictly clean tani<0.70 molecules vs 22.7k in MassSpecGym train) with zero holdout leakage.
    """

    def __init__(
        self,
        pt_paths: Sequence[str | Path],
        tokenizer: SafeBPETokenizer,
        holdout_iks: Set[str],
        max_len: int = 160,
        max_peaks: int = MAX_PEAKS,
        augment_spectrum: bool = True,
    ):
        self.tok = tokenizer
        self.max_len = max_len
        self.max_peaks = max_peaks
        self.augment_spectrum = augment_spectrum

        self.smiles: List[str] = []
        self.formulas: List[str] = []
        mi_chunks, ad_chunks, in_chunks, ce_chunks, pr_chunks = [], [], [], [], []
        mz_chunks, int_chunks = [], []
        off_list: List[np.ndarray] = [np.array([0], dtype=np.int64)]
        mol_base = 0
        peak_base = 0

        for pt_path in pt_paths:
            payload = torch.load(pt_path, map_location="cpu", weights_only=False)
            sm = payload["smiles"]
            ik = payload["inchikey14"]
            fm = payload["formulas"]
            assert_zero_leakage(set(ik), holdout_iks, context=f"SelfBootstrappedMDLMDataset({pt_path})")
            self.smiles.extend(sm)
            self.formulas.extend(fm)
            mi_chunks.append(payload["mol_idx"].astype(np.int32) + mol_base)
            ad_chunks.append(payload["adduct_id"])
            in_chunks.append(payload["inst_id"])
            ce_chunks.append(payload["ce_bin"])
            pr_chunks.append(payload["precursor_mz"])
            mz_chunks.append(payload["peak_mzs"])
            int_chunks.append(payload["peak_ints"])
            offs = payload["peak_offsets"].astype(np.int64)
            off_list.append(offs[1:] + peak_base)
            mol_base += len(sm)
            peak_base += len(payload["peak_mzs"])

        self.mol_idx = np.concatenate(mi_chunks, axis=0)
        self.adduct_id = np.concatenate(ad_chunks, axis=0)
        self.inst_id = np.concatenate(in_chunks, axis=0)
        self.ce_bin = np.concatenate(ce_chunks, axis=0)
        self.precursor_mz = np.concatenate(pr_chunks, axis=0)
        self.peak_offsets = np.concatenate(off_list, axis=0)
        self.peak_mzs = np.concatenate(mz_chunks, axis=0)
        self.peak_ints = np.concatenate(int_chunks, axis=0)

    def __len__(self) -> int:
        return len(self.mol_idx)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        mi = int(self.mol_idx[idx])
        smi = self.smiles[mi]
        ids = self.tok.encode(smi, add_special=True)
        if len(ids) > self.max_len or len(ids) < 3:
            return self.__getitem__((idx + 7) % len(self.mol_idx))

        s0 = int(self.peak_offsets[idx])
        s1 = int(self.peak_offsets[idx + 1])
        mzs = self.peak_mzs[s0:s1].astype(np.float64)
        ints = self.peak_ints[s0:s1].astype(np.float64)
        prec_mz = float(self.precursor_mz[idx])
        if self.augment_spectrum and len(mzs) > 2:
            mzs, ints = augment_spectrum_peaks(
                mzs, ints, prec_mz, drop_prob_range=(0.10, 0.30), int_jitter_sigma=0.35, mz_jitter_da=0.002
            )
        p_feats, p_mzs = select_and_featurize_peaks(mzs, ints, prec_mz, max_peaks=self.max_peaks)
        f_vec, _ = formula_to_vector(self.formulas[mi])
        ad_id = int(self.adduct_id[idx])
        in_id = INSTRUMENT_UNK_ID if random.random() < 0.15 else int(self.inst_id[idx])
        ce_id = CE_UNK_ID if random.random() < 0.20 else int(self.ce_bin[idx])
        return {
            "peak_feats": p_feats,
            "peak_mz": p_mzs,
            "adduct_id": ad_id,
            "inst_id": in_id,
            "ce_bin": ce_id,
            "formula_vec": f_vec,
            "ids": ids,
        }


def collate_bootstrapped_mdlm(batch: List[Dict[str, object]], pad_id: int = 0) -> Dict[str, torch.Tensor]:
    B = len(batch)
    max_p = max(len(x["peak_mz"]) for x in batch)
    max_l = max(len(x["ids"]) for x in batch)

    peak_feats = torch.zeros((B, max_p, PEAK_FEAT_DIM), dtype=torch.float32)
    peak_mz = torch.zeros((B, max_p), dtype=torch.float32)
    peak_mask = torch.zeros((B, max_p), dtype=torch.bool)
    adduct_id = torch.zeros(B, dtype=torch.long)
    inst_id = torch.zeros(B, dtype=torch.long)
    ce_bin = torch.zeros(B, dtype=torch.long)
    formula_vec = torch.zeros((B, 60), dtype=torch.long)
    x0 = torch.full((B, max_l), pad_id, dtype=torch.long)
    tok_mask = torch.zeros((B, max_l), dtype=torch.bool)
    content_mask = torch.zeros((B, max_l), dtype=torch.bool)
    safe_lens = torch.zeros(B, dtype=torch.float32)

    for i, x in enumerate(batch):
        p = len(x["peak_mz"])
        peak_feats[i, :p] = torch.from_numpy(x["peak_feats"])
        peak_mz[i, :p] = torch.from_numpy(x["peak_mz"])
        peak_mask[i, :p] = True
        adduct_id[i] = x["adduct_id"]
        inst_id[i] = x["inst_id"]
        ce_bin[i] = x["ce_bin"]
        formula_vec[i] = torch.from_numpy(x["formula_vec"])
        L = len(x["ids"])
        x0[i, :L] = torch.tensor(x["ids"], dtype=torch.long)
        tok_mask[i, :L] = True
        if L > 2:
            content_mask[i, 1 : L - 1] = True
            safe_lens[i] = float(L - 2)

    return {
        "peak_feats": peak_feats,
        "peak_mz": peak_mz,
        "peak_mask": peak_mask,
        "adduct_id": adduct_id,
        "inst_id": inst_id,
        "ce_bin": ce_bin,
        "formula_vec": formula_vec,
        "x0": x0,
        "token_mask": tok_mask,
        "content_mask": content_mask,
        "safe_lens": safe_lens,
    }


def _init_dist():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45))
        return rank, world, local_rank, torch.device(f"cuda:{local_rank}")
    return 0, 1, 0, torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--run-name", type=str, default="unified_joint_v1")
    ap.add_argument("--mdlm-ckpt", type=str, required=True, help="Pretrained SAFE/SMILES MDLM checkpoint")
    ap.add_argument("--retsim-ckpt", type=str, default="", help="Optional Phase 1A/1B/2A SpecEncoder+Ret+Sim checkpoint")
    ap.add_argument("--bootstrapped-pt", nargs="*", default=[], help="Optional self-bootstrapped synthetic spectra .pt shards for Live-Peak MDLM co-training")
    ap.add_argument("--synth-batches-per-real", type=int, default=1, help="Number of synthetic live-peak MDLM batches per real MSG batch")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=2e-2)
    ap.add_argument("--dropout", type=float, default=-1.0, help="If >= 0, override model dropout")
    ap.add_argument("--sim-weight", type=float, default=4.0)
    ap.add_argument("--fp-weight", type=float, default=40.0)
    ap.add_argument("--synth-mdlm-weight", type=float, default=1.0)
    ap.add_argument("--n-hard-neg", type=int, default=8)
    ap.add_argument("--max-cuts", type=int, default=2)
    ap.add_argument("--max-frags", type=int, default=192)
    ap.add_argument("--use-pubchem-decoys", action="store_true", default=True)
    ap.add_argument("--augment-spectrum", action="store_true", default=True)
    ap.add_argument("--formula-drop-prob", type=float, default=0.25)
    ap.add_argument("--unshared-trunk", action="store_true", help="Ablation: unshare mol_trunk from mdlm trunk")
    ap.add_argument("--no-live-peaks", action="store_true", help="Ablation: disable live per-peak cross-attention")
    ap.add_argument("--freeze-verifier", action="store_true", default=False, help="Keep SpecEncoder+MolTrunk+Ret+Sim frozen while co-training MDLM + Live-Peak cross-attn")
    ap.add_argument("--verifier-lr-scale", type=float, default=0.1, help="LR multiplier for pretrained verifier modules")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rank, world, local_rank, device = _init_dist()
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    data_root = Path(args.data_root)
    ws = Path(args.workspace)
    cache_dir = ws / "data_cache"
    run_dir = ws / "runs" / args.run_name
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)

    ck_mdlm = torch.load(args.mdlm_ckpt, map_location="cpu", weights_only=False)
    rep_mode = ck_mdlm.get("repr", "safe")
    use_smiles = (rep_mode == "smiles")
    tok = SafeBPETokenizer.load(cache_dir / ("smiles_bpe_2048.json" if use_smiles else "safe_bpe_2048.json"))
    rows = load_massspecgym_tsv(data_root / "msgym" / "MassSpecGym1.5.tsv")
    train_rows = [r for r in rows if r["fold"].strip() == "train"]
    val_rows = [r for r in rows if r["fold"].strip() == "val"]

    holdout_iks = set((cache_dir / "holdout_inchikey14.txt").read_text().splitlines())
    panels = json.loads((cache_dir / "val_panels.json").read_text())
    debug_set = set(panels["val_debug_500"])
    val_debug_rows = [r for r in val_rows if r["identifier"].strip() in debug_set]
    if use_smiles:
        from rdkit import Chem as _Chem
        from unims_v2.chem import mol_from_smiles as _mfs
        train_safe_map = {}
        for r in train_rows:
            s = r["smiles"].strip()
            if s not in train_safe_map:
                m = _mfs(s)
                if m is not None:
                    train_safe_map[s] = _Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
    else:
        train_safe_map = json.loads((cache_dir / "msg_train_smiles_to_safe.json").read_text())

    all_smiles = list({r["smiles"].strip() for r in train_rows + val_rows})
    mass_cands, form_cands = {}, {}
    pubchem_decoys = None
    debug_cand_graphs = None
    if args.use_pubchem_decoys or rank == 0:
        mass_cands = json.loads((data_root / "msgym" / "MassSpecGym1.5_retrieval_candidates_mass.json").read_text())
        form_cands = json.loads((data_root / "msgym" / "MassSpecGym1.5_retrieval_candidates_formula.json").read_text())

    # Guard cold-start shared cache writes under multi-rank DDP (rank 0 writes, others wait then load)
    if rank == 0:
        mol_cache = build_mol_feature_cache(
            all_smiles,
            max_cuts=args.max_cuts,
            max_fragments=args.max_frags,
            workers=args.workers,
            cache_path=cache_dir / f"mol_cache_c{args.max_cuts}_f{args.max_frags}_canon.pkl",
        )
        if args.use_pubchem_decoys:
            pubchem_decoys = build_clean_train_pubchem_decoys(
                train_rows, mass_cands, form_cands, holdout_iks,
                cache_path=cache_dir / "train_pubchem_decoys_clean.pkl",
                workers=args.workers,
            )
    if world > 1:
        dist.barrier()
    if rank != 0:
        mol_cache = build_mol_feature_cache(
            all_smiles,
            max_cuts=args.max_cuts,
            max_fragments=args.max_frags,
            workers=1,
            cache_path=cache_dir / f"mol_cache_c{args.max_cuts}_f{args.max_frags}_canon.pkl",
        )
        if args.use_pubchem_decoys:
            pubchem_decoys = build_clean_train_pubchem_decoys(
                train_rows, mass_cands, form_cands, holdout_iks,
                cache_path=cache_dir / "train_pubchem_decoys_clean.pkl",
                workers=1,
            )
    f_decoys, mass_pool = _build_train_hard_decoy_pools(train_rows, mol_cache, holdout_iks)
    if rank == 0:
        debug_cand_graphs = precompute_val_cand_graphs(val_debug_rows, mass_cands, form_cands, mol_cache, workers=args.workers)

    synth_loader = None
    synth_sampler = None
    bt_paths = [p for p in (args.bootstrapped_pt or []) if p]
    if bt_paths:
        if not use_smiles:
            raise ValueError("--bootstrapped-pt in train_unified.py requires a canonical 2D SMILES MDLM checkpoint!")
        synth_ds = SelfBootstrappedMDLMDataset(
            bt_paths, tok, holdout_iks=holdout_iks, augment_spectrum=args.augment_spectrum,
        )
        if rank == 0:
            print(f"[Unified] Loaded Self-Bootstrapped Live-Peak MDLM dataset ({len(bt_paths)} shards): {len(synth_ds):,} spectra across {len(synth_ds.smiles):,} clean mols!", flush=True)
        synth_sampler = DistributedSampler(synth_ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed) if world > 1 else None
        synth_loader = DataLoader(
            synth_ds, batch_size=args.batch_size, shuffle=(synth_sampler is None), sampler=synth_sampler,
            num_workers=6, pin_memory=True, drop_last=True, persistent_workers=True,
            collate_fn=partial(collate_bootstrapped_mdlm, pad_id=tok.pad_id),
        )

    train_ds = PairedMSDataset(
        train_rows, mol_cache, smiles_to_safe=train_safe_map, tokenizer=tok,
        formula_to_decoys=f_decoys, mass_sorted_pool=mass_pool,
        pubchem_decoys=pubchem_decoys,
        n_hard_neg=args.n_hard_neg, is_train=True,
        augment_spectrum=args.augment_spectrum,
        spec_ce_drop_prob=(0.15 if args.augment_spectrum else 0.0),
        spec_inst_drop_prob=(0.10 if args.augment_spectrum else 0.0),
    )
    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True) if world > 1 else None
    loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler,
        num_workers=4, pin_memory=True, drop_last=True,
        collate_fn=partial(collate_paired_ms, mol_cache=mol_cache),
    )

    ck_rs = torch.load(args.retsim_ckpt, map_location="cpu", weights_only=False) if args.retsim_ckpt else None
    cfg_dict = dict(ck_mdlm["cfg"])
    if ck_rs is not None and "cfg" in ck_rs:
        for k_v in ("spec_dim", "spec_layers", "spec_heads", "frag_dim", "frag_layers", "frag_heads", "retrieval_proj_dim", "fp_dim"):
            if k_v in ck_rs["cfg"]:
                cfg_dict[k_v] = ck_rs["cfg"][k_v]
    cfg_dict["shared_trunk"] = not args.unshared_trunk
    cfg_dict["use_live_peaks"] = not args.no_live_peaks
    if args.dropout >= 0.0:
        cfg_dict["dropout"] = args.dropout
    cfg = UniMS2Config(**cfg_dict)
    model = UniMS2(cfg).to(device)

    # Load MDLM pretrained weights (trunk + mdlm_head), stripping any DDP `module.` prefix
    mdlm_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in ck_mdlm["model"].items()}
    if ck_rs is not None:
        mdlm_sd = {k: v for k, v in mdlm_sd.items() if not k.startswith(("spec_encoder.", "mol_adapter.", "retrieval_head.", "sim_head.", "mol_trunk."))}
    model.load_state_dict(mdlm_sd, strict=False)
    # Load SpecEncoder + MolAdapter + Retrieval + Sim weights if provided
    if ck_rs is not None:
        raw_rs = {(k[7:] if k.startswith("module.") else k): v for k, v in ck_rs["model"].items()}
        has_mol_trunk_in_rs = any(k.startswith("mol_trunk.") for k in raw_rs.keys())
        rs_state = {}
        for k, v in raw_rs.items():
            if k.startswith(("spec_encoder.", "mol_adapter.", "retrieval_head.", "sim_head.")):
                rs_state[k] = v
            elif args.unshared_trunk and k.startswith("mol_trunk."):
                rs_state[k] = v
            elif args.unshared_trunk and (not has_mol_trunk_in_rs) and k.startswith("trunk."):
                mk = k.replace("trunk.", "mol_trunk.", 1)
                if mk in model.state_dict() and model.state_dict()[mk].shape == v.shape:
                    rs_state[mk] = v
        # Fail-fast validation: ensure every expected verifier tensor merged cleanly!
        req_prefixes = ("spec_encoder.", "mol_adapter.", "retrieval_head.", "sim_head.") + (("mol_trunk.",) if args.unshared_trunk else ())
        expected_keys = [k for k in model.state_dict().keys() if k.startswith(req_prefixes)]
        missing_req = [k for k in expected_keys if k not in rs_state]
        if missing_req:
            raise RuntimeError(f"Verifier merge from {args.retsim_ckpt} missing {len(missing_req)} required keys (e.g. {missing_req[:5]})!")
        model.load_state_dict(rs_state, strict=False)
        if rank == 0:
            print(f"[Unified] Verified merge of all {len(rs_state)} verifier tensors from {args.retsim_ckpt} (remapped_mol_trunk={args.unshared_trunk and not has_mol_trunk_in_rs})", flush=True)

    if args.freeze_verifier:
        if not args.unshared_trunk:
            raise ValueError("--freeze-verifier requires --unshared-trunk so mol_trunk is separate from mdlm trunk!")
        if not args.retsim_ckpt:
            raise ValueError("--freeze-verifier requires --retsim-ckpt so a trained verifier is actually loaded!")
        for name, p in model.named_parameters():
            if name.startswith(("spec_encoder.", "mol_adapter.", "mol_trunk.", "retrieval_head.", "sim_head.")):
                p.requires_grad_(False)
        # Allow ONLY length_head to calibrate when retsim_ckpt was trained on a different repr (e.g., SAFE -> SMILES)!
        if use_smiles and ck_rs is not None and ck_rs.get("repr", "safe") != "smiles":
            for mod in model.spec_encoder.length_head.modules():
                if hasattr(mod, "reset_parameters"):
                    mod.reset_parameters()
            for p in model.spec_encoder.length_head.parameters():
                p.requires_grad_(True)
    elif use_smiles and ck_rs is not None and ck_rs.get("repr", "safe") != "smiles":
        # Reset stale SAFE length_head for SMILES token lengths even in joint shared co-training!
        for mod in model.spec_encoder.length_head.modules():
            if hasattr(mod, "reset_parameters"):
                mod.reset_parameters()

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=True) if world > 1 else model

    gen_params, ver_params, len_params = [], [], []
    for name, p in ddp_model.named_parameters():
        if not p.requires_grad:
            continue
        clean_name = name[7:] if name.startswith("module.") else name
        if clean_name.startswith("spec_encoder.length_head."):
            len_params.append(p)
        elif clean_name.startswith(("spec_encoder.", "mol_adapter.", "mol_trunk.", "retrieval_head.", "sim_head.")):
            ver_params.append(p)
        else:
            gen_params.append(p)
    param_groups = [{"params": gen_params, "lr": args.lr}]
    if ver_params:
        param_groups.append({"params": ver_params, "lr": args.lr * args.verifier_lr_scale})
    if len_params:
        param_groups.append({"params": len_params, "lr": max(args.lr * 10.0, 1e-3)})
    opt = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    total_steps = (args.epochs * len(loader)) // args.grad_accum
    warmup = min(500, total_steps // 10)

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / max(warmup, 1)
        prog = (step - warmup) / max(total_steps - warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    def _inf_synth(ldr, samp):
        ep_s = 0
        while True:
            ep_s += 1
            if samp is not None:
                samp.set_epoch(ep_s)
            for sb_item in ldr:
                yield sb_item

    synth_it = _inf_synth(synth_loader, synth_sampler) if synth_loader is not None else None
    cal_length_head = bool(args.freeze_verifier and use_smiles and ck_rs is not None and ck_rs.get("repr", "safe") != "smiles")

    step = 0
    micro_step = 0
    best_dn_score = -1.0
    opt.zero_grad(set_to_none=True)
    for epoch in range(1, args.epochs + 1):
        ddp_model.train()
        if args.freeze_verifier:
            # Keep frozen verifier modules strictly in .eval() so dropout never fires!
            raw_m = ddp_model.module if world > 1 else ddp_model
            raw_m.spec_encoder.eval()
            raw_m.mol_adapter.eval()
            raw_m.mol_trunk.eval()
            raw_m.retrieval_head.eval()
            raw_m.sim_head.eval()
        if sampler is not None:
            sampler.set_epoch(epoch)
        ep_logs: Dict[str, List[float]] = defaultdict(list)

        for batch in loader:
            pf = batch["peak_feats"].to(device, non_blocking=True)
            pmz = batch["peak_mz"].to(device, non_blocking=True)
            pmask = batch["peak_mask"].to(device, non_blocking=True)
            ad = batch["adduct_id"].to(device, non_blocking=True)
            inst = batch["inst_id"].to(device, non_blocking=True)
            ce = batch["ce_bin"].to(device, non_blocking=True)
            s_inst = batch["spec_inst_id"].to(device, non_blocking=True)
            s_ce = batch["spec_ce_bin"].to(device, non_blocking=True)
            ik_int = batch["ik_int"].to(device, non_blocking=True)
            fp_tgt = batch["fp_targets"].to(device, non_blocking=True)
            form_tgt = batch["formula_vec"].to(device, non_blocking=True)
            len_tgt = batch["safe_lens"].to(device, non_blocking=True)
            mol_b = _move_dict_to(batch["mol"], device)
            sb = _move_dict_to(batch["safe_batch"], device)
            has_form = (torch.rand(len(ad), device=device) >= args.formula_drop_prob)

            hard_mol = hard_valid = hard_B = hard_K = None
            if batch["hard_batch"] is not None:
                hb = batch["hard_batch"]
                hard_mol = _move_dict_to({k: hb[k] for k in ("atomic_nums", "atom_feats", "spd", "bond_mat", "atom_mask")}, device)
                hard_valid = hb["cand_valid"].to(device)
                hard_B, hard_K = hb["B"], hb["K"]

            sim_idx = batch["sim_eligible"].nonzero(as_tuple=True)[0]
            sim_kwargs = {}
            if len(sim_idx) > 0:
                sim_kwargs = {
                    "frag_masks": batch["frag_masks"][sim_idx].to(device),
                    "frag_valid": batch["frag_valid"][sim_idx].to(device),
                    "frag_depths": batch["frag_depths"][sim_idx].to(device),
                    "frag_mass_norm": batch["frag_mass_norm"][sim_idx].to(device),
                    "frag_mass_frac": batch["frag_mass_frac"][sim_idx].to(device),
                    "frag_atom_frac": batch["frag_atom_frac"][sim_idx].to(device),
                    "frag_is_parent": batch["frag_is_parent"][sim_idx].to(device),
                    "feasible_mask": batch["feasible_mask"][sim_idx].to(device),
                    "pred_bins": batch["pred_bins"][sim_idx].to(device),
                    "target_bins_list": [batch["target_bins_list"][i] for i in sim_idx.tolist()],
                    "target_vals_list": [batch["target_vals_list"][i] for i in sim_idx.tolist()],
                }

            # Always invoke ddp_model(...) directly so DDP synchronizes EVERY trainable gradient (including length_head)!
            if args.freeze_verifier:
                raw_for_spec = ddp_model.module if world > 1 else ddp_model
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    spec_out = raw_for_spec.encode_spectrum(
                        pf, pmz, pmask, ad, s_inst, s_ce, formula_vec=form_tgt, has_formula=has_form,
                    )
                    fp_probs = torch.sigmoid(spec_out["fp_logits"].float())
                    fp_probs_cal = fp_probs * (torch.rand_like(fp_probs) > 0.25).float()
                    b_idx, b_p, b_m = extract_active_fp_tokens(fp_probs_cal, threshold=0.25, max_bits=192)
                    pk_ctx = spec_out["peak_emb"] if cfg.use_live_peaks else None
                    pk_mask = pmask if cfg.use_live_peaks else None

                n_synth_here = args.synth_batches_per_real if synth_it is not None else 0
                r_denom = float(args.grad_accum)
                s_denom = float(args.grad_accum * max(n_synth_here, 1))
                sync_r = ddp_model.no_sync() if (world > 1 and n_synth_here > 0) else contextlib.nullcontext()
                with sync_r:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss, st = ddp_model(
                            mode=("mdlm_with_length" if cal_length_head else "mdlm"),
                            x0=sb["x0"], token_mask=sb["token_mask"], content_mask=sb["content_mask"],
                            formula_vec=form_tgt, has_formula=has_form,
                            fp_idx=b_idx, fp_probs=b_p, fp_mask=b_m,
                            peak_ctx=pk_ctx, peak_mask=pk_mask,
                            spec_global_emb=(spec_out["global_emb"] if cal_length_head else None),
                            len_targets=(len_tgt if cal_length_head else None),
                        )
                    (loss / r_denom).backward()

                # Self-Bootstrapped Live-Peak SMILES MDLM batches (20x-125x unique clean molecules!)
                for si_rep in range(n_synth_here):
                    syb = next(synth_it)
                    s_pf = syb["peak_feats"].to(device, non_blocking=True)
                    s_pmz = syb["peak_mz"].to(device, non_blocking=True)
                    s_pmask = syb["peak_mask"].to(device, non_blocking=True)
                    s_ad = syb["adduct_id"].to(device, non_blocking=True)
                    s_in = syb["inst_id"].to(device, non_blocking=True)
                    s_ce_b = syb["ce_bin"].to(device, non_blocking=True)
                    s_fm = syb["formula_vec"].to(device, non_blocking=True)
                    s_hf = (torch.rand(len(s_ad), device=device) >= args.formula_drop_prob) & (s_fm.sum(dim=-1) > 0)
                    s_x0 = syb["x0"].to(device, non_blocking=True)
                    s_tm = syb["token_mask"].to(device, non_blocking=True)
                    s_cm = syb["content_mask"].to(device, non_blocking=True)
                    s_lt = syb["safe_lens"].to(device, non_blocking=True)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        so_s = raw_for_spec.encode_spectrum(
                            s_pf, s_pmz, s_pmask, s_ad, s_in, s_ce_b, formula_vec=s_fm, has_formula=s_hf,
                        )
                        fp_s = torch.sigmoid(so_s["fp_logits"].float())
                        fp_s_cal = fp_s * (torch.rand_like(fp_s) > 0.25).float()
                        sbi, sbp, sbm = extract_active_fp_tokens(fp_s_cal, threshold=0.25, max_bits=192)
                        spk_ctx = so_s["peak_emb"] if cfg.use_live_peaks else None
                        spk_mask = s_pmask if cfg.use_live_peaks else None
                    is_last_s = (si_rep == n_synth_here - 1)
                    sync_s = ddp_model.no_sync() if (world > 1 and not is_last_s) else contextlib.nullcontext()
                    with sync_s:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            loss_s, st_s = ddp_model(
                                mode=("mdlm_with_length" if cal_length_head else "mdlm"),
                                x0=s_x0, token_mask=s_tm, content_mask=s_cm,
                                formula_vec=s_fm, has_formula=s_hf,
                                fp_idx=sbi, fp_probs=sbp, fp_mask=sbm,
                                peak_ctx=spk_ctx, peak_mask=spk_mask,
                                spec_global_emb=(so_s["global_emb"] if cal_length_head else None),
                                len_targets=(s_lt if cal_length_head else None),
                            )
                        (args.synth_mdlm_weight * loss_s / s_denom).backward()
                    ep_logs["mdlm_synth"].append(st_s.get("mdlm_loss", 0.0))
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, st = ddp_model(
                        mode="unified",
                        peak_feats=pf, peak_mz=pmz, peak_mask=pmask,
                        adduct_id=ad, inst_id=inst, ce_bin=ce,
                        spec_inst_id=s_inst, spec_ce_bin=s_ce,
                        ik_int=ik_int, fp_targets=fp_tgt, formula_vec=form_tgt,
                        has_formula=has_form, safe_lens=len_tgt,
                        mol=mol_b, x0=sb["x0"], token_mask=sb["token_mask"], content_mask=sb["content_mask"],
                        hard_mol=hard_mol, hard_valid=hard_valid, hard_B=hard_B, hard_K=hard_K,
                        sim_idx=sim_idx, sim_weight=args.sim_weight, fp_weight=args.fp_weight, **sim_kwargs,
                    )
                (loss / args.grad_accum).backward()

                # Self-Bootstrapped Live-Peak SMILES MDLM batches in joint shared co-training too!
                # Encodes synthetic spectra with spec_encoder under no_grad (never corrupts real verifier calibration)
                # and trains shared trunk + mdlm_head across all 5.68M clean molecules!
                if synth_it is not None and args.synth_batches_per_real > 0:
                    raw_for_spec = ddp_model.module if world > 1 else ddp_model
                    n_s = args.synth_batches_per_real
                    s_denom = float(args.grad_accum * n_s)
                    for si_rep in range(n_s):
                        syb = next(synth_it)
                        s_pf = syb["peak_feats"].to(device, non_blocking=True)
                        s_pmz = syb["peak_mz"].to(device, non_blocking=True)
                        s_pmask = syb["peak_mask"].to(device, non_blocking=True)
                        s_ad = syb["adduct_id"].to(device, non_blocking=True)
                        s_in = syb["inst_id"].to(device, non_blocking=True)
                        s_ce_b = syb["ce_bin"].to(device, non_blocking=True)
                        s_fm = syb["formula_vec"].to(device, non_blocking=True)
                        s_hf = (torch.rand(len(s_ad), device=device) >= args.formula_drop_prob) & (s_fm.sum(dim=-1) > 0)
                        s_x0 = syb["x0"].to(device, non_blocking=True)
                        s_tm = syb["token_mask"].to(device, non_blocking=True)
                        s_cm = syb["content_mask"].to(device, non_blocking=True)
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            was_t = raw_for_spec.spec_encoder.training
                            raw_for_spec.spec_encoder.eval()
                            so_s = raw_for_spec.encode_spectrum(
                                s_pf, s_pmz, s_pmask, s_ad, s_in, s_ce_b, formula_vec=s_fm, has_formula=s_hf,
                            )
                            if was_t:
                                raw_for_spec.spec_encoder.train()
                            fp_s = torch.sigmoid(so_s["fp_logits"].float())
                            fp_s_cal = fp_s * (torch.rand_like(fp_s) > 0.25).float()
                            sbi, sbp, sbm = extract_active_fp_tokens(fp_s_cal, threshold=0.25, max_bits=192)
                            spk_ctx = so_s["peak_emb"] if cfg.use_live_peaks else None
                            spk_mask = s_pmask if cfg.use_live_peaks else None
                        is_last_s = (si_rep == n_s - 1)
                        sync_s = ddp_model.no_sync() if (world > 1 and not is_last_s) else contextlib.nullcontext()
                        with sync_s:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                loss_s, st_s = ddp_model(
                                    mode="mdlm",
                                    x0=s_x0, token_mask=s_tm, content_mask=s_cm,
                                    formula_vec=s_fm, has_formula=s_hf,
                                    fp_idx=sbi, fp_probs=sbp, fp_mask=sbm,
                                    peak_ctx=spk_ctx, peak_mask=spk_mask,
                                )
                            (args.synth_mdlm_weight * loss_s / s_denom).backward()
                        ep_logs["mdlm_synth"].append(st_s.get("mdlm_loss", 0.0))

            ep_logs["mdlm"].append(st.get("mdlm_loss", 0.0))
            ep_logs["ret_acc"].append(st.get("ret_inbatch_acc", 0.0))
            if "sim_cos_train" in st:
                ep_logs["sim_cos"].append(st["sim_cos_train"])

            micro_step += 1
            if micro_step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                raw_m = ddp_model.module if world > 1 else ddp_model
                ema_d = min(0.998, (1 + step) / (10 + step))
                # Update EMA strictly on trainable parameters (preserves bit-for-bit frozen verifier weights!)
                with torch.no_grad():
                    for pe, pm in zip(ema_model.parameters(), raw_m.parameters()):
                        if pm.requires_grad:
                            pe.mul_(ema_d).add_(pm, alpha=1.0 - ema_d)

        if rank == 0:
            gates = [float(torch.tanh(l.peak_gate).item()) for l in ema_model.trunk.layers]
            ms_str = f" mdlm_synth={np.mean(ep_logs['mdlm_synth']):.3f}" if ep_logs.get("mdlm_synth") else ""
            print(
                f"[Unified Ep {epoch:02d}/{args.epochs}] mdlm={np.mean(ep_logs['mdlm']):.3f}{ms_str} "
                f"ret_acc={np.mean(ep_logs['ret_acc']):.3f} sim_cos={np.mean(ep_logs.get('sim_cos', [0])):.3f} "
                f"peak_gate_abs_mean={np.mean(np.abs(gates)):.4f}",
                flush=True,
            )
            if epoch % args.eval_every == 0 or epoch == args.epochs:
                ev_rs = {}
                if (not args.freeze_verifier) or (epoch == args.epochs):
                    # Always replay verifier on final epoch (even when frozen) to prove merged ckpt preserves Gate 1A/1B!
                    ev_rs = evaluate_pilot(
                        ema_model, val_debug_rows, mass_cands, form_cands, mol_cache, device,
                        run_audits=False, cand_graph_cache=debug_cand_graphs, workers=args.workers,
                    )
                # Evaluate on deduplicated distinct molecules from val_debug_500 (strict SMILES when use_smiles!)
                seen_val_s = set()
                val_uniq = []
                for vr in val_debug_rows:
                    vs = vr["smiles"].strip()
                    if vs not in seen_val_s:
                        seen_val_s.add(vs)
                        val_uniq.append(vr)
                ev_dn = run_closed_loop_denovo(
                    ema_model, tok, val_uniq, device, mode="open_loop",
                    total_draws=32, n_steps=(None if use_smiles else 32),
                    use_live_peaks=cfg.use_live_peaks, known_formula=True,
                    strict_smiles=use_smiles,
                )
                rs_str = ""
                if ev_rs:
                    rs_str = (
                        f"Ret Mass@1={100*ev_rs['retrieval_mass']['hit@1']:.2f}% Form@1={100*ev_rs['retrieval_formula']['hit@1']:.2f}% | "
                        f"Sim Cos={ev_rs['simulation']['cosine']:.4f} | "
                    )
                print(
                    f"  [VAL] {rs_str}"
                    f"DeNovo ({len(val_uniq)} mols) Top1={100*ev_dn['final_metrics']['top1_acc']:.2f}% Top10={100*ev_dn['final_metrics']['top10_acc']:.2f}% "
                    f"RawHit={100*ev_dn['final_metrics']['raw_hit_any']:.2f}% Tani={ev_dn['final_metrics']['top1_tanimoto']:.4f} "
                    f"Valid={100*ev_dn['final_metrics']['raw_validity']:.1f}% Form={100*ev_dn['final_metrics']['raw_formula_match']:.1f}%",
                    flush=True,
                )
                torch.save({"cfg": cfg.__dict__, "model": ema_model.state_dict(), "epoch": epoch, "repr": rep_mode}, run_dir / "latest_ema.pt")
                fm_dn = ev_dn["final_metrics"]
                dn_score = (
                    float(fm_dn["top1_acc"])
                    + 0.3 * float(fm_dn["top10_acc"])
                    + 0.2 * float(fm_dn["top1_tanimoto"])
                    + 0.2 * float(fm_dn["raw_formula_match"])
                )
                if dn_score > best_dn_score:
                    best_dn_score = dn_score
                    torch.save({"cfg": cfg.__dict__, "model": ema_model.state_dict(), "epoch": epoch, "repr": rep_mode}, run_dir / "best_ema.pt")
                save_json({"epoch": epoch, "repr": rep_mode, "ret_sim": ev_rs, "denovo_uniq": ev_dn, "dn_score": dn_score}, run_dir / f"val_ep{epoch}.json")

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
