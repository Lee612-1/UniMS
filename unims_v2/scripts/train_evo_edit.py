"""Pillar 3 (UniMS 3.0): Attribution-Guided Variable-Length Editable-Token Refinement (EvoEdit).

Bridges DPLM-Evo / LLaDA 2.2 editable-token (DEL / INS / SUB) generation with UniMS's unique
per-atom bidirectional attribution (`S_a^ret` from Peak<->Atom MaxSim + `S_a^sim` from DAG-3 Sim):
  1. Frozen `mol_trunk` encodes a candidate draft molecule `m_draft` into per-atom tokens `H_draft`.
  2. Each atom token is annotated with its continuous attribution `c_a` in [-1, 1] and discrete action
     state (`0=DEL/EDIT` vs `1=KEEP`) via an output-gated `DraftCrossAttn` inside `FormulaExactARHead`
     (exact zero-logit-diff parity at `draft_gate == 0`!).
  3. The causal SMILES decoder outputs a VARIABLE-LENGTH edited molecule while preserving exact
     heavy-atom conservation & balanced parentheses!

Hardened training safeguards (audited):
  - Trial-copy + immediate sanitization on DEL so `GetTotalNumHs()` is never stale for subsequent INS.
  - Strict `_smilesAtomOutputOrder` permutation validation (`sorted(order) == list(range(n_a))`; zero silent fallback).
  - Deterministic per-(seed, epoch, idx) mutation RNG; `persistent_workers=(args.workers > 0)`.
  - Isolated frozen `mol_trunk` + pre-loop `.eval()` on all frozen encoders; full `ar_lora` loader parity.
  - Global valid-token-weighted DDP cross-entropy averaging across variable-length batches.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import multiprocessing as mp
import os
import random
import time
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from rdkit import Chem
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from unims_v2.chem import formula_to_vector, mol_formula, mol_from_smiles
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
from unims_v2.data.manifests import load_massspecgym_tsv
from unims_v2.models.ar_decoder import inject_lora_into_trunk
from unims_v2.models.mol_encoder import collate_mol_graphs, featurize_mol_graph
from unims_v2.models.unims import UniMS2, UniMS2Config
from unims_v2.scripts.train_ar_lora_adapt import _calibrated_band_fp, _compute_batch_subform
from unims_v2.spectra import parse_peak_csv, select_and_featurize_peaks
from unims_v2.tokenizer import SafeBPETokenizer


_ADD_SUBS = ("C", "O", "N", "CC", "CO", "CN", "F", "Cl", "C=O", "OC", "NC", "CCC", "C(=O)O")
_SWAP_Z = {6: (7, 8), 7: (6, 8), 8: (7, 6, 16), 16: (8, 6), 9: (17, 6), 17: (9, 35, 6)}


def mutate_mol_with_exact_labels(
    mol: Chem.Mol,
    rng: random.Random,
    noise_std: float = 0.18,
    flip_prob: float = 0.08,
    forced_ops: Optional[List[str]] = None,
) -> Optional[Tuple[str, np.ndarray, np.ndarray]]:
    """Apply 1-3 realistic chemical DEL/INS/SUB edits and return `(canon_draft_smiles, support_c_a, keep_mask)`.

    Sanitizes every intermediate mutation so valence / implicit-H counts stay exact, and strictly validates
    RDKit's `_smilesAtomOutputOrder` permutation so per-atom labels align 1-to-1 with `featurize_mol_graph`!
    """
    if mol is None or mol.GetNumAtoms() < 5:
        return None
    base_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    m = Chem.MolFromSmiles(base_smi)
    if m is None or m.GetNumAtoms() < 5:
        return None

    rw = Chem.RWMol(m)
    for atom in rw.GetAtoms():
        atom.SetIntProp("orig", 1)

    ops = list(forced_ops) if forced_ops is not None else [rng.choice(["del_branch", "ins_sub", "sub_atom"]) for _ in range(rng.choice([1, 2, 2, 3]))]
    did_edit = False
    for op in ops:
        n_cur = rw.GetNumAtoms()
        if n_cur < 4:
            break

        if op == "del_branch":
            leaves = [a.GetIdx() for a in rw.GetAtoms() if a.GetDegree() == 1 and (not a.IsInRing())]
            if leaves and n_cur > 5:
                idx = rng.choice(leaves)
                rw_try = Chem.RWMol(rw)
                nbrs = [nb.GetIdx() for nb in rw_try.GetAtomWithIdx(idx).GetNeighbors()]
                rw_try.RemoveAtom(idx)
                for nb in nbrs:
                    new_nb = nb - 1 if nb > idx else nb
                    if 0 <= new_nb < rw_try.GetNumAtoms() and rng.random() < 0.5:
                        rw_try.GetAtomWithIdx(new_nb).SetIntProp("orig", 0)
                try:
                    Chem.SanitizeMol(rw_try)
                    rw = rw_try
                    did_edit = True
                except Exception:
                    pass

        elif op == "ins_sub":
            hosts = [a.GetIdx() for a in rw.GetAtoms() if a.GetTotalNumHs() > 0]
            if hosts and n_cur < 64:
                host = rng.choice(hosts)
                sub_mol = Chem.MolFromSmiles(rng.choice(_ADD_SUBS))
                if sub_mol is not None and sub_mol.GetNumAtoms() > 0:
                    comb = Chem.CombineMols(rw.GetMol(), sub_mol)
                    rw_try = Chem.RWMol(comb)
                    for idx_new in range(n_cur, rw_try.GetNumAtoms()):
                        rw_try.GetAtomWithIdx(idx_new).SetIntProp("orig", 0)
                    rw_try.AddBond(host, n_cur, Chem.rdchem.BondType.SINGLE)
                    try:
                        Chem.SanitizeMol(rw_try)
                        rw = rw_try
                        did_edit = True
                    except Exception:
                        pass

        elif op == "sub_atom":
            cands = [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() in _SWAP_Z and (not a.GetIsAromatic())]
            if cands:
                idx = rng.choice(cands)
                old_z = rw.GetAtomWithIdx(idx).GetAtomicNum()
                new_z = rng.choice(_SWAP_Z[old_z])
                rw_try = Chem.RWMol(rw)
                rw_try.GetAtomWithIdx(idx).SetAtomicNum(new_z)
                rw_try.GetAtomWithIdx(idx).SetNumExplicitHs(0)
                rw_try.GetAtomWithIdx(idx).SetFormalCharge(0)
                rw_try.GetAtomWithIdx(idx).SetIntProp("orig", 0)
                try:
                    Chem.SanitizeMol(rw_try)
                    rw = rw_try
                    did_edit = True
                except Exception:
                    pass

    if not did_edit:
        return None
    try:
        out_mol = rw.GetMol()
        Chem.SanitizeMol(out_mol)
    except Exception:
        return None
    if out_mol.GetNumAtoms() < 3:
        return None

    frags = Chem.GetMolFrags(out_mol, asMols=True, sanitizeFrags=True)
    if len(frags) > 1:
        out_mol = max(frags, key=lambda x: x.GetNumAtoms())

    canon_smi = Chem.MolToSmiles(out_mol, canonical=True, isomericSmiles=False)
    if canon_smi == base_smi:
        return None
    if not out_mol.HasProp("_smilesAtomOutputOrder"):
        return None
    order_str = out_mol.GetProp("_smilesAtomOutputOrder")
    n_a = out_mol.GetNumAtoms()
    order = [int(x) for x in order_str.strip("[] \n,").split(",") if x.strip()]
    if len(order) != n_a or sorted(order) != list(range(n_a)):
        return None

    reparsed = Chem.MolFromSmiles(canon_smi)
    if reparsed is None or reparsed.GetNumAtoms() != n_a:
        return None

    orig_flags = np.empty(n_a, dtype=np.bool_)
    for new_i, old_i in enumerate(order):
        at = out_mol.GetAtomWithIdx(old_i)
        orig_flags[new_i] = bool(at.GetIntProp("orig")) if at.HasProp("orig") else True

    keep = orig_flags.copy()
    if flip_prob > 0.0:
        flips = np.array([rng.random() < flip_prob for _ in range(n_a)], dtype=np.bool_)
        keep = keep ^ flips
    c_a = np.where(
        keep,
        np.array([rng.uniform(0.30, 0.95) for _ in range(n_a)], dtype=np.float32),
        np.array([rng.uniform(-0.95, -0.25) for _ in range(n_a)], dtype=np.float32),
    )
    if noise_std > 0.0:
        c_a = c_a + np.array([rng.gauss(0.0, noise_std) for _ in range(n_a)], dtype=np.float32)
    c_a = np.clip(c_a, -1.0, 1.0).astype(np.float32)
    return canon_smi, c_a, keep


class EvoEditMSDataset(Dataset):
    """Real MassSpecGym train spectra paired deterministically with mutated `(draft, c_a, keep)` pairs."""

    def __init__(
        self,
        rows: List[Dict[str, str]],
        tok: SafeBPETokenizer,
        no_draft_prob: float = 0.20,
        seed: int = 42,
    ):
        self.tok = tok
        self.no_draft_prob = float(no_draft_prob)
        self.seed = int(seed)
        self._epoch = mp.Value("i", 0)
        self.records: List[Dict[str, object]] = []
        smi_cache: Dict[str, Tuple[str, np.ndarray, List[int]]] = {}
        for r in rows:
            s = r["smiles"].strip()
            if s not in smi_cache:
                m = mol_from_smiles(s)
                if m is None or m.GetNumAtoms() < 5:
                    continue
                csmi = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                fvec, _ = formula_to_vector(mol_formula(m))
                ids = tok.encode(csmi, add_special=True)
                if len(ids) > 128:
                    continue
                smi_cache[s] = (csmi, fvec, ids)
            csmi, fvec, ids = smi_cache[s]
            self.records.append({"row": r, "csmi": csmi, "fvec": fvec, "ids": ids})

    def set_epoch(self, epoch: int) -> None:
        self._epoch.value = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rec = self.records[idx]
        r = rec["row"]
        # Strictly deterministic RNG from (seed, shared_epoch, idx) — updates across persistent workers!
        rng = random.Random(self.seed * 1_000_003 + int(self._epoch.value) * 100_003 + idx * 131)

        mz, it = parse_peak_csv(r["mzs"], r["intensities"])
        prec = float(r["precursor_mz"])
        pf_np, pm_np = select_and_featurize_peaks(mz, it, prec)
        ad_str = (r.get("adduct") or "[M+H]+").strip()
        ad_id = ADDUCT_TO_ID.get(ad_str, ADDUCT_UNK_ID)
        inorm = normalize_instrument(r.get("instrument_type"))
        in_id = INSTRUMENT_TO_ID.get(inorm, INSTRUMENT_UNK_ID) if inorm else INSTRUMENT_UNK_ID
        ce_raw = r.get("collision_energy")
        ce_v = float(ce_raw) if (ce_raw is not None and str(ce_raw).strip() not in ("", "nan", "None")) else None
        ce_id = ce_to_bin(ce_v)

        use_draft = (rng.random() >= self.no_draft_prob)
        draft_g = draft_c = draft_k = None
        if use_draft:
            tmol = Chem.MolFromSmiles(rec["csmi"])
            mut = mutate_mol_with_exact_labels(tmol, rng)
            if mut is not None:
                dsmi, c_a, keep = mut
                dmol = Chem.MolFromSmiles(dsmi)
                if dmol is not None and dmol.GetNumAtoms() == len(c_a):
                    try:
                        draft_g = featurize_mol_graph(dmol)
                        draft_c = c_a
                        draft_k = keep
                    except Exception:
                        draft_g = None

        return {
            "peak_feats": pf_np,
            "peak_mz": pm_np,
            "adduct_id": ad_id,
            "inst_id": in_id,
            "ce_bin": ce_id,
            "fvec": rec["fvec"],
            "ids": rec["ids"],
            "draft_g": draft_g,
            "draft_c": draft_c,
            "draft_k": draft_k,
        }


def collate_evo_edit(items: List[Dict[str, object]], pad_id: int = 0) -> Dict[str, object]:
    B = len(items)
    max_p = max(len(x["peak_mz"]) for x in items)
    pdim = items[0]["peak_feats"].shape[-1]
    peak_feats = torch.zeros((B, max_p, pdim), dtype=torch.float32)
    peak_mz = torch.zeros((B, max_p), dtype=torch.float32)
    peak_mask = torch.zeros((B, max_p), dtype=torch.bool)
    max_l = max(len(x["ids"]) for x in items)
    x0 = torch.full((B, max_l), pad_id, dtype=torch.long)
    tok_mask = torch.zeros((B, max_l), dtype=torch.bool)

    ad_id = torch.zeros(B, dtype=torch.long)
    in_id = torch.zeros(B, dtype=torch.long)
    ce_id = torch.zeros(B, dtype=torch.long)
    fvec = torch.zeros((B, len(items[0]["fvec"])), dtype=torch.long)

    draft_graphs: List[Dict[str, np.ndarray]] = []
    draft_idx_map: List[int] = []
    for i, x in enumerate(items):
        p = len(x["peak_mz"])
        peak_feats[i, :p] = torch.from_numpy(x["peak_feats"])
        peak_mz[i, :p] = torch.from_numpy(x["peak_mz"])
        peak_mask[i, :p] = True
        l = len(x["ids"])
        x0[i, :l] = torch.tensor(x["ids"], dtype=torch.long)
        tok_mask[i, :l] = True
        ad_id[i] = x["adduct_id"]
        in_id[i] = x["inst_id"]
        ce_id[i] = x["ce_bin"]
        fvec[i] = torch.from_numpy(x["fvec"])
        if x["draft_g"] is not None:
            draft_graphs.append(x["draft_g"])
            draft_idx_map.append(i)

    out: Dict[str, object] = {
        "peak_feats": peak_feats,
        "peak_mz": peak_mz,
        "peak_mask": peak_mask,
        "adduct_id": ad_id,
        "inst_id": in_id,
        "ce_bin": ce_id,
        "formula_vec": fvec,
        "x0": x0,
        "token_mask": tok_mask,
        "has_draft": len(draft_graphs) > 0,
    }
    if draft_graphs:
        dg_batch = collate_mol_graphs(draft_graphs)
        max_a = dg_batch["atom_mask"].shape[1]
        d_mask = torch.zeros((B, max_a), dtype=torch.bool)
        d_sup = torch.zeros((B, max_a), dtype=torch.float32)
        d_keep = torch.zeros((B, max_a), dtype=torch.bool)
        for orig_i in draft_idx_map:
            c_a = items[orig_i]["draft_c"]
            k_a = items[orig_i]["draft_k"]
            na = len(c_a)
            d_mask[orig_i, :na] = True
            d_sup[orig_i, :na] = torch.from_numpy(c_a)
            d_keep[orig_i, :na] = torch.from_numpy(k_a)
        out["draft_graphs"] = dg_batch
        out["draft_idx_map"] = torch.tensor(draft_idx_map, dtype=torch.long)
        out["draft_atom_mask"] = d_mask
        out["draft_atom_support"] = d_sup
        out["draft_keep_mask"] = d_keep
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=str, required=True)
    ap.add_argument("--run-name", type=str, default="unims3_evo_edit_768d")
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--trunk-lr", type=float, default=2.5e-5)
    ap.add_argument("--freeze-trunk", action="store_true", help="Freeze GRPO-trained AR trunk bit-for-bit; train ONLY the 3.84M DraftCrossAttn EditAdapter!")
    ap.add_argument("--no-draft-prob", type=float, default=0.20)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rank, world, local_rank, device = _init_dist()
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    use_amp = (device.type == "cuda")

    ws = Path(args.workspace)
    cache_dir = ws / "data_cache"
    run_dir = ws / "runs" / args.run_name
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    tok = SafeBPETokenizer.load(cache_dir / "smiles_bpe_2048.json")
    rows = load_massspecgym_tsv(Path(args.data_root) / "msgym/MassSpecGym1.5.tsv")
    train_rows = [r for r in rows if r["fold"].strip() == "train"]

    ds = EvoEditMSDataset(train_rows, tok, no_draft_prob=args.no_draft_prob, seed=args.seed)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed) if world > 1 else None
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler,
        num_workers=args.workers, pin_memory=(device.type == "cuda"), drop_last=True,
        persistent_workers=(args.workers > 0),
        collate_fn=partial(collate_evo_edit, pad_id=tok.pad_id),
    )

    ck = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    cfg_d = dict(ck["cfg"])
    was_shared = bool(cfg_d.get("shared_trunk", True))
    cfg_d["shared_trunk"] = False  # isolate frozen mol_trunk from trainable decoder trunk!
    cfg_d["use_edit_adapter"] = True
    cfg = UniMS2Config(**cfg_d)
    model = UniMS2(cfg).to(device)
    if ck.get("decoder") == "ar_lora":
        inject_lora_into_trunk(
            model.trunk,
            rank=int(ck.get("lora_rank", 32)),
            alpha=float(ck.get("lora_alpha", 64.0)),
            dropout=0.0,
            adapt_self_attn=True,
            adapt_cross_attn=True,
            train_peak_branch=bool(cfg.use_live_peaks),
        )
        model = model.to(device)

    raw_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in ck["model"].items()}
    if was_shared and not any(k.startswith("mol_trunk.") for k in raw_sd):
        # Merge any AR-LoRA self-attention deltas into plain mol_trunk weights cleanly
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
    load_sd = {k: v for k, v in raw_sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
    missing = [k for k in cur_sd if k not in load_sd]
    bad_missing = [k for k in missing if not k.startswith("ar_head.draft_")]
    if bad_missing:
        raise RuntimeError(f"Unexpected missing keys when loading {args.base_ckpt}: {bad_missing[:8]}")
    model.load_state_dict(load_sd, strict=False)

    # Freeze verifier bit-for-bit; train EditAdapter (+ optional gentle AR trunk when not --freeze-trunk)!
    for p in model.parameters():
        p.requires_grad_(False)
    edit_params = []
    for name, p in model.ar_head.named_parameters():
        if name.startswith("draft_"):
            p.requires_grad_(True)
            edit_params.append(p)
    trunk_params = []
    if not args.freeze_trunk:
        for p in model.trunk.parameters():
            p.requires_grad_(True)
        trunk_params = list(model.trunk.parameters())
    all_train = edit_params + trunk_params

    # Set frozen modules to eval() BEFORE the very first batch!
    model.train()
    model.spec_encoder.eval()
    model.mol_adapter.eval()
    model.mol_trunk.eval()
    model.retrieval_head.eval()
    model.sim_head.eval()
    if args.freeze_trunk:
        model.trunk.eval()

    if rank == 0:
        print(
            f"[EvoEdit] Loaded {len(load_sd)}/{len(cur_sd)} tensors from {args.base_ckpt} | "
            f"edit_adapter={sum(p.numel() for p in edit_params)/1e6:.2f}M + trunk={sum(p.numel() for p in trunk_params)/1e6:.2f}M (freeze_trunk={args.freeze_trunk})",
            flush=True,
        )

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=True) if world > 1 else model

    param_groups = [{"params": edit_params, "lr": args.lr}]
    if trunk_params:
        param_groups.append({"params": trunk_params, "lr": args.trunk_lr})
    opt = torch.optim.AdamW(param_groups, weight_decay=2e-2, betas=(0.9, 0.98))
    warmup = min(300, max(50, args.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / max(warmup, 1) if s < warmup else 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(args.steps - warmup, 1))),
    )

    def _inf():
        ep = 0
        while True:
            ep += 1
            ds.set_epoch(ep)
            if sampler is not None:
                sampler.set_epoch(ep)
            for b in loader:
                yield b

    it_loader = _inf()
    raw_m = ddp_model.module if world > 1 else ddp_model
    use_sf = bool(cfg.use_subform)
    use_lp = bool(cfg.use_live_peaks)
    losses, accs = [], []
    t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        b = next(it_loader)
        pf = b["peak_feats"].to(device, non_blocking=True)
        pmz = b["peak_mz"].to(device, non_blocking=True)
        pmask = b["peak_mask"].to(device, non_blocking=True)
        ad = b["adduct_id"].to(device, non_blocking=True)
        inst = b["inst_id"].to(device, non_blocking=True)
        ce = b["ce_bin"].to(device, non_blocking=True)
        fvec = b["formula_vec"].to(device, non_blocking=True)
        x0 = b["x0"].to(device, non_blocking=True)
        tmask = b["token_mask"].to(device, non_blocking=True)
        B = len(ad)
        hf = torch.ones(B, dtype=torch.bool, device=device)

        sf = (
            _compute_batch_subform(b["peak_mz"].numpy(), b["peak_mask"].numpy(), b["formula_vec"].numpy(), b["adduct_id"].numpy(), device)
            if use_sf else None
        )
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            so = raw_m.encode_spectrum(pf, pmz, pmask, ad, inst, ce, formula_vec=fvec, has_formula=hf, subform_feats=sf)
            fp_p = torch.sigmoid(so["fp_logits"].float())
            fp_dense, b_idx, b_p, b_m = _calibrated_band_fp(fp_p, fvec, hf)
            pk_ctx = so["peak_emb"].detach() if use_lp else None
            pk_m = pmask if use_lp else None

            d_emb = d_mask = d_sup = d_keep = None
            if b["has_draft"]:
                dg = {k: v.to(device, non_blocking=True) for k, v in b["draft_graphs"].items()}
                ha_sub, _ = raw_m.encode_molecule(**dg, for_sim=False)
                max_a = ha_sub.shape[1]
                d_emb = torch.zeros((B, max_a, ha_sub.shape[-1]), dtype=ha_sub.dtype, device=device)
                idx_map = b["draft_idx_map"].to(device, non_blocking=True)
                d_emb[idx_map] = ha_sub
                d_mask = b["draft_atom_mask"].to(device, non_blocking=True)
                d_sup = b["draft_atom_support"].to(device, non_blocking=True)
                d_keep = b["draft_keep_mask"].to(device, non_blocking=True)

        ddp_model.train()
        raw_m.spec_encoder.eval()
        raw_m.mol_adapter.eval()
        raw_m.mol_trunk.eval()
        raw_m.retrieval_head.eval()
        raw_m.sim_head.eval()
        if args.freeze_trunk:
            raw_m.trunk.eval()

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss, st = ddp_model(
                mode="ar",
                x0=x0, token_mask=tmask,
                formula_vec=fvec, has_formula=hf,
                fp_idx=b_idx, fp_probs=b_p, fp_mask=b_m, fp_dense=fp_dense,
                peak_ctx=pk_ctx, peak_mask=pk_m,
                draft_atom_emb=d_emb, draft_atom_mask=d_mask,
                draft_atom_support=d_sup, draft_keep_mask=d_keep,
                label_smoothing=0.0,
            )

        # Recover exact global token-mean cross-entropy across variable-length DDP batches
        loss_scaled = loss
        if world > 1:
            local_toks = torch.tensor([float(st["n_valid_tokens"])], device=device)
            global_toks = local_toks.clone()
            dist.all_reduce(global_toks, op=dist.ReduceOp.SUM)
            loss_scaled = loss * (float(world) * local_toks / global_toks.clamp(min=1.0))

        loss_scaled.backward()
        torch.nn.utils.clip_grad_norm_(all_train, 1.0)
        opt.step()
        sched.step()

        ema_d = min(0.995, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, pm in zip(ema_model.trunk.parameters(), raw_m.trunk.parameters()):
                pe.mul_(ema_d).add_(pm, alpha=1.0 - ema_d)
            for pe, pm in zip(ema_model.ar_head.parameters(), raw_m.ar_head.parameters()):
                pe.mul_(ema_d).add_(pm, alpha=1.0 - ema_d)

        losses.append(st["ar_loss"])
        accs.append(st["ar_acc"])
        if rank == 0 and (step % 200 == 0 or step == 1):
            dg_val = float(torch.tanh(raw_m.ar_head.draft_gate).item())
            print(
                f"[EvoEdit Step {step:04d}/{args.steps} ({(time.perf_counter()-t0)/60:.1f}m)] "
                f"edit_ar_loss={np.mean(losses):.4f} acc={100*np.mean(accs):.2f}% draft_gate={dg_val:+.4f}",
                flush=True,
            )
            losses.clear()
            accs.clear()

        if rank == 0 and (step % args.eval_every == 0 or step == args.steps):
            payload = dict(ck)
            payload["cfg"] = cfg.__dict__
            payload["model"] = ema_model.state_dict()
            payload["evo_edit_step"] = step
            torch.save(payload, run_dir / f"ckpt_step{step}.pt")
            torch.save(payload, run_dir / "best.pt")

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
