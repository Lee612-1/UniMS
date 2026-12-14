"""Stage 1 (UniMS 2.5): 4xA800 DDP Pretraining of Formula-Exact Autoregressive Canonical 2D SMILES BPE.

Trains a 12L 768d Causal Transformer (`SharedChemTrunk(causal=True)` + `FormulaExactARHead`) on ALL
2.84M strictly audited `tani < 0.70` molecules (`mols_2.5M_datasafe.tsv` + `coconut_datasafe_tani070.tsv` x3)
with BOTH:
  - Continuous 4096-d Fingerprint projection (`fp_dense`) AND Top-K active FP bit tokens
  - OOF-Posterior-Calibrated Noise Augmentation (covering both clean oracle AND realistic `fn=0.20..0.72, fp=3..32`
    soft/binary posteriors so zero-shot transfer to real spectrum posteriors is seamless!)
  - Formula-Exact + Parenthesis-Balanced Causal Decoding validation (ZERO oracle length!) every `eval_every` steps.
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from rdkit import Chem
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from unims_v2.chem import formula_to_vector, inchikey14, mol_formula, mol_from_smiles, morgan_fp
from unims_v2.constants import DEFAULT_DATA_ROOT, DEFAULT_WORKSPACE
from unims_v2.data.manifests import load_massspecgym_tsv, save_json, sha256_file
from unims_v2.evaluator import evaluate_denovo_predictions
from unims_v2.models.ar_decoder import compute_vocab_paren_tables
from unims_v2.models.mdlm import extract_active_fp_tokens
from unims_v2.models.unims import UniMS2, UniMS2Config
from unims_v2.tokenizer import SafeBPETokenizer


def _init_dist() -> Tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45))
        return rank, world, local_rank, torch.device(f"cuda:{local_rank}")
    return 0, 1, 0, torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CanonicalSmilesARDataset(Dataset):
    """High-throughput dataset of strictly audited stereo-free Canonical 2D SMILES with posterior-calibrated FP noise."""

    def __init__(
        self,
        corpus_sources: List[Tuple[Path, int]],
        tok: SafeBPETokenizer,
        max_len: int = 80,
        fp_drop_prob: float = 0.10,
        precanon: bool = False,
    ):
        self.tok = tok
        self.max_len = max_len
        self.fp_drop_prob = fp_drop_prob
        self.precanon = bool(precanon)
        self.smiles: List[str] = []
        self.formulas: List[str] = []

        for path, repeat in corpus_sources:
            sub_s, sub_f = [], []
            with open(path, "r", encoding="utf-8") as f:
                rdr = csv.DictReader(f, delimiter="\t")
                for row in rdr:
                    s = (row.get("smiles") or row.get("safe") or "").strip()
                    fm = (row.get("formula") or "").strip()
                    if s:
                        sub_s.append(s)
                        sub_f.append(fm)
            for _ in range(max(1, repeat)):
                self.smiles.extend(sub_s)
                self.formulas.extend(sub_f)
        if not self.smiles:
            raise ValueError(f"CanonicalSmilesARDataset loaded 0 molecules from {corpus_sources}!")

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        smi = self.smiles[idx]
        mol = mol_from_smiles(smi)
        if mol is None or mol.GetNumAtoms() == 0:
            smi = self.smiles[0]
            mol = mol_from_smiles(smi)
        csmi = smi if self.precanon else Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        ids = self.tok.encode(csmi)
        if len(ids) > self.max_len - 2:
            ids = ids[: self.max_len - 2]
        seq = [self.tok.bos_id] + ids + [self.tok.eos_id]

        fm = self.formulas[idx] or mol_formula(mol)
        fvec, ok = formula_to_vector(fm)
        fp = morgan_fp(mol, n_bits=4096, radius=2, as_numpy=True).astype(np.float32)

        # Posterior-calibrated noise covering BOTH clean oracle, binary calibrated bands, AND soft real posteriors!
        u = np.random.random()
        if u < self.fp_drop_prob:
            fp_in = np.zeros_like(fp)
        elif u < self.fp_drop_prob + 0.20:
            fp_in = fp  # clean oracle binary
        else:
            on_idx = np.flatnonzero(fp > 0.5)
            off_idx = np.flatnonzero(fp <= 0.5)
            fn_rate = np.random.uniform(0.18, 0.72)
            n_fp = int(np.random.uniform(2, 34))
            soft_mode = (np.random.random() < 0.55)
            fp_in = np.zeros_like(fp)
            if len(on_idx):
                keep = on_idx[np.random.random(len(on_idx)) >= fn_rate]
                if len(keep):
                    fp_in[keep] = np.random.uniform(0.30, 0.98, size=len(keep)).astype(np.float32) if soft_mode else 1.0
            if n_fp > 0 and len(off_idx):
                pick = np.random.choice(off_idx, size=min(n_fp, len(off_idx)), replace=False)
                fp_in[pick] = np.random.uniform(0.20, 0.65, size=len(pick)).astype(np.float32) if soft_mode else 1.0

        return {
            "seq": seq,
            "formula_vec": fvec,
            "has_formula": bool(ok),
            "fp_dense": fp_in,
        }


def _collate_ar(batch: List[Dict[str, object]], pad_id: int) -> Dict[str, torch.Tensor]:
    B = len(batch)
    max_L = max(len(b["seq"]) for b in batch)
    x0 = torch.full((B, max_L), pad_id, dtype=torch.long)
    t_mask = torch.zeros((B, max_L), dtype=torch.bool)
    for i, b in enumerate(batch):
        sq = b["seq"]
        x0[i, : len(sq)] = torch.tensor(sq, dtype=torch.long)
        t_mask[i, : len(sq)] = True
    fvec = torch.stack([torch.from_numpy(b["formula_vec"]) for b in batch])
    hf = torch.tensor([b["has_formula"] for b in batch], dtype=torch.bool)
    fp_dense = torch.stack([torch.from_numpy(b["fp_dense"]) for b in batch])
    b_idx, b_p, b_m = extract_active_fp_tokens(fp_dense, threshold=0.25, max_bits=192)
    return {
        "x0": x0,
        "token_mask": t_mask,
        "formula_vec": fvec,
        "has_formula": hf,
        "fp_dense": fp_dense,
        "fp_idx": b_idx,
        "fp_probs": b_p,
        "fp_mask": b_m,
    }


@torch.no_grad()
def evaluate_ar_formula_exact(
    model: UniMS2,
    tok: SafeBPETokenizer,
    val_rows: List[Dict[str, str]],
    device: torch.device,
    v_atoms: torch.Tensor,
    p_delta: torch.Tensor,
    p_min: torch.Tensor,
    n_queries: int = 64,
    n_draws: int = 16,
    noisy_mode: bool = False,
) -> Dict[str, float]:
    """Zero-oracle-length Formula-Exact + Parenthesis-Balanced AR evaluation on disjoint val molecules."""
    model.eval()
    seen, sub = set(), []
    for r in val_rows:
        ik = inchikey14(r["smiles"].strip())
        if ik and ik not in seen:
            seen.add(ik)
            sub.append(r)
        if len(sub) >= n_queries:
            break

    trues, ranked_preds, raw_v, raw_f = [], [], [], []
    t0 = time.perf_counter()
    for qi, r in enumerate(sub):
        smi = r["smiles"].strip()
        mol = mol_from_smiles(smi)
        if mol is None:
            continue
        trues.append(smi)
        tf = mol_formula(mol)
        fvec_np, _ = formula_to_vector(r.get("formula") or tf)
        fp = morgan_fp(mol, n_bits=4096, radius=2, as_numpy=True).astype(np.float32)
        if noisy_mode:
            rng = np.random.default_rng(7700 + qi)
            on = np.flatnonzero(fp > 0.5)
            off = np.flatnonzero(fp <= 0.5)
            fp_use = np.zeros_like(fp)
            if len(on):
                keep = on[rng.random(len(on)) >= 0.50]
                if len(keep):
                    fp_use[keep] = rng.uniform(0.35, 0.95, size=len(keep)).astype(np.float32)
            if len(off):
                pick = rng.choice(off, size=16, replace=False)
                fp_use[pick] = rng.uniform(0.25, 0.55, size=16).astype(np.float32)
        else:
            fp_use = fp

        fp_t = torch.from_numpy(fp_use).unsqueeze(0).to(device)
        bi, bp, bm = extract_active_fp_tokens(fp_t, threshold=0.25, max_bits=192)
        fv = torch.from_numpy(fvec_np).unsqueeze(0).expand(n_draws, -1).to(device)
        hf = torch.ones(n_draws, dtype=torch.bool, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cc, cm = model.ar_head.build_condition(
                fv, hf, bi.expand(n_draws, -1), bp.expand(n_draws, -1), bm.expand(n_draws, -1),
                fp_dense=fp_t.expand(n_draws, -1),
            )
            seq_ids, logp = model.ar_head.generate_formula_exact(
                model.trunk, cc, cm,
                max_new_tokens=36, temperature=0.85, top_p=0.95,
                formula_vec=fv, has_formula=hf,
                vocab_heavy_atoms=v_atoms, vocab_paren_delta=p_delta, vocab_paren_min=p_min,
            )

        # Rank by consensus frequency + exact formula + logprob!
        counts: Dict[str, Tuple[int, float, str, bool]] = {}
        vc = fc = 0
        for d in range(n_draws):
            s_dec = tok.decode(seq_ids[d].tolist(), skip_special=True)
            m_dec = Chem.MolFromSmiles(s_dec)
            if m_dec is not None and m_dec.GetNumAtoms() > 0:
                ik_d = inchikey14(m_dec)
                if ik_d is not None:
                    vc += 1
                    fm_ok = (mol_formula(m_dec) == tf)
                    if fm_ok:
                        fc += 1
                    csmi = Chem.MolToSmiles(m_dec, canonical=True, isomericSmiles=False)
                    lp = float(logp[d].item())
                    if ik_d in counts:
                        c0, lp0, sm0, ok0 = counts[ik_d]
                        counts[ik_d] = (c0 + 1, max(lp0, lp), sm0, ok0 or fm_ok)
                    else:
                        counts[ik_d] = (1, lp, csmi, fm_ok)
        ordered = sorted(counts.values(), key=lambda x: (1 if x[3] else 0, x[0], x[1]), reverse=True)
        ranked_preds.append([x[2] for x in ordered])  # Pass full unique ranked list so raw_hit_any reflects full draw pool!
        raw_v.append(vc)
        raw_f.append(fc)

    dt = time.perf_counter() - t0
    res = evaluate_denovo_predictions(
        trues, ranked_preds, raw_valid_counts=raw_v, raw_formula_match_counts=raw_f,
        raw_draw_budget=n_draws, ks=(1, 10),
    )
    res["elapsed_sec"] = dt
    res["ms_per_draw"] = 1000.0 * dt / max(len(trues) * n_draws, 1)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--corpus-tsv", type=str, default="", help="Optional override primary corpus TSV (e.g. mols_20M_datasafe.tsv)")
    ap.add_argument("--precanon", action="store_true", help="Input corpus TSV already contains canonical stereo-free 2D SMILES")
    ap.add_argument("--extra-corpus-tsv", nargs="*", default=[])
    ap.add_argument("--extra-corpus-repeat", type=int, default=3)
    ap.add_argument("--run-name", type=str, default="unims25_ar_smiles_768d")
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--trunk-layers", type=int, default=12)
    ap.add_argument("--trunk-heads", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=24000)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--eval-every", type=int, default=6000)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rank, world, local_rank, device = _init_dist()
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    ws = Path(args.workspace)
    cache_dir = ws / "data_cache"
    run_dir = ws / "runs" / args.run_name
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)

    tok = SafeBPETokenizer.load(cache_dir / "smiles_bpe_2048.json")
    holdout_iks = set((cache_dir / "holdout_inchikey14.txt").read_text().splitlines())
    if args.corpus_tsv:
        corpus_path = Path(args.corpus_tsv)
        if not corpus_path.exists():
            raise FileNotFoundError(f"Primary corpus TSV not found: {corpus_path}")
        if rank == 0:
            # Verify zero overlap against holdout_iks on primary override corpus
            with open(corpus_path, "r", encoding="utf-8") as cf:
                hdr = cf.readline().rstrip("\n").split("\t")
                ik_col = hdr.index("inchikey14")
                for line in cf:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) > ik_col and parts[ik_col].strip() in holdout_iks:
                        raise ValueError(f"Holdout leak in {corpus_path}: {parts[ik_col].strip()!r}")
        if world > 1:
            dist.barrier()
    else:
        manifest = json.loads((cache_dir / "phase0_manifest.json").read_text())
        corpus_path = cache_dir / "mols_2.5M_datasafe.tsv"
        if sha256_file(corpus_path) != manifest["mols_2.5M_audit"]["output_sha256"]:
            raise ValueError("mols_2.5M_datasafe.tsv SHA256 mismatch!")

    corpus_sources = [(corpus_path, 1)]
    for ep_s in args.extra_corpus_tsv:
        ep = Path(ep_s)
        with open(ep, "r", encoding="utf-8") as cf:
            for row in csv.DictReader(cf, delimiter="\t"):
                ik_val = (row.get("inchikey14") or "").strip()
                if not ik_val:
                    s_raw = (row.get("smiles") or row.get("safe") or "").strip()
                    ik_val = inchikey14(s_raw) or ""
                if not ik_val or ik_val in holdout_iks:
                    raise ValueError(f"Holdout leak or unverified molecule in {ep}: {ik_val!r}")
        corpus_sources.append((ep, args.extra_corpus_repeat))

    ds = CanonicalSmilesARDataset(corpus_sources, tok, precanon=args.precanon)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed) if world > 1 else None
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler,
        num_workers=args.num_workers, pin_memory=True, drop_last=True, persistent_workers=True,
        collate_fn=lambda b: _collate_ar(b, tok.pad_id),
    )

    cfg = UniMS2Config(
        dim=args.dim,
        trunk_layers=args.trunk_layers,
        trunk_heads=args.trunk_heads,
        spec_dim=args.dim,
        spec_layers=8,
        spec_heads=args.trunk_heads,
        vocab_size=tok.vocab_size,
        mask_id=tok.mask_id,
        pad_id=tok.pad_id,
        bos_id=tok.bos_id,
        eos_id=tok.eos_id,
        dropout=0.1,
        use_ar_decoder=True,
    )
    model = UniMS2(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # Only trunk + ar_head parameters are trainable during Stage 1 AR pretraining
    train_params = []
    for name, p in model.named_parameters():
        if name.startswith(("trunk.", "ar_head.")):
            p.requires_grad_(True)
            train_params.append(p)
        else:
            p.requires_grad_(False)

    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=True) if world > 1 else model
    opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.95))
    warmup = min(1000, args.max_steps // 12)

    def lr_fn(s: int) -> float:
        if s < warmup:
            return float(s + 1) / max(warmup, 1)
        prog = (s - warmup) / max(args.max_steps - warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    val_rows: List[Dict[str, str]] = []
    v_atoms = p_delta = p_min = None
    if rank == 0:
        rows_all = load_massspecgym_tsv(Path(args.data_root) / "msgym/MassSpecGym1.5.tsv")
        val_rows = [r for r in rows_all if r["fold"].strip() == "val"]
        v_atoms = torch.from_numpy(tok.compute_vocab_heavy_atom_table()).to(device)
        pd_np, pm_np = compute_vocab_paren_tables(tok)
        p_delta = torch.from_numpy(pd_np).to(device)
        p_min = torch.from_numpy(pm_np).to(device)
        print(f"[AR-Pretrain] {len(ds):,} molecule entries | world={world} | eff_bs={args.batch_size*world*args.grad_accum} | trainable={sum(p.numel() for p in train_params)/1e6:.1f}M", flush=True)

    step = 0
    micro = 0
    ep = 0
    opt.zero_grad(set_to_none=True)
    t_log = time.perf_counter()
    log_loss, log_acc = [], []

    while step < args.max_steps:
        ep += 1
        if sampler is not None:
            sampler.set_epoch(ep)
        for batch in loader:
            x0 = batch["x0"].to(device, non_blocking=True)
            tm = batch["token_mask"].to(device, non_blocking=True)
            fv = batch["formula_vec"].to(device, non_blocking=True)
            hf = batch["has_formula"].to(device, non_blocking=True)
            fpd = batch["fp_dense"].to(device, non_blocking=True)
            bi = batch["fp_idx"].to(device, non_blocking=True)
            bp = batch["fp_probs"].to(device, non_blocking=True)
            bm = batch["fp_mask"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, st = ddp_model(
                    mode="ar", x0=x0, token_mask=tm, formula_vec=fv, has_formula=hf,
                    fp_idx=bi, fp_probs=bp, fp_mask=bm, fp_dense=fpd,
                )
            (loss / args.grad_accum).backward()
            log_loss.append(st["ar_loss"])
            log_acc.append(st["ar_acc"])
            micro += 1

            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1

                raw_m = ddp_model.module if world > 1 else ddp_model
                ema_d = min(0.999, (1 + step) / (10 + step))
                with torch.no_grad():
                    for pe, pm in zip(ema_model.parameters(), raw_m.parameters()):
                        if pm.requires_grad:
                            pe.mul_(ema_d).add_(pm, alpha=1.0 - ema_d)

                if rank == 0 and step % 200 == 0:
                    dt = (time.perf_counter() - t_log) / 200.0
                    t_log = time.perf_counter()
                    print(
                        f"step {step:06d}/{args.max_steps} | ep={ep} | {dt:.3f}s/step | "
                        f"ar_loss={np.mean(log_loss[-200:]):.4f} acc={np.mean(log_acc[-200:]):.4f} lr={sched.get_last_lr()[0]:.2e}",
                        flush=True,
                    )

                if rank == 0 and (step % args.eval_every == 0 or step == args.max_steps):
                    ev_o = evaluate_ar_formula_exact(ema_model, tok, val_rows, device, v_atoms, p_delta, p_min, n_queries=64, n_draws=16, noisy_mode=False)
                    ev_n = evaluate_ar_formula_exact(ema_model, tok, val_rows, device, v_atoms, p_delta, p_min, n_queries=64, n_draws=16, noisy_mode=True)
                    print(
                        f"  [VAL Oracle-FP @step {step}] valid={100*ev_o['raw_validity']:.1f}% form={100*ev_o['raw_formula_match']:.1f}% "
                        f"hit@16={100*ev_o['raw_hit_any']:.1f}% top1={100*ev_o['top1_acc']:.1f}% tani={ev_o['top1_tanimoto']:.4f} ({ev_o['ms_per_draw']:.1f}ms/draw)",
                        flush=True,
                    )
                    print(
                        f"  [VAL Noisy-FP  @step {step}] valid={100*ev_n['raw_validity']:.1f}% form={100*ev_n['raw_formula_match']:.1f}% "
                        f"hit@16={100*ev_n['raw_hit_any']:.1f}% top1={100*ev_n['top1_acc']:.1f}% tani={ev_n['top1_tanimoto']:.4f}",
                        flush=True,
                    )
                    torch.save({"cfg": cfg.__dict__, "model": ema_model.state_dict(), "step": step, "repr": "smiles", "decoder": "ar"}, run_dir / "latest_ema.pt")
                    save_json({"step": step, "oracle_fp": ev_o, "noisy_fp": ev_n}, run_dir / f"eval_step_{step}.json")

                if step >= args.max_steps:
                    break

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
