"""DDP-ready BPE SAFE MDLM Pretraining & Validation (Phase 1C 2.5M Pilot -> Phase 2 50M Scale-Up).

Works identically on 1 GPU (`python -m unims_v2.scripts.train_mdlm ...`) and multi-GPU
(`torchrun --nproc_per_node=4 -m unims_v2.scripts.train_mdlm ...`).
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import time
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from unims_v2.chem import formula_to_vector, inchikey14, mol_formula, mol_from_smiles, morgan_fp, safe_decode_to_mol
from unims_v2.constants import DEFAULT_DATA_ROOT, DEFAULT_WORKSPACE
from unims_v2.data.datasets import UnlabeledSafeMDLMDataset, collate_unlabeled_mdlm
from unims_v2.data.manifests import load_massspecgym_tsv, save_json
from unims_v2.evaluator import evaluate_denovo_predictions
from unims_v2.models.mdlm import extract_active_fp_tokens
from unims_v2.models.unims import UniMS2, UniMS2Config
from unims_v2.tokenizer import SafeBPETokenizer


def _init_dist():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45))
        return rank, world, local_rank, torch.device(f"cuda:{local_rank}")
    return 0, 1, 0, torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluate_mdlm_oracle_fp(
    model: UniMS2,
    tok: SafeBPETokenizer,
    val_rows: List[Dict[str, str]],
    val_safe_map: Dict[str, str],
    device: torch.device,
    n_queries: int = 128,
    n_draws: int = 16,
    n_steps: int = 32,
    temperature: float = 0.85,
    use_canonical_smiles: bool = False,
) -> Dict[str, float]:
    """Fast generative sanity check on deduplicated val molecules conditioned on clean formula + RDKit FP."""
    from rdkit import Chem as _Chem

    model.eval()
    seen_smis = set()
    sub: List[Dict[str, str]] = []
    for r in val_rows:
        s = r["smiles"].strip()
        if s not in seen_smis:
            seen_smis.add(s)
            sub.append(r)
        if len(sub) >= n_queries:
            break
    trues: List[str] = []
    ranked_preds: List[List[Optional[str]]] = []
    raw_valid_cnts: List[int] = []
    raw_form_cnts: List[int] = []

    t0 = time.perf_counter()
    for r in sub:
        smi = r["smiles"].strip()
        mol = mol_from_smiles(smi)
        if mol is None:
            continue
        trues.append(smi)
        true_form = mol_formula(mol)
        f_vec, _ = formula_to_vector(r.get("formula") or true_form)
        fp = morgan_fp(mol, n_bits=4096, radius=2, as_numpy=True)
        fp_t = torch.from_numpy(fp.astype(np.float32)).unsqueeze(0).to(device)
        b_idx, b_p, b_m = extract_active_fp_tokens(fp_t, threshold=0.5, max_bits=192)

        # True sequence length as oracle-length probe (real eval uses predicted length!)
        if use_canonical_smiles:
            true_seq = _Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        else:
            true_seq = val_safe_map.get(smi, "")
        target_len = max(4, min(160, len(tok.encode(true_seq)) if true_seq else 48))

        fv = torch.from_numpy(f_vec).unsqueeze(0).expand(n_draws, -1).to(device)
        hf = torch.ones(n_draws, dtype=torch.bool, device=device)
        bi = b_idx.expand(n_draws, -1)
        bp = b_p.expand(n_draws, -1)
        bm = b_m.expand(n_draws, -1)
        lens = torch.full((n_draws,), target_len, dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            c_ctx, c_mask = model.mdlm_head.build_condition(fv, hf, bi, bp, bm)
            out_ids = model.mdlm_head.sample_confidence(
                model.trunk, lens, c_ctx, c_mask, n_steps=n_steps, temperature=temperature
            )

        preds_q: List[Optional[str]] = []
        v_cnt = 0
        fm_cnt = 0
        for d in range(n_draws):
            s_dec = tok.decode(out_ids[d].tolist(), skip_special=True)
            # Use strict RDKit SMILES parsing for Canonical 2D SMILES (never SAFE repair!)
            m_dec = _Chem.MolFromSmiles(s_dec) if use_canonical_smiles else safe_decode_to_mol(s_dec)
            if m_dec is not None and m_dec.GetNumAtoms() > 0 and inchikey14(m_dec) is not None:
                v_cnt += 1
                try:
                    smi_dec = _Chem.MolToSmiles(m_dec, canonical=True, isomericSmiles=False)
                except Exception:
                    smi_dec = None
                if smi_dec:
                    preds_q.append(smi_dec)
                    if mol_formula(m_dec) == true_form:
                        fm_cnt += 1
        ranked_preds.append(preds_q)
        raw_valid_cnts.append(v_cnt)
        raw_form_cnts.append(fm_cnt)

    dt = time.perf_counter() - t0
    res = evaluate_denovo_predictions(
        trues, ranked_preds, raw_valid_counts=raw_valid_cnts,
        raw_formula_match_counts=raw_form_cnts, raw_draw_budget=n_draws, ks=(1, 10)
    )
    res["elapsed_sec"] = dt
    res["ms_per_draw"] = 1000.0 * dt / max(len(trues) * n_draws, 1)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--corpus-tsv", type=str, default="")
    ap.add_argument("--extra-corpus-tsv", nargs="*", default=[], help="Optional extra audited TSVs (e.g. coconut_datasafe_tani070.tsv)")
    ap.add_argument("--extra-corpus-repeat", type=int, default=3, help="Upsampling factor for extra corpora (e.g. natural products)")
    ap.add_argument("--fp-drop-prob", type=float, default=0.10, help="Probability of dropping all FP bits when formula is given")
    ap.add_argument("--repr", type=str, default="safe", choices=("safe", "smiles"), help="String representation: safe vs stereo-free canonical 2D smiles")
    ap.add_argument("--run-name", type=str, default="pilot_1c_mdlm_2.5m")
    ap.add_argument("--init-ckpt", type=str, default="")
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--trunk-layers", type=int, default=8)
    ap.add_argument("--trunk-heads", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--oof-fp-json", type=str, default="", help="Optional OOF FP noise JSON (overrides --oof-fn-rate/--oof-fp-count)")
    ap.add_argument("--oof-fn-rate", type=float, default=0.35)
    ap.add_argument("--oof-fp-count", type=float, default=12.0)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--max-rows", type=int, default=0)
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

    use_smiles = (args.repr == "smiles")
    tok_file = "smiles_bpe_2048.json" if use_smiles else "safe_bpe_2048.json"
    tok = SafeBPETokenizer.load(cache_dir / tok_file)
    manifest = json.loads((cache_dir / "phase0_manifest.json").read_text())
    corpus_path = Path(args.corpus_tsv) if args.corpus_tsv else (cache_dir / "mols_2.5M_datasafe.tsv")
    # Fail-closed provenance check: verify manifest SHA256 if using default audited 2.5M corpus
    if not args.corpus_tsv:
        from unims_v2.data.manifests import sha256_file
        expected_sha = manifest["mols_2.5M_audit"]["output_sha256"]
        actual_sha = sha256_file(corpus_path)
        if actual_sha != expected_sha:
            raise ValueError(f"Corpus SHA mismatch: {actual_sha} != {expected_sha}")
    else:
        holdout_iks = set((cache_dir / "holdout_inchikey14.txt").read_text().splitlines())
        with open(corpus_path, "r", encoding="utf-8") as cf:
            import csv as _csv
            rdr = _csv.DictReader(cf, delimiter="\t")
            for row in rdr:
                if row.get("inchikey14") in holdout_iks:
                    raise ValueError(f"Holdout leak in custom corpus {corpus_path}: {row.get('inchikey14')}")

    oof_fn = args.oof_fn_rate
    oof_fp = args.oof_fp_count
    if args.oof_fp_json:
        oof_meta = json.loads(Path(args.oof_fp_json).read_text())
        oof_fn = float(oof_meta["oof_fn_rate"])
        oof_fp = float(oof_meta["oof_fp_count"])
        if rank == 0:
            print(f"[MDLM] Loaded OOF FP noise from {args.oof_fp_json}: fn_rate={oof_fn:.4f}, fp_count={oof_fp:.2f} ({oof_meta.get('provenance')})")

    holdout_iks = set((cache_dir / "holdout_inchikey14.txt").read_text().splitlines())
    corpus_sources = [(corpus_path, 1)]
    for ep_str in args.extra_corpus_tsv:
        ep = Path(ep_str)
        with open(ep, "r", encoding="utf-8") as cf:
            import csv as _csv
            rdr = _csv.DictReader(cf, delimiter="\t")
            for row in rdr:
                if row.get("inchikey14") in holdout_iks:
                    raise ValueError(f"Holdout leak in extra corpus {ep}: {row.get('inchikey14')}")
        corpus_sources.append((ep, args.extra_corpus_repeat))

    ds = UnlabeledSafeMDLMDataset(
        corpus_sources, tok, max_rows=args.max_rows,
        oof_fn_rate=oof_fn, oof_fp_count=oof_fp,
        fp_drop_prob=args.fp_drop_prob,
        use_canonical_smiles=use_smiles,
    )
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True) if world > 1 else None
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=partial(collate_unlabeled_mdlm, pad_id=tok.pad_id),
    )

    cfg = UniMS2Config(
        dim=args.dim,
        trunk_layers=args.trunk_layers,
        trunk_heads=args.trunk_heads,
        spec_dim=args.dim,
        spec_layers=6,
        spec_heads=args.trunk_heads,
        vocab_size=tok.vocab_size,
        mask_id=tok.mask_id,
        pad_id=tok.pad_id,
        bos_id=tok.bos_id,
        eos_id=tok.eos_id,
        dropout=0.1,
    )
    model = UniMS2(cfg).to(device)
    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        if rank == 0:
            print(f"[MDLM] Loaded init ckpt {args.init_ckpt}: missing={len(missing)} unexpected={len(unexpected)}")

    # Only optimize trunk + mdlm_head during Stage 1 unlabeled molecule pretraining
    for name, p in model.named_parameters():
        if name.startswith(("trunk.", "mdlm_head.")):
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=True) if world > 1 else model

    trainable = [p for p in ddp_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.95))
    warmup = min(1000, args.max_steps // 10)

    def lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / max(warmup, 1)
        prog = (step - warmup) / max(args.max_steps - warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    val_rows, val_safe_map = [], {}
    if rank == 0:
        all_rows = load_massspecgym_tsv(Path(args.data_root) / "msgym" / "MassSpecGym1.5.tsv")
        panels = json.loads((cache_dir / "val_panels.json").read_text())
        debug_set = set(panels["val_debug_500"])
        val_rows = [r for r in all_rows if r["fold"].strip() == "val" and r["identifier"].strip() in debug_set]
        val_safe_map = json.loads((cache_dir / "msg_val_smiles_to_safe.json").read_text())
        n_tr = sum(p.numel() for p in trainable) / 1e6
        print(f"[MDLM] Dataset={len(ds):,} mols | Trainable={n_tr:.2f}M | World={world} | GlobalBatch={args.batch_size * args.grad_accum * world}")

    step = 0
    micro_step = 0
    epoch = 0
    opt.zero_grad(set_to_none=True)
    t_log = time.perf_counter()
    loss_buf, acc_buf = [], []

    while step < args.max_steps:
        epoch += 1
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            x0 = batch["x0"].to(device, non_blocking=True)
            tmask = batch["token_mask"].to(device, non_blocking=True)
            cmask = batch["content_mask"].to(device, non_blocking=True)
            fvec = batch["formula_vec"].to(device, non_blocking=True)
            hf = batch["has_formula"].to(device, non_blocking=True)
            fidx = batch["fp_idx"].to(device, non_blocking=True)
            fp = batch["fp_probs"].to(device, non_blocking=True)
            fm = batch["fp_mask"].to(device, non_blocking=True)

            # Always invoke ddp_model(...) directly so DDP gradient reduction is NEVER bypassed!
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, st = ddp_model(
                    mode="mdlm",
                    x0=x0, token_mask=tmask, content_mask=cmask,
                    formula_vec=fvec, has_formula=hf,
                    fp_idx=fidx, fp_probs=fp, fp_mask=fm,
                )
                (loss / args.grad_accum).backward()

            loss_buf.append(st["mdlm_loss"])
            acc_buf.append(st["mdlm_acc"])
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1

                # EMA update
                raw_m = ddp_model.module if world > 1 else ddp_model
                ema_decay = min(0.999, (1 + step) / (10 + step))
                with torch.no_grad():
                    for pe, pm in zip(ema_model.parameters(), raw_m.parameters()):
                        if pm.requires_grad:
                            pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)

                if rank == 0 and step % 100 == 0:
                    dt = time.perf_counter() - t_log
                    print(
                        f"step {step:06d}/{args.max_steps} | ep={epoch} | {dt/100:.3f}s/step | "
                        f"loss={np.mean(loss_buf):.4f} acc={np.mean(acc_buf):.4f} lr={sched.get_last_lr()[0]:.2e}",
                        flush=True,
                    )
                    loss_buf.clear(); acc_buf.clear()
                    t_log = time.perf_counter()

                if rank == 0 and (step % args.eval_every == 0 or step == args.max_steps):
                    ev = evaluate_mdlm_oracle_fp(
                        ema_model, tok, val_rows, val_safe_map, device,
                        n_queries=64, n_draws=16, n_steps=32, use_canonical_smiles=use_smiles,
                    )
                    print(
                        f"  [VAL oracle-FP @step {step}] valid={100*ev['raw_validity']:.1f}% "
                        f"form_match={100*ev['raw_formula_match']:.1f}% "
                        f"raw_hit@16={100*ev['raw_hit_any']:.1f}% top1={100*ev['top1_acc']:.1f}% "
                        f"tani={ev['top1_tanimoto']:.4f} ({ev['ms_per_draw']:.1f}ms/draw)",
                        flush=True,
                    )
                    torch.save({"cfg": cfg.__dict__, "model": ema_model.state_dict(), "step": step, "repr": args.repr}, run_dir / "latest_ema.pt")
                    save_json({"step": step, "repr": args.repr, "val_oracle_fp": ev}, run_dir / f"eval_step_{step}.json")

                if step >= args.max_steps:
                    break

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
