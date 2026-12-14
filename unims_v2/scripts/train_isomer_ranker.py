"""Fit the internal UniMS isomer ranker on trusted multiband candidate archives.

Example: python -m unims_v2.scripts.train_isomer_ranker --cands val.pt.gz --cv-folds 5
    --merge-into-ckpt base.pt --out-ckpt ranked.pt --out metrics.json
"""

from __future__ import annotations

import argparse
import gzip
import pickle
import tempfile
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import DataStructs
from torch.utils.data import default_collate

from unims_v2.chem import inchikey14
from unims_v2.data.manifests import assert_zero_leakage, save_json
from unims_v2.models.isomer_ranker import (
    FEATURE_DIM, FEATURE_NAMES, UnifiedIsomerRanker, build_ranker_features, ecfp4, ranker_shortlist,
)
from unims_v2.models.unims import load_unims2_checkpoint


def load_candidates(path):
    with gzip.open(path, "rb") as stream:
        if ".pt" in Path(path).suffixes:
            payload = torch.load(stream, map_location="cpu", weights_only=False)
        else:
            payload = pickle.load(stream)
    if payload.get("schema_version", 1) != 1 or not payload["queries"]:
        raise ValueError(f"Unsupported or empty archive: {path}")
    for q in payload["queries"]:
        if str(q.get("fold") or "").strip().lower() == "test":
            raise ValueError(f"Refusing to load official test-fold query into UnifiedIsomerRanker training/val: {path}")
        q.setdefault("known_formula", payload.get("known_formula", True))
        ik = q.get("true_ik14")
        if not ik or ik != inchikey14(q["true_smiles"]):
            raise ValueError(f"Missing or inconsistent true_ik14 in {path}: {ik!r}")
    return payload["queries"]


def grouped_splits(iks, seed=42, cv_folds=None, val_frac=0.2):
    """Deterministic splits of query indices by molecule, independent of archive order."""
    unique = sorted(set(iks))
    if len(unique) < 2:
        raise ValueError("At least two distinct molecules are required")
    perm = np.random.default_rng(seed).permutation(unique)
    if cv_folds is not None:
        if not 2 <= cv_folds <= len(unique):
            raise ValueError("--cv-folds must be between 2 and the number of distinct molecules")
        groups = np.array_split(perm, cv_folds)
    else:
        if not 0 < val_frac < 1:
            raise ValueError("--val-frac must be in (0,1)")
        n = min(len(unique) - 1, max(1, round(val_frac * len(unique))))
        groups = [perm[:n]]
    for group in groups:
        val_iks = set(group)
        train, val = [], []
        for i, ik in enumerate(iks):
            (val if ik in val_iks else train).append(i)
        yield train, val


def _load_splits(args):
    if args.cands:
        queries = load_candidates(args.cands)
        splits = list(grouped_splits([q["true_ik14"] for q in queries], args.seed,
                                     args.cv_folds, args.val_frac))
    else:
        train, val = load_candidates(args.train_cands), load_candidates(args.val_cands)
        queries = train + val
        splits = [(range(len(train)), range(len(train), len(queries)))]
    iks = [q["true_ik14"] for q in queries]
    if args.holdout_ik_file:
        lines = Path(args.holdout_ik_file).read_text().splitlines()
        holdout = {s.strip().upper()[:14] for s in lines if s.strip()}
        if not holdout or any(len(k) != 14 or not k.isalpha() for k in holdout):
            raise ValueError("Expected one InChIKey14 or full InChIKey per line in holdout file")
        assert_zero_leakage(set(iks), holdout, context="train and validation vs holdout")
    for train, val in splits:
        assert_zero_leakage({iks[i] for i in train}, {iks[i] for i in val}, context="train vs validation")
    return queries, splits


class Example(NamedTuple):
    features: torch.Tensor
    ar: torch.Tensor
    mask: torch.Tensor
    tani: torch.Tensor
    target: int
    raw_hit: bool
    tail_top10: bool


def _prepare(query):
    pool, tail = ranker_shortlist(query["candidates"])
    meta = dict(query, n_total_cands=len(pool) + len(tail))
    x, base, mask = build_ranker_features(meta, pool)
    ik = query["true_ik14"]
    ref = ecfp4(query["true_smiles"])
    tani = torch.zeros_like(base)
    target = -1
    for i, item in enumerate(pool):
        fp = ecfp4(item["smiles"])
        if fp is not None:
            tani[i] = DataStructs.TanimotoSimilarity(ref, fp)
        if item["inchikey14"] == ik:
            target = i
    tail_hit = next((i for i, x in enumerate(tail) if x["inchikey14"] == ik), None)
    return Example(x, base, mask, tani, target, target >= 0 or tail_hit is not None,
                   tail_hit is not None and len(pool) + tail_hit < 10)


def listwise_loss(scores, mask, target, tani, tani_weight=0.5, tani_tau=10.):
    """CE on hits, soft ListNet KL on every nonempty list, excluding padding."""
    logits = scores.masked_fill(~mask, -1e9)
    exact = F.cross_entropy(logits, target, ignore_index=-1, reduction="sum") / (target >= 0).sum().clamp_min(1)
    teacher = (tani_tau * tani).masked_fill(~mask, -1e9).softmax(-1)
    kl = F.kl_div(logits.log_softmax(-1), teacher, reduction="none").sum(-1)
    valid = mask.any(-1)
    soft = (kl * valid).sum() / valid.sum().clamp_min(1)
    return exact + tani_weight * soft


def _metrics(batch, scores):
    order = scores.masked_fill(~batch.mask, -torch.inf).argsort(dim=1, descending=True, stable=True)
    hits = order == batch.target[:, None]
    top1 = hits[:, 0]
    top10 = hits[:, :10].any(1) | batch.tail_top10
    tani = batch.tani.gather(1, order[:, :1])
    return {
        "top1_acc": top1.float().mean().item(),
        "top10_acc": top10.float().mean().item(),
        "top1_tanimoto": tani.mean().item(),
        "raw_hit_any": batch.raw_hit.float().mean().item(),
        "raw_hit_conversion": top1.sum().item() / max(1, batch.raw_hit.sum().item()),
    }


def _objective(m):
    return m["top1_acc"] + 0.35 * m["top10_acc"] + 0.5 * m["top1_tanimoto"]


@torch.no_grad()
def _predict(model, batch, args):
    model.eval()
    preds = []
    for start in range(0, len(batch.ar), args.batch_size):
        inputs = [t[start:start + args.batch_size].to(args.device) for t in batch[:3]]
        preds.append(model(*inputs).cpu())
    return torch.cat(preds)


def _fit(examples, train, val, args, config):
    torch.manual_seed(args.seed)
    model = UnifiedIsomerRanker(**config).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    valid = default_collate([examples[i] for i in val])
    # Frozen four-signal baseline: AR, inverse MaxSim, forward simulation, SpecFP.
    linear = 1.5 * valid.ar
    for key, weight in (("s_ret_z", .4), ("s_sim_z", .4), ("s_fp_z", .25)):
        linear = linear + weight * valid.features[:, :, FEATURE_NAMES.index(key)]
    metrics = {
        "AR-Only": _metrics(valid, valid.ar),
        "Linear 4-Signal Fusion": _metrics(valid, linear),
    }
    # Include epoch zero to make the validation AR baseline recoverable.
    best, best_epoch = -float("inf"), 0
    for epoch in range(args.epochs + 1):
        if epoch:
            model.train()
            order = torch.randperm(len(train)).tolist()
            for start in range(0, len(order), args.batch_size):
                batch = default_collate([examples[train[i]] for i in order[start:start + args.batch_size]])
                x, ar, mask, tani, target = (t.to(args.device) for t in batch[:5])
                opt.zero_grad(set_to_none=True)
                scores = model(x, ar, mask)
                loss = listwise_loss(scores, mask, target, tani, args.tani_weight, args.tani_tau)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            schedule.step()
        observed = _metrics(valid, _predict(model, valid, args))
        objective = _objective(observed)
        if objective > best:
            best, best_epoch = objective, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            metrics["UnifiedIsomerRanker"] = observed
        if epoch - best_epoch >= args.patience:
            break
    return state, dict(n_train=len(train), n_val=len(val), best_epoch=best_epoch, objective=best, metrics=metrics)


def merge_into_checkpoint(base, out, state, config, strip_mdlm_head=False):
    """Copy the original payload directly, then strictly reload before publishing."""
    out = Path(out)
    if Path(base).resolve() == out.resolve():
        raise ValueError("--out-ckpt must differ from the base checkpoint")
    ck = torch.load(base, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    cfg.update(use_isomer_ranker=True, ranker_in_dim=config["in_dim"], ranker_dim=config["d_model"],
               ranker_layers=config["n_layers"], ranker_heads=config["n_heads"])
    if strip_mdlm_head:
        if not cfg.get("use_ar_decoder", False):
            raise ValueError("Refusing --strip-mdlm-head on a checkpoint with use_ar_decoder=False")
        cfg["use_mdlm_head"] = False
    model = ck["model"]
    prefix = "module." if all(k.startswith("module.") for k in model) else ""
    for key in list(model):
        name = key.removeprefix("module.")
        if name.startswith("isomer_ranker.") or (strip_mdlm_head and name.startswith("mdlm_head.")):
            del model[key]
    model.update({prefix + "isomer_ranker." + k: v for k, v in state.items()})
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / out.name
        torch.save(ck, staged)
        del ck, model
        load_unims2_checkpoint(str(staged), torch.device("cpu"))
        staged.replace(out)


def _summary(folds):
    """Pool validation rates across folds. Conversion is conditional on raw hits."""
    total = sum(f["n_val"] for f in folds)
    summary = {}
    for arm in folds[0]["metrics"]:
        values = {k: sum(f["n_val"] * f["metrics"][arm][k] for f in folds) / total
                  for k in folds[0]["metrics"][arm]}
        values["raw_hit_conversion"] = values["top1_acc"] / values["raw_hit_any"] if values["raw_hit_any"] else 0.
        summary[arm] = values
        print(f"{arm:24s} Top-1={values['top1_acc']:.4f} Top-10={values['top10_acc']:.4f} "
              f"Tani@1={values['top1_tanimoto']:.4f} RawHit conversion={values['raw_hit_conversion']:.4f}")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--cands")
    src.add_argument("--train-cands")
    ap.add_argument("--val-cands")
    split = ap.add_mutually_exclusive_group()
    split.add_argument("--cv-folds", type=int)
    split.add_argument("--val-frac", type=float)
    ap.add_argument("--holdout-ik-file")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=2e-2)
    ap.add_argument("--tani-weight", type=float, default=.5)
    ap.add_argument("--tani-tau", type=float, default=10.)
    ap.add_argument("--ranker-dim", type=int, default=128)
    ap.add_argument("--ranker-layers", type=int, default=2)
    ap.add_argument("--ranker-heads", type=int, default=4)
    ap.add_argument("--merge-into-ckpt")
    ap.add_argument("--strip-mdlm-head", action="store_true")
    ap.add_argument("--out-ckpt", help="Unified checkpoint with --merge-into-ckpt, otherwise standalone head")
    ap.add_argument("--out", help="Optional JSON report")
    args = ap.parse_args(argv)
    if bool(args.train_cands) != bool(args.val_cands):
        ap.error("--train-cands and --val-cands must be supplied together")
    if args.train_cands and (args.cv_folds is not None or args.val_frac is not None):
        ap.error("Grouped splitting requires --cands")
    if args.val_frac is None:
        args.val_frac = .2
    if args.merge_into_ckpt and not args.out_ckpt:
        ap.error("--merge-into-ckpt requires --out-ckpt")
    if args.strip_mdlm_head and not args.merge_into_ckpt:
        ap.error("--strip-mdlm-head requires --merge-into-ckpt")
    if min(args.epochs, args.patience, args.batch_size) < 1:
        ap.error("epochs, patience and batch size must be positive")
    queries, splits = _load_splits(args)
    examples = [_prepare(q) for q in queries]
    del queries
    config = dict(in_dim=FEATURE_DIM, d_model=args.ranker_dim, n_layers=args.ranker_layers,
                  n_heads=args.ranker_heads)
    folds = []
    best = -float("inf")
    for i, (train, val) in enumerate(splits, 1):
        state, result = _fit(examples, train, val, args, config)
        folds.append(result)
        print(f"Fold {i} best epoch {result['best_epoch']} objective={result['objective']:.5f}", flush=True)
        if result["objective"] > best:
            best, selected, best_state = result["objective"], i, state
    report = dict(folds=folds, selected_fold=selected, metrics=_summary(folds))
    if args.merge_into_ckpt:
        merge_into_checkpoint(args.merge_into_ckpt, args.out_ckpt, best_state, config, args.strip_mdlm_head)
    elif args.out_ckpt:
        Path(args.out_ckpt).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=best_state, config=config), args.out_ckpt)
    if args.out:
        save_json(report, args.out)
    return report


if __name__ == "__main__":
    main()
