"""Decisive Generator Oracle Ladder & Overfit Diagnostic (Codex Gate 1 P1).

Tests on 1xA800 in ~3 minutes:
1. Overfit sanity check (128 clean molecules, clean formula + clean FP + true length, 300 steps):
   proves mathematically whether SafeMDLMHead + FormulaEncoder can achieve >90% validity,
   >80% exact formula match, and >50% exact structure recovery when converged.
2. Molecule-disjoint Oracle Ladder on `pilot_1c_mdlm_2.5m/latest_ema.pt` across 64 unique
   `val_debug_500` molecules:
   - True formula + Oracle FP + True length (`n_steps=32` vs `n_steps=None` sequential 1-token/step)
   - Shuffled formula + Oracle FP + True length (isolates whether FormulaEncoder affects composition!)
   - True formula + Predicted FP (from `pilot_1a_bootstrapped_v2`) + True length vs Predicted length
   Logs strict SAFE validity, repaired RDKit validity, exact formula match, per-element MAE (C,H,N,O),
   raw_hit@16, and top1_tanimoto!
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from rdkit import Chem

from unims_v2.chem import formula_to_vector, inchikey14, mol_formula, mol_from_smiles, morgan_fp, safe_decode_to_mol, tanimoto_ecfp4
from unims_v2.constants import (
    ADDUCT_TO_ID,
    ADDUCT_UNK_ID,
    DEFAULT_DATA_ROOT,
    DEFAULT_WORKSPACE,
    ELEMENT_TO_ID,
    INSTRUMENT_TO_ID,
    INSTRUMENT_UNK_ID,
    ce_to_bin,
    normalize_instrument,
)
from unims_v2.data.manifests import load_massspecgym_tsv, save_json
from unims_v2.models.mdlm import extract_active_fp_tokens
from unims_v2.models.unims import UniMS2, UniMS2Config
from unims_v2.spectra import parse_peak_csv, select_and_featurize_peaks
from unims_v2.tokenizer import SafeBPETokenizer


def _eval_ladder_condition(
    model: UniMS2,
    tok: SafeBPETokenizer,
    items: List[Dict[str, object]],
    device: torch.device,
    n_draws: int = 16,
    n_steps: Optional[int] = 32,
    shuffle_formula: bool = False,
    use_pred_fp: bool = False,
    use_pred_len: bool = False,
    temperature: float = 0.80,
) -> Dict[str, float]:
    model.eval()
    n = len(items)
    strict_valid_cnt = 0
    repaired_valid_cnt = 0
    form_match_cnt = 0
    raw_hits = 0
    top1_tanis: List[float] = []
    elem_maes = {e: [] for e in ("C", "H", "N", "O")}

    t0 = time.perf_counter()
    for i, it in enumerate(items):
        true_smi = it["smiles"]
        true_ik = it["ik"]
        true_fvec = it["fvec"]
        use_fvec = items[(i + n // 2) % n]["fvec"] if shuffle_formula else true_fvec

        fp_vec = it["pred_fp"] if use_pred_fp else it["true_fp"]
        thr = 0.25 if use_pred_fp else 0.5
        bi, bp, bm = extract_active_fp_tokens(torch.from_numpy(fp_vec).unsqueeze(0).to(device), threshold=thr, max_bits=192)

        if use_pred_len:
            mu, sd = float(it["pred_len_mu"]), max(float(it["pred_len_sd"]), 3.0)
            lens = np.clip(np.round(np.random.normal(mu, sd, size=n_draws)), 6, 150).astype(np.int64)
            lens_t = torch.from_numpy(lens).to(device)
        else:
            lens_t = torch.full((n_draws,), int(it["true_len"]), dtype=torch.long, device=device)

        fv = torch.from_numpy(use_fvec).unsqueeze(0).expand(n_draws, -1).to(device)
        hf = torch.ones(n_draws, dtype=torch.bool, device=device)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            c_ctx, c_mask = model.mdlm_head.build_condition(fv, hf, bi.expand(n_draws, -1), bp.expand(n_draws, -1), bm.expand(n_draws, -1))
            out_ids = model.mdlm_head.sample_confidence(
                model.trunk, lens_t, c_ctx, c_mask, n_steps=n_steps, temperature=temperature
            )

        q_hit = False
        q_first_tani = 0.0
        got_first = False
        for d in range(n_draws):
            s_dec = tok.decode(out_ids[d].tolist(), skip_special=True)
            # Strict RDKit SMILES parse (no SAFE missing-attachment repair!)
            m_strict = Chem.MolFromSmiles(s_dec)
            if m_strict is not None and m_strict.GetNumAtoms() > 0:
                strict_valid_cnt += 1
            m_rep = safe_decode_to_mol(s_dec)
            if m_rep is not None and inchikey14(m_rep) is not None:
                repaired_valid_cnt += 1
                gen_fvec, ok = formula_to_vector(mol_formula(m_rep))
                if ok:
                    if np.array_equal(gen_fvec, true_fvec):
                        form_match_cnt += 1
                    for e in ("C", "H", "N", "O"):
                        eid = ELEMENT_TO_ID[e]
                        elem_maes[e].append(abs(int(gen_fvec[eid]) - int(true_fvec[eid])))
                g_ik = inchikey14(m_rep)
                if g_ik == true_ik:
                    q_hit = True
                if not got_first:
                    got_first = True
                    q_first_tani = tanimoto_ecfp4(true_smi, Chem.MolToSmiles(m_rep, canonical=True), n_bits=2048)
        if q_hit:
            raw_hits += 1
        top1_tanis.append(q_first_tani)

    tot_draws = max(n * n_draws, 1)
    return {
        "n_mols": n,
        "n_draws": n_draws,
        "strict_valid": strict_valid_cnt / tot_draws,
        "repaired_valid": repaired_valid_cnt / tot_draws,
        "exact_form_match": form_match_cnt / tot_draws,
        "raw_hit_any": raw_hits / max(n, 1),
        "first_valid_tanimoto": float(np.mean(top1_tanis)),
        "mae_C": float(np.mean(elem_maes["C"])) if elem_maes["C"] else -1.0,
        "mae_H": float(np.mean(elem_maes["H"])) if elem_maes["H"] else -1.0,
        "mae_N": float(np.mean(elem_maes["N"])) if elem_maes["N"] else -1.0,
        "mae_O": float(np.mean(elem_maes["O"])) if elem_maes["O"] else -1.0,
        "elapsed_sec": time.perf_counter() - t0,
    }


def _run_overfit_sanity(tok: SafeBPETokenizer, cache_dir: Path, device: torch.device) -> Dict[str, float]:
    """Overfit 128 clean molecules (true formula + clean FP + true length) for 350 steps."""
    safes, forms = [], []
    with open(cache_dir / "mols_2.5M_datasafe.tsv", "r", encoding="utf-8") as f:
        rdr = csv.DictReader(f, delimiter="\t")
        for r in rdr:
            mol = safe_decode_to_mol(r["safe"])
            if mol is None:
                continue
            ids = tok.encode(r["safe"], add_special=True)
            if 10 <= len(ids) <= 48:
                safes.append((r["safe"], ids, mol, r["formula"]))
            if len(safes) >= 128:
                break

    cfg = UniMS2Config(
        dim=256, trunk_layers=6, trunk_heads=8, spec_dim=256, spec_layers=2, spec_heads=4,
        vocab_size=tok.vocab_size, mask_id=tok.mask_id, pad_id=tok.pad_id, bos_id=tok.bos_id, eos_id=tok.eos_id,
        dropout=0.0,
    )
    m = UniMS2(cfg).to(device)
    opt = torch.optim.AdamW([p for n, p in m.named_parameters() if n.startswith(("trunk.", "mdlm_head."))], lr=1e-3)

    # Pack all 128 molecules into 1 static batch!
    B = len(safes)
    max_l = max(len(x[1]) for x in safes)
    x0 = torch.full((B, max_l), tok.pad_id, dtype=torch.long, device=device)
    tmask = torch.zeros((B, max_l), dtype=torch.bool, device=device)
    cmask = torch.zeros((B, max_l), dtype=torch.bool, device=device)
    fvec = torch.zeros((B, 60), dtype=torch.long, device=device)
    hf = torch.ones(B, dtype=torch.bool, device=device)
    fp_fps = [morgan_fp(x[2], n_bits=4096, radius=2, as_numpy=True) for x in safes]
    fp_t = torch.from_numpy(np.stack(fp_fps, 0).astype(np.float32)).to(device)
    bi, bp, bm = extract_active_fp_tokens(fp_t, threshold=0.5, max_bits=192)
    items = []
    for i, (s, ids, mol, fm) in enumerate(safes):
        L = len(ids)
        x0[i, :L] = torch.tensor(ids, device=device)
        tmask[i, :L] = True
        cmask[i, 1 : L - 1] = True
        fv, _ = formula_to_vector(mol_formula(mol))
        fvec[i] = torch.from_numpy(fv).to(device)
        items.append({
            "smiles": Chem.MolToSmiles(mol, canonical=True),
            "ik": inchikey14(mol),
            "fvec": fv,
            "true_fp": fp_fps[i].astype(np.float32),
            "pred_fp": fp_fps[i].astype(np.float32),
            "true_len": L - 2,
            "pred_len_mu": float(L - 2),
            "pred_len_sd": 1.0,
        })

    t0 = time.perf_counter()
    m.train()
    last_loss, last_acc = 0.0, 0.0
    for step in range(1, 401):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, st = m(
                mode="mdlm", x0=x0, token_mask=tmask, content_mask=cmask,
                formula_vec=fvec, has_formula=hf, fp_idx=bi, fp_probs=bp, fp_mask=bm,
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        last_loss, last_acc = st["mdlm_loss"], st["mdlm_acc"]

    ev = _eval_ladder_condition(m, tok, items[:32], device, n_draws=8, n_steps=None, temperature=0.5)
    ev["train_loss_400"] = last_loss
    ev["train_acc_400"] = last_acc
    ev["overfit_train_sec"] = time.perf_counter() - t0
    return ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mdlm-ckpt", type=str, required=True)
    ap.add_argument("--retsim-ckpt", type=str, required=True)
    ap.add_argument("--data-root", type=str, default=DEFAULT_DATA_ROOT)
    ap.add_argument("--workspace", type=str, default=DEFAULT_WORKSPACE)
    ap.add_argument("--n-mols", type=int, default=64)
    ap.add_argument("--repr", type=str, default="auto", choices=("auto", "safe", "smiles"))
    ap.add_argument("--skip-overfit", action="store_true", default=False)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ws = Path(args.workspace); cache_dir = ws / "data_cache"

    ck_m = torch.load(args.mdlm_ckpt, map_location=device, weights_only=False)
    rep_mode = ck_m.get("repr", "safe") if args.repr == "auto" else args.repr
    use_smiles = (rep_mode == "smiles")
    tok = SafeBPETokenizer.load(cache_dir / ("smiles_bpe_2048.json" if use_smiles else "safe_bpe_2048.json"))

    ov = {}
    if not args.skip_overfit:
        print("=== [1/2] Running 128-Molecule Overfit Sanity Check (400 steps) ===", flush=True)
        ov = _run_overfit_sanity(tok, cache_dir, device)
        print(json.dumps(ov, indent=2), flush=True)

    print(f"=== [2/2] Running Molecule-Disjoint Oracle Ladder ({rep_mode}) on {args.mdlm_ckpt} ===", flush=True)
    mdlm = UniMS2(UniMS2Config(**ck_m["cfg"])).to(device)
    mdlm.load_state_dict(ck_m["model"]); mdlm.eval()

    ck_r = torch.load(args.retsim_ckpt, map_location=device, weights_only=False)
    retsim = UniMS2(UniMS2Config(**ck_r["cfg"])).to(device)
    retsim.load_state_dict(ck_r["model"]); retsim.eval()

    rows = load_massspecgym_tsv(Path(args.data_root) / "msgym" / "MassSpecGym1.5.tsv")
    panels = json.loads((cache_dir / "val_panels.json").read_text())
    val_rows = [r for r in rows if r["fold"].strip() == "val" and r["identifier"].strip() in set(panels["val_debug_500"])]
    val_safe = json.loads((cache_dir / "msg_val_smiles_to_safe.json").read_text())

    seen = set(); items = []
    for r in val_rows:
        smi = r["smiles"].strip()
        if smi in seen or smi not in val_safe:
            continue
        mol = mol_from_smiles(smi)
        if mol is None:
            continue
        ik = inchikey14(mol)
        if ik is None:
            continue
        seen.add(smi)
        fv, ok = formula_to_vector(mol_formula(mol))
        if not ok:
            continue
        true_fp = morgan_fp(mol, n_bits=4096, radius=2, as_numpy=True).astype(np.float32)
        seq_s = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False) if use_smiles else val_safe[smi]
        tlen = max(4, min(160, len(tok.encode(seq_s))))

        # Get predicted FP & length from retsim checkpoint
        mzs, ints = parse_peak_csv(r["mzs"], r["intensities"])
        pf, pmz = select_and_featurize_peaks(mzs, ints, float(r["precursor_mz"]))
        ad_id = ADDUCT_TO_ID.get((r.get("adduct") or "[M+H]+").strip(), ADDUCT_UNK_ID)
        inorm = normalize_instrument(r.get("instrument_type"))
        in_id = INSTRUMENT_TO_ID.get(inorm, INSTRUMENT_UNK_ID) if inorm else INSTRUMENT_UNK_ID
        ce_raw = r.get("collision_energy")
        ce_v = float(ce_raw) if (ce_raw is not None and str(ce_raw).strip() not in ("", "nan", "None")) else None
        ce_id = ce_to_bin(ce_v)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            so = retsim.encode_spectrum(
                torch.from_numpy(pf).unsqueeze(0).to(device),
                torch.from_numpy(pmz).unsqueeze(0).to(device),
                torch.ones((1, len(pmz)), dtype=torch.bool, device=device),
                torch.tensor([ad_id], device=device), torch.tensor([in_id], device=device), torch.tensor([ce_id], device=device),
                formula_vec=torch.from_numpy(fv).unsqueeze(0).to(device),
                has_formula=torch.tensor([True], dtype=torch.bool, device=device),
            )
            pred_fp = torch.sigmoid(so["fp_logits"].float())[0].cpu().numpy()
            pred_mu = float(so["length_mean"].item())
            pred_sd = float(torch.exp(so["length_log_std"]).item())
        items.append({
            "smiles": smi, "ik": ik, "fvec": fv,
            "true_fp": true_fp, "pred_fp": pred_fp,
            "true_len": tlen, "pred_len_mu": pred_mu, "pred_len_sd": pred_sd,
        })
        if len(items) >= args.n_mols:
            break

    ladder = {}
    configs = [
        ("1_oracle_all_32step", dict(n_steps=32, shuffle_formula=False, use_pred_fp=False, use_pred_len=False)),
        ("2_oracle_all_seq1tok", dict(n_steps=None, shuffle_formula=False, use_pred_fp=False, use_pred_len=False)),
        ("3_shuffled_formula_seq1tok", dict(n_steps=None, shuffle_formula=True, use_pred_fp=False, use_pred_len=False)),
        ("4_pred_fp_true_len_seq1tok", dict(n_steps=None, shuffle_formula=False, use_pred_fp=True, use_pred_len=False)),
        ("5_pred_fp_pred_len_seq1tok", dict(n_steps=None, shuffle_formula=False, use_pred_fp=True, use_pred_len=True)),
    ]
    for name, kw in configs:
        torch.manual_seed(42); np.random.seed(42)
        res = _eval_ladder_condition(mdlm, tok, items, device, n_draws=16, **kw)
        ladder[name] = res
        print(
            f"  {name:28s} | strict_val={100*res['strict_valid']:.1f}% rep_val={100*res['repaired_valid']:.1f}% "
            f"form={100*res['exact_form_match']:.2f}% hit@16={100*res['raw_hit_any']:.1f}% "
            f"tani={res['first_valid_tanimoto']:.4f} | MAE(C={res['mae_C']:.2f}, H={res['mae_H']:.2f}, N={res['mae_N']:.2f}, O={res['mae_O']:.2f})",
            flush=True,
        )

    full = {"overfit_128": ov, "oracle_ladder": ladder}
    if args.out:
        save_json(full, args.out)


if __name__ == "__main__":
    main()
