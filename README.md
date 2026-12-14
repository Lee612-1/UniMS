# UniMS: Unified Bidirectional Modeling of Molecules and Mass Spectra

[![HuggingFace Model](https://img.shields.io/badge/HuggingFace-lyt12%2FUniMS-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/lyt12/UniMS)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**UniMS** is a single unified bidirectional model (~850M parameters) for tandem mass spectrometry (**MS/MS**) that performs **mass retrieval**, **formula retrieval**, **exact-mass forward spectrum simulation**, and **database-free *de novo* structure elucidation** (both Known-Formula and Unknown-Formula) from one locked checkpoint with **zero external learned predictors** at inference.

![UniMS Overview](assets/overview.png)

## Key Architectural Highlights

- **Shared Token-Level Hubs (`Peak↔Atom MaxSim`)**: A 12-layer Peak-Set Spectrum Encoder (with exact-mass difference $|\Delta m/z|$ attention bias and gated internal subformula conditioning) and a 16-layer Graphormer Molecular Trunk align individual fragment peaks and heavy atoms via bidirectional late interaction.
- **Dual-Mode LoRA Adaptation**: Two lightweight task-routed low-rank adapters resolve the invariance–sensitivity tension without perturbing base retrieval weights:
  - *SpecFP LoRA* (rank 64): predicts 4,096-bit ECFP4 fingerprint posteriors $\hat{f}$.
  - *Sim LoRA* (rank 32) + 6-layer Exact-Mass Fragment-DAG Simulator Head: performs single-stage bond-cleavage fragmentation simulation ($\le 3$ cuts, $\le 384$ fragments, $\delta_H \in [-6, +6]$) across $\text{[M+H]}^+$, $\text{[M+Na]}^+$, and annotated/unannotated collision energies.
- **Peak-Grounded Causal SMILES Decoder + Internal Unknown-F Solver**: A 16-layer rotary-embedding Transformer with zero-initialized gated live-peak cross-attention, 16-view multi-density fingerprint querying, vectorized formula/syntax GPU masking, and grouped KV-caching.
- **Closed-Loop Bidirectional Verification**: Self-bootstrapped synthetic supervision (17.9M exact-mass spectra across 8.9M holdout-disjoint molecules) paired at test time with 3-way retrieval fusion and an embedded 0.48M-parameter permutation-equivariant Set-Transformer (*UnifiedIsomerRanker*).

## Main Results on MassSpecGym (Single Locked Checkpoint)

All test evaluations below originate from the exact same locked checkpoint (`UniMS3_Final_Locked.pt`, SHA-256 `70c1790dcc541ebd80e690fc1cc303cc1488a2ac9dff86e2d393904cb3efd7a2`) with zero external learned predictors:

### 1. Database-Free *De Novo* Structure Elucidation (All 17,556 Test Spectra)

| Setting | Method | Top-1 Acc (%) | MCES@1 ↓ | Tanimoto@1 ↑ | Top-10 Acc (%) | MCES@10 ↓ | Tanimoto@10 ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Known-F** | FRIGID | 9.05 | 12.60 | 0.39 | 12.23 | 11.41 | 0.43 |
| **Known-F** | MS-GPT ($B=100$) | 10.22 | 12.09 | 0.39 | 13.21 | 10.55 | 0.45 |
| **Known-F** | MS-GPT ($B=1000$) | 10.75 | — | — | 15.07 | — | — |
| **Known-F** | **UniMS (Full)** | **11.89** | **11.79** | **0.40** | **20.35** | **9.75** | **0.50** |
| **Unknown-F** | MS-GPT + MIST-CF | 6.83 | 29.34 | 0.25 | 8.58 | 22.78 | 0.32 |
| **Unknown-F** | **UniMS (Full)** | **7.47** | **17.47** | **0.31** | **12.90** | **13.88** | **0.40** |

### 2. Mass & Formula Retrieval (Hit@1 / Hit@5 / Hit@20, %)

| Split | Mass Retrieval | Formula Retrieval |
| :--- | :---: | :---: |
| **Full Official Test (17,556 spectra)** | **57.44 / 77.38 / 87.65** | **43.94 / 69.43 / 83.79** |
| **`simulation_challenge` (9,954 spectra)** | **73.68 / 91.84 / 97.03** | **51.94 / 82.88 / 94.42** |

### 3. Forward Spectrum Simulation (`simulation_challenge`, 9,954 Spectra)

- **Cosine Similarity**: `0.5669` (`0.5408` precursor-excluded cosine)
- **Jensen–Shannon Similarity**: **`0.5447`** (+0.065 over GLACIER / leaderboard ICEBERG)
- **Single-A800 Latency (Batch=1)**: `55.1 ms` raw-SMILES simulation (`31.0 ms` cached), `0.88 s` 3-way mass retrieval, `3.46 s` full Known-F *de novo* elucidation (`6.22 GB` peak allocated CUDA memory).

## Installation

```bash
git clone https://github.com/Lee612-1/UniMS.git
cd UniMS
pip install -e ".[eval]"
```

## Download Locked Checkpoint & Tokenizer

The locked weights (`UniMS3_Final_Locked.pt`, 3.2 GB) and BPE tokenizer (`smiles_bpe_2048.json`) are hosted on HuggingFace at [`lyt12/UniMS`](https://huggingface.co/lyt12/UniMS):

```bash
pip install huggingface-hub
hf download lyt12/UniMS --local-dir ./checkpoints
```

Verify integrity:
```bash
shasum -a 256 ./checkpoints/UniMS3_Final_Locked.pt
# Expected: 70c1790dcc541ebd80e690fc1cc303cc1488a2ac9dff86e2d393904cb3efd7a2
```

## Quickstart Evaluation

Set `UNIMS_DATA_ROOT` to your local MassSpecGym v1.5 data directory (containing `msgym/MassSpecGym1.5.tsv` and retrieval candidate JSONs) and `UNIMS_WORKSPACE` to your working directory (with `data_cache/smiles_bpe_2048.json` copied from `assets/smiles_bpe_2048.json`):

```bash
mkdir -p data_cache
cp assets/smiles_bpe_2048.json data_cache/smiles_bpe_2048.json
export UNIMS_DATA_ROOT=./data
export UNIMS_WORKSPACE=.
```

### Mass & Formula Retrieval (3-Way Unified)
```bash
python -m unims_v2.scripts.eval_bidirectional_retrieval \
  --ckpt checkpoints/UniMS3_Final_Locked.pt \
  --eval-fold test \
  --out results/retrieval_test.json
```

### Known-Formula *De Novo* Elucidation (All 17,556 Test Spectra)
```bash
python -m unims_v2.scripts.eval_ar_multiband \
  --ckpt checkpoints/UniMS3_Final_Locked.pt \
  --eval-fold test \
  --all-spectra \
  --max-confirm-mols 0 \
  --draws 512 \
  --shortlist-k 12 \
  --ring-track \
  --dense-bands \
  --use-isomer-ranker \
  --out results/denovo_known_test.json
```

### Unknown-Formula *De Novo* Elucidation (Zero External Formula Predictors)
```bash
python -m unims_v2.scripts.eval_ar_multiband \
  --ckpt checkpoints/UniMS3_Final_Locked.pt \
  --eval-fold test \
  --all-spectra \
  --max-confirm-mols 0 \
  --draws 512 \
  --shortlist-k 12 \
  --ring-track \
  --dense-bands \
  --unknown-formula \
  --unknown-reencode-hypotheses \
  --use-isomer-ranker \
  --out results/denovo_unknown_test.json
```

### Single-GPU Latency Microbenchmark
```bash
python -m unims_v2.scripts.bench_single_gpu_latency \
  --ckpt checkpoints/UniMS3_Final_Locked.pt \
  --tokenizer assets/smiles_bpe_2048.json \
  --out results/latency_benchmark.json
```

## Repository Structure

```text
UniMS/
├── assets/                     # BPE tokenizer (smiles_bpe_2048.json) & overview figure
├── results/unims3_final_locked/# Locked MassSpecGym v1.5 evaluation summaries & statistical CIs
├── unims_v2/
│   ├── models/                 # Peak-Set encoder, Graphormer trunk, Dual-Mode LoRA, DAG simulator, AR decoder, Set-Transformer ranker
│   ├── data/                   # MassSpecGym datasets & splits
│   ├── scripts/                # Training, self-bootstrapped flywheel, evaluation, latency & provenance audit scripts
│   ├── tests/                  # Unit & protocol verification tests (pytest)
│   ├── chem.py                 # Canonical RDKit sanitization, Hill formulas, InChIKey-14, ECFP4
│   ├── fragments.py            # Exact-mass 3-cut bond-cleavage DAG enumeration
│   ├── spectra.py              # Peak preprocessing & exact-mass metrics
│   └── tokenizer.py            # 2,048-token SMILES BPE wrapper
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Running Unit Tests

```bash
pytest unims_v2/tests/
```

## License

This project is released under the [MIT License](LICENSE).
