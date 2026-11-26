# Sub-1B Targeted Sentiment Distillation on SentiBench

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20%26%20Data-yellow)](https://huggingface.co/nguyendevwk/qwen3-0.6b-sentibench-distill)

Official public release of our unified, memory-efficient knowledge distillation pipeline for **Sub-1B Unified Sentiment Analysis** (`Qwen/Qwen3-0.6B`) evaluated across all **12 SentiBench tasks** ($N = 11,974$ test samples; zero subsampling, zero task-specific routing).

---

## Key Contributions

1. **Sliced Target Logits (`C = 128`) & PM-SN-SeqKD (`Stage 1`):**
   - Computes `fp32` cross-entropy strictly on valid response tokens in chunks of $C = 128$, cutting peak logits memory by **~94%** and enabling stable 2,048-token distillation of `Qwen3-0.6B` (`|V| = 151,936`) on a single 15 GB GPU.
   - Prompt-Masked Sample-Normalized Sequence KD (`replay_ratio = 0.10`) prevents response-length bias across heterogeneous tasks.
2. **5-Gate IFD Filtering & Cascaded-TAKD-FSA (`Stage 2`):**
   - Bridges the sub-1B capacity gap on structured extraction (`ATSA`, `ACSA`, `ASQP`, `Opener SSA`) via a 3B teaching assistant and strict SHA-256 zero-leakage + `IFD <= 1.0` data curation, lifting `Avg-12 F1` from **52.36%** to **63.82%** (`+11.46 pp`).
3. **FCB-Replay (`Stage 3`):**
   - Combines **4-Shot Format Alignment** with **Class-Balanced Upsampling** (`TARGET_QUOTAS`, 11,095 total samples), lifting `Avg-12 F1` to **66.71%** (seed 42; **65.73 ± 0.94%** across seeds 42/43/44) and outperforming `Base Raw` on **12/12** tasks—exceeding 1.1B–2.7B baselines (`OPT-1.3B`, `TinyLlama-1.1B`, `Phi-2-2.7B`, `Gemma-2-2.6B`) and closely approaching `Llama-3-8B` (**67.22%**).
4. **Post-Hoc LoRA Merging (Independent Branch B):**
   - **Block-Concat WiSE-FT** ($\alpha = 0.50$, `62.07%`) and **SVD-Aligned DARE-TIES** ($p = 0.65$, `62.33%`) demonstrate retraining-free cross-rank adapter fusion (`r=16` + `r=64`).

---

## Main Results on Full SentiBench (12/12 Tasks, $N = 11,974$)

| Configuration (`Qwen3-0.6B`) | IMDb | Yelp2 | SST2 | Twitter | Irony | Emoti. | Stance | Intim. | ATSA | ACSA | ASQP | SSA | **Avg-12 F1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base Raw` | 82.75 | 90.20 | 87.37 | 48.73 | 62.54 | 59.75 | 61.55 | 34.01 | 36.57 | 36.73 | 9.59 | 18.47 | **52.36** |
| `Stage 1: PM-SN-SeqKD` | 89.20 | 95.30 | 87.81 | 62.89 | 63.70 | 64.93 | 61.18 | 41.00 | 45.69 | 49.07 | 21.86 | 24.47 | **58.92** |
| `Stage 2: Cascaded-TAKD-FSA` | 86.26 | 93.19 | 89.07 | 50.67 | 65.58 | 66.52 | 64.26 | 38.07 | 57.64 | 70.64 | 42.19 | 41.78 | **63.82** |
| `Stage 3: FCB-Replay (seed 42)` | 90.10 | 95.80 | 90.61 | 63.16 | 64.45 | 69.10 | 72.18 | 46.63 | 57.54 | 64.49 | 33.17 | 41.89 | **65.76** |
| `FCB-Replay (3-seed Mean ± Std)` | — | — | — | — | — | — | — | — | — | — | — | — | **65.42 ± 0.85** |
| `Branch B: SVD-DARE-TIES (p=0.65)` | 90.20 | 95.80 | 88.80 | 57.52 | 65.09 | 65.53 | 63.22 | 36.60 | 55.23 | 62.13 | 33.24 | 36.57 | **62.33** |
| `Branch B: Block-Concat WiSE-FT (α=0.5)` | 90.10 | 95.70 | 89.30 | 59.32 | 66.08 | 64.17 | 62.73 | 36.22 | 52.87 | 61.61 | 32.16 | 34.62 | **62.07** |

Full per-task metrics (including `Only 4-Shot` `67.28%`, `Only Upsample` `63.45%`, `r=16` `62.40%`, `r=32` `64.45%`, `seeds 43/44`) are stored in [`results/benchmark_summary.json`](results/benchmark_summary.json).

---

## Repository Structure

```text
├── configs/                  # Task registry & zero-leakage SHA-256 test manifest
├── notebooks/                # End-to-end Colab/Kaggle reproduction notebook (!python)
├── results/                  # Consolidated 12-task benchmark results & SHA-256 manifest
├── src/
│   ├── data/                 # 5-gate IFD corpus builder & FCB-Replay data balancer
│   ├── training/             # Sliced Target Logits + PM-SN-SeqKD / TAKD / FCB-Replay
│   ├── merging/              # Block-Concat WiSE-FT & SVD-Aligned DARE-TIES
│   └── evaluation/           # Unified 12-task SentiBench evaluator & Contextual Calibration
├── LICENSE                   # MIT License
└── requirements.txt
```

---

## Quickstart

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Download Published Adapters, Curated Inputs & Manifests
```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('nguyendevwk/qwen3-0.6b-sentibench-distill', local_dir='./hf_artifacts')"
```

### 3. Evaluate on Full SentiBench (12/12 Tasks)
```bash
python -m src.evaluation.run_sentibench \
  --model_name_or_path Qwen/Qwen3-0.6B \
  --adapter ./hf_artifacts/checkpoints/fcb_replay_r64_seed42 \
  --datasets_dir ./datasets \
  --output_dir ./results/eval_fcb_replay \
  --policy raw \
  --seed 42
```

### 4. Interactive Notebook
See [`notebooks/Reproduce_Sub1B_SentiBench.ipynb`](notebooks/Reproduce_Sub1B_SentiBench.ipynb) for `!python` cell-by-cell execution of evaluation, 3-stage training, and post-hoc adapter merging.

---

## Acknowledgements & Citation

Our evaluation suite and task schemas build directly upon the official **SentiBench** benchmark ([HITSZ-HLT/Sentiment-Distillation](https://github.com/HITSZ-HLT/Sentiment-Distillation), [zhang-yice/sentiment-distillation-v1](https://huggingface.co/datasets/zhang-yice/sentiment-distillation-v1)):

```bibtex
@article{zhang2025sentibench,
  title={Targeted Distillation for Unified Sentiment Analysis},
  author={Zhang, Yice and others},
  journal={arXiv preprint arXiv:2503.03225},
  year={2025}
}
```
