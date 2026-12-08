# Sub-1B Targeted Sentiment Distillation on SentiBench

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20%26%20Data-yellow)](https://huggingface.co/nguyendevwk/qwen3-0.6b-sentibench-distill)

Official public release of our unified, memory-efficient knowledge distillation and format-aligned 4-shot replay pipeline for **Sub-1B Unified Sentiment Analysis** (`Qwen/Qwen3-0.6B`, cross-validated on `Qwen/Qwen2.5-0.5B-Instruct` and `unsloth/Llama-3.2-1B-Instruct`) evaluated on **100% of SentiBench (12/12 tasks, $N = 11,974$ test samples; zero subsampling, zero task routing, 0% SHA-256 test leakage)**.

---

## Key Contributions & Fairness Boundary

- **Strict Comparison Boundary:** Phases 1–2 (`57.80% → 59.06%`) operate under **Pure Distillation** (`Unseen FSA`, matching the original SentiKD paper setting). Phases 3–4 (`63.82% → 67.28%`) operate under **In-Domain SFT + Distillation Replay** (human-gold `train.json` with 0% SHA-256 test/dev leakage) to measure single-model Sub-1B capacity.
- **Chunked Target-Only Cross-Entropy (`C = 128`) & PM-SN-SeqKD:** Computes `fp32` Cross-Entropy strictly on valid target tokens (`y != -100`) in 128-token chunks with per-sample normalization, capping peak VRAM at ~12.4 GB on Tesla T4 (15 GB) and unlocking 7-module LoRA `r = 64` (`α = 128`).
- **Format-Aligned 4-Shot Replay (`Only 4-Shot`, `67.28%`, 3-seed `66.68 ± 0.57%`):** Resolves 0-shot/4-shot train–test mismatch without distorting natural class priors, outperforming `0-Shot Upsample` (`+3.83 pp`, $p < 0.0001$), `Pure In-Domain SFT` (`+1.78 pp`, $p < 0.0001$), `LoRA r = 16` (`+4.88 pp`, $p < 0.0001$), and post-hoc Branch B merging (`SVD-DARE-TIES +4.95 pp`, `WiSE-FT +5.21 pp`, $p < 0.0001$).
- **Cross-Backbone Validation & Capacity Threshold:** Same pipeline lifts `Qwen2.5-0.5B` by `+15.81 pp` (`45.72% → 61.53%`; Pure SFT `61.73%`, $p = 0.5368$ ns) and `Llama-3.2-1B` by `+17.34 pp` (`50.11% → 67.44%`, exceeding published SentiKD `60.77%`). Auxiliary distillation data yields significant MSA gains at $\ge 0.6\text{B}$ ($p < 0.0001$) but not at $0.5\text{B}$ ($p = 0.5368$).

---

## Main Results on Full SentiBench (12/12 Tasks, $N = 11,974$)

| Configuration | BSA Mean | MSA Mean | ABSA/FSA Mean | Twitter17 | Irony18 | ASQP | **Avg-12 F1 (%)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-0.6B Base Raw` | 77.26 | 54.46 | 25.34 | 48.73 | 62.54 | 9.59 | **52.36** |
| `Phase 1: Pure SeqKD (r=16, Unseen FSA)` | 83.86 | 60.17 | 29.37 | 60.96 | 68.15 | 12.58 | **57.80** |
| `Phase 2: ICLDist + Task Policy (Unseen FSA)` | 86.02 | 60.62 | 30.56 | 66.80 | 65.74 | 12.70 | **59.06** |
| `Phase 3: Human-Gold FSA (r=64, 0-Shot Replay)` | 81.20 | 58.39 | 51.88 | 49.04 | 66.27 | 34.69 | **63.82** |
| `Phase 4a: FCB-Replay (r=64, seed 42 / 3-seed)` | 84.92 | 63.09 | 49.27 | 63.16 | 64.45 | 33.17 | **65.76** *(65.42 ± 0.85)* |
| `Phase 4b: Only 4-Shot (r=64, seed 42 / 3-seed)` | 85.86 | 60.54 | **55.44** | 66.58 | 51.43 | 40.58 | **67.28** *(66.68 ± 0.57)* |
| `Ablation: Pure In-Domain SFT (Qwen3-0.6B, no 80k)` | 86.29 | 54.57 | 55.64 | 67.98 | 39.98 | 42.84 | **65.50** |
| `Branch B: Block-Concat WiSE-FT (r=80)` / `SVD-DARE-TIES (r=64)` | 83.73 / 83.08 | 58.52 / 57.61 | 43.96 / 46.29 | 59.32 / 57.52 | 66.01 / 65.09 | 26.90 / 31.21 | **62.07 / 62.33** |
| `Cross-Gen: Qwen2.5-0.5B Base → Only 4-Shot / Pure SFT` | 77.47 → 85.59 | 46.21 → 49.59 | 13.48 → 49.41 | 68.96 | 37.63 | 39.45 | **45.72 → 61.53 / 61.73** |
| `Cross-Arch: Llama-3.2-1B Base → Only 4-Shot` | 82.72 → **88.31** | 43.95 → **61.63** | 23.66 → 52.39 | **70.78** | **66.37** | 38.96 | **50.11 → 67.44** |

Full Stratified Paired Bootstrap significance results ($B = 10,000$, max parity diff `0.0050 pp`) are stored in [`results/statistical_significance_audit.json`](results/statistical_significance_audit.json).

---

## Quickstart (Single Dataset, Full 12/12, Base & Original Paper Distilled Models)

### 1. Install Dependencies & Download Official SentiBench Datasets
```bash
pip install -r requirements.txt
python -m src.data.download_sentibench_datasets --output_dir ./datasets
```

### 2. Download Published LoRA Adapters
```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('nguyendevwk/qwen3-0.6b-sentibench-distill', local_dir='./hf_artifacts')"
```

### 3. Single-Dataset Evaluation (`--tasks`)
```bash
# Evaluate a single dataset (e.g. sc/sst2 or absa/asqp_rest16)
python -m src.evaluation.run_sentibench \
  --model_name_or_path Qwen/Qwen3-0.6B \
  --adapter ./hf_artifacts/checkpoints/fcb_replay_r64_seed42 \
  --datasets_dir ./datasets \
  --output_dir ./results/single_asqp \
  --tasks absa/asqp_rest16 \
  --gpu_id 0 --policy raw --seed 42
```

### 4. Full 12/12 Evaluation (Base, Original Paper Distilled, or LoRA Adapter)
```bash
# A) Base model (omit --adapter)
python -m src.evaluation.run_sentibench \
  --model_name_or_path Qwen/Qwen3-0.6B \
  --datasets_dir ./datasets --output_dir ./results/eval_base --gpu_id 0 --policy raw --seed 42

# B) Original Paper Distilled Models (Zhang et al., 2025 — merged weights, omit --adapter)
#    Options: zhang-yice/llama-3-1B-sentiment-distillation-v1
#             zhang-yice/Qwen2.5-1.5B-sentiment-distillation-v1
#             zhang-yice/llama-3-3B-sentiment-distillation-v1
python -m src.evaluation.run_sentibench \
  --model_name_or_path zhang-yice/Qwen2.5-1.5B-sentiment-distillation-v1 \
  --datasets_dir ./datasets --output_dir ./results/eval_paper_qwen25_15b --gpu_id 0 --policy raw --seed 42

# C) Proposed LoRA Adapter (Full 12/12)
python -m src.evaluation.run_sentibench \
  --model_name_or_path Qwen/Qwen3-0.6B \
  --adapter ./hf_artifacts/checkpoints/fcb_replay_r64_seed42 \
  --datasets_dir ./datasets --output_dir ./results/eval_fcb_replay --gpu_id 0 --policy raw --seed 42
```

### 5. Interactive Jupyter Notebook
See [`notebooks/Reproduce_Sub1B_SentiBench.ipynb`](notebooks/Reproduce_Sub1B_SentiBench.ipynb) for ready-to-run cells covering all 12 individual datasets, all 3 base models, all 3 original paper distilled models, dual-GPU parallel execution, and paired bootstrap inspection.

---

## Citation

```bibtex
@inproceedings{zhang2025sentibench,
  title={Targeted Distillation for Sentiment Analysis},
  author={Zhang, Yice and Xie, Guangmin and Lin, Jianyu and Bao, Jianzhu and Wang, Qianlong and Zeng, Xi and Xu, Ruifeng},
  booktitle={Proceedings of EMNLP},
  year={2025}
}
```
