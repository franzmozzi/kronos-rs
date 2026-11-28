# Kronos Model Comparison: `Kronos-base` vs `Kronos-small` vs `Kronos-mini`

Generated: `2026-11-28T02:25:19.964010+00:00` | Commit: `14d0e9f`

Head-to-head benchmark of all three official public Kronos checkpoints (`NeoQuasar`) running through `kronos-rs` (`--features "cuda,hf-hub"`) and the official PyTorch reference (`scripts/Kronos_ref`), following the same MLPerf Inference / Power & cgroup v2 methodology documented in [BENCHMARKS.md](BENCHMARKS.md).

## 1. Model Specifications & Footprint (`F32`, `lb=400, pred_len=24`)

| Model | Tokenizer | Params | Arch (`L / D / H`) | `max_context` | Disk (Tok+Model) | GPU VRAM Δ (`s=1`) | VPS 1-vCPU Steady RSS (`s=1`) | VPS 1-vCPU Cgroup Peak (`s=1`) |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| **Kronos-base** | `Kronos-Tokenizer-base` | 102.3M | 12L / 832d / 16H | `512` | 405.4 MiB | 660.6 MiB | 636.3 MiB | **600.8 MiB** |
| **Kronos-small** | `Kronos-Tokenizer-base` | 24.7M | 8L / 512d / 8H | `512` | 109.5 MiB | 308.6 MiB | 315.2 MiB | **257.9 MiB** |
| **Kronos-mini** | `Kronos-Tokenizer-2k` | 4.1M | 4L / 256d / 4H | `2048` | 30.8 MiB | 180.6 MiB | 219.7 MiB | **157.3 MiB** |

## 2. GPU Performance, Energy & Parity (RTX 4060 Laptop GPU, `F32`, `lb=400, p=24`)

| Model | Scenario | Rust p50 (ms) | PyTorch p50 (ms) | Rust Tok/s | PyTorch Tok/s | Speedup | Rust / Py VRAM Δ | Rust / Py Energy (J) | Rust Tok/J | Parity (`max_rel_diff`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| **Kronos-base** | Greedy (`s=1`) | **100.18** | 417.34 | **479.1** | 115.0 | **4.17x** | 661 / 583 MiB | **6.28** / 47.11 J | 7.6 | `9.69e-07` |
| **Kronos-base** | Stoch (`s=5`) | **153.40** | 1765.22 | **1564.5** | 136.0 | **11.51x** | 885 / 731 MiB | **9.90** / 194.47 J | 24.2 | stochastic |
| **Kronos-small** | Greedy (`s=1`) | **44.41** | 170.70 | **1080.9** | 281.2 | **3.84x** | 309 / 269 MiB | **2.09** / 12.54 J | 23.0 | `7.26e-07` |
| **Kronos-small** | Stoch (`s=5`) | **79.38** | 490.17 | **3023.5** | 489.6 | **6.17x** | 405 / 355 MiB | **3.40** / 55.71 J | 70.5 | stochastic |
| **Kronos-mini** | Greedy (`s=1`) | **23.43** | 106.56 | **2048.9** | 450.4 | **4.55x** | 181 / 179 MiB | **0.68** / 4.10 J | 71.2 | `6.72e-07` |
| **Kronos-mini** | Stoch (`s=5`) | **48.10** | 120.63 | **4989.6** | 1989.5 | **2.51x** | 245 / 233 MiB | **1.52** / 10.57 J | 157.4 | stochastic |

## 3. Low-Resource VPS Performance (`F32`, `lb=400, p=24`)

### 3.1 1 vCPU / 1536 MiB / 0 Swap (`taskset -c 0`, `RAYON_NUM_THREADS=1`)

| Model | Scenario | Rust p50 (ms) | PyTorch p50 (ms) | Rust Tok/s | Speedup | Rust Steady / Peak RSS | Rust Cgroup Peak | RAM Drift | Parity |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **Kronos-base** | Greedy (`s=1`) | **1517.0** | 20827.2 | **31.6** | **13.73x** | 636 / 979 MiB | **600.8 MiB** | +0.00 MiB | `2.25e-06` |
| **Kronos-base** | Stoch (`s=5`) | **2306.8** | 98229.9 | **104.0** | **42.58x** | 794 / 979 MiB | **781.9 MiB** | +6.73 MiB | stochastic |
| **Kronos-small** | Greedy (`s=1`) | **440.6** | 5414.1 | **108.9** | **12.29x** | 315 / 383 MiB | **257.9 MiB** | +0.00 MiB | `1.32e-06` |
| **Kronos-small** | Stoch (`s=5`) | **779.0** | 26235.3 | **308.1** | **33.68x** | 388 / 436 MiB | **364.6 MiB** | +4.14 MiB | stochastic |
| **Kronos-mini** | Greedy (`s=1`) | **141.9** | 993.1 | **338.3** | **7.00x** | 220 / 229 MiB | **157.3 MiB** | +0.00 MiB | `1.27e-06` |
| **Kronos-mini** | Stoch (`s=5`) | **363.6** | 4900.2 | **660.1** | **13.48x** | 250 / 297 MiB | **225.9 MiB** | +0.00 MiB | stochastic |

### 3.2 2 vCores — OVH Essential Sweet Spot (`taskset -c 0,2`, `RAYON_NUM_THREADS=2`, `kronos-rs`)

| Model | `s=1` p50 (ms) | `s=1` Tok/s | `s=5` p50 (ms) | `s=5` Tok/s | Steady / Peak RSS (`s=5`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **Kronos-base** | **1103.5** | 43.5 | **1607.9** | 149.3 | 795 / 979 MiB |
| **Kronos-small** | **393.9** | 121.9 | **610.2** | 393.3 | 389 / 436 MiB |
| **Kronos-mini** | **136.3** | 352.1 | **296.5** | 809.5 | 242 / 298 MiB |

## 4. Long-Context Showcase (`Kronos-mini`, `lb=1024, max_context=2048, pred_len=24, s=1, F32`)

| Device | Rust p50 (ms) | PyTorch p50 (ms) | Rust Tok/s | Speedup | Rust Memory Footprint | Parity (`max_rel_diff`) |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| GPU (CUDA) | **40.09** | 112.74 | **1197.4** | **2.81x** | VRAM Δ `244.6 MiB` | `2.21e-06` |
| VPS 1 vCPU (`1536M`, 0 swap) | **582.1** | 2986.0 | **82.5** | **5.13x** | Cgroup Peak `236.1 MiB` / Steady `260.2 MiB` | `3.24e-06` |

## 5. Illustrative Held-Out Forecast Comparison (`regression_input.csv`, 5 × 24-candle windows)

> **Methodological caveat**: Single-instrument sample (5 non-overlapping 24-candle windows on `regression_input.csv` in greedy `F32`). Shown to illustrate prediction divergence across checkpoints, **not** as a general multi-asset accuracy benchmark.

| Model Variant | Lookback | Close MAE | Close MAPE | 24-Step Direction Hits | Mean Rel Diff vs `Kronos-base` |
| :--- | :---: | ---: | ---: | :---: | ---: |
| **Kronos-base** | `400` | 0.05679 | 0.581% | 3 / 5 (60%) | ref |
| **Kronos-small** | `400` | 0.07519 | 0.771% | 3 / 5 (60%) | 0.257% |
| **Kronos-mini** | `400` | 0.06143 | 0.630% | 3 / 5 (60%) | 0.555% |
| **Kronos-mini (long ctx)** | `1024` | 0.08303 | 0.853% | 2 / 5 (40%) | 0.732% |

## 6. Trade-Offs & Model Selection Guide

| Checkpoint | Key Strengths | Trade-Offs | Best Use Case |
| :--- | :--- | :--- | :--- |
| **`Kronos-base`** (102.3M) | Highest model capacity (`12L / 832d`); strongest default signal quality | Heaviest RAM (`601–782 MiB` cgroup peak) & slowest on 1-vCPU (`1.52–2.31 s` local, `~2–4.5 s` cloud) | Primary trading engine on **OVH Essential (2 vCores / 4 GB)** or **GPU**, 1–15 assets on 5m–1h bars |
| **`Kronos-small`** (24.7M) | **`~3.0–3.4×` faster** on 1 vCPU than `base` (`441–779 ms`) with **`~2.1–2.3×` smaller** cgroup RAM (`258–365 MiB`); same `512` context & `Tokenizer-base` | Lower capacity than `base` on nuanced regimes | **Best CPU speed/capacity balance** on **OVH Value (1 vCore / 2 GB)** or multi-ticker 1m scanning |
| **`Kronos-mini`** (4.1M) | Sub-second even on 1 vCPU (`142–364 ms`), tiny footprint (`157–236 MiB`), and **`max_context=2048`** (`4×` longer lookback) | Smallest parameter count; uses `Tokenizer-2k` (`group_size=5`) | Ultra-high-frequency multi-asset screening, sub-1s 1-vCPU bots, or **long-horizon (`1024–2048` bars)** regime context |

## 7. Reproducibility

Requires a Python 3.10+ virtual environment with PyTorch (CUDA build for GPU runs) and the upstream Kronos reference (`torch`, `numpy`, `pandas`, `einops`, `huggingface_hub`, `safetensors`, `tqdm`):

```bash
# 1. Build kronos-rs with CUDA + Hugging Face Hub download support
cargo build --release --features "cuda,hf-hub"

# 2. Clone the official Kronos reference & create a Python venv
git clone https://github.com/shiyu-coder/Kronos scripts/Kronos_ref
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy pandas einops huggingface_hub safetensors tqdm

# 3. Run the multi-model comparison suite
python scripts/benchmark_compare.py \
  --compare-models \
  --models-json benchmarks/models_comparison.json \
  --models-md BENCHMARKS_MODELS.md
```
