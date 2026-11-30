# Kronos Model Comparison: `Kronos-base` vs `Kronos-small` vs `Kronos-mini`

Generated: `2026-11-30T09:36:33.958709+00:00` | Commit: `a4ec0e2`

Head-to-head benchmark of all three official public Kronos checkpoints (`NeoQuasar`) running through `kronos-rs` (`--features "cuda,hf-hub"`) and the official PyTorch reference (`scripts/Kronos_ref`), following the same MLPerf Inference / Power & cgroup v2 methodology documented in [BENCHMARKS.md](BENCHMARKS.md).

## 1. Model Specifications & Footprint (`F32`, `lb=400, pred_len=24`)

| Model | Tokenizer | Params | Arch (`L / D / H`) | `max_context` | Disk (Tok+Model) | GPU VRAM Δ (`s=1`) | VPS 1-vCPU Steady RSS (`s=1`) | VPS 1-vCPU Cgroup Peak (`s=1`) |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| **Kronos-base** | `Kronos-Tokenizer-base` | 102.3M | 12L / 832d / 16H | `512` | 405.4 MiB | 660.6 MiB | 644.3 MiB | **600.8 MiB** |
| **Kronos-small** | `Kronos-Tokenizer-base` | 24.7M | 8L / 512d / 8H | `512` | 109.5 MiB | 308.9 MiB | 314.9 MiB | **258.0 MiB** |
| **Kronos-mini** | `Kronos-Tokenizer-2k` | 4.1M | 4L / 256d / 4H | `2048` | 30.8 MiB | 180.6 MiB | 219.4 MiB | **157.3 MiB** |

## 2. GPU Performance, Energy & Parity (RTX 4060 Laptop GPU, `F32`, `lb=400, p=24`)

| Model | Scenario | Rust p50 (ms) | PyTorch p50 (ms) | Rust Tok/s | PyTorch Tok/s | Speedup | Rust / Py VRAM Δ | Rust / Py Energy (J) | Rust Tok/J | Parity (`max_rel_diff`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| **Kronos-base** | Greedy (`s=1`) | **98.67** | 418.37 | **486.4** | 114.7 | **4.24x** | 661 / 583 MiB | **6.29** / 47.24 J | 7.6 | `1.93e-06` |
| **Kronos-base** | Stoch (`s=5`) | **148.82** | 1745.49 | **1612.7** | 137.5 | **11.73x** | 821 / 731 MiB | **9.45** / 197.50 J | 25.4 | stochastic |
| **Kronos-small** | Greedy (`s=1`) | **46.74** | 171.96 | **1026.9** | 279.1 | **3.68x** | 309 / 269 MiB | **1.77** / 12.97 J | 27.1 | `1.09e-06` |
| **Kronos-small** | Stoch (`s=5`) | **82.41** | 498.74 | **2912.2** | 481.2 | **6.05x** | 373 / 356 MiB | **3.51** / 56.99 J | 68.3 | stochastic |
| **Kronos-mini** | Greedy (`s=1`) | **26.87** | 114.61 | **1786.2** | 418.8 | **4.27x** | 181 / 179 MiB | **0.66** / 4.22 J | 72.8 | `1.11e-06` |
| **Kronos-mini** | Stoch (`s=5`) | **44.18** | 119.10 | **5432.3** | 2015.1 | **2.70x** | 213 / 233 MiB | **1.26** / 10.39 J | 190.4 | stochastic |

## 3. Low-Resource VPS Performance (`F32`, `lb=400, p=24`)

### 3.1 1 vCPU / 1536 MiB / 0 Swap (`taskset -c 0`, `RAYON_NUM_THREADS=1`)

| Model | Scenario | Rust p50 (ms) | PyTorch p50 (ms) | Rust Tok/s | Speedup | Rust Steady / Peak RSS | Rust Cgroup Peak | RAM Drift | Parity |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **Kronos-base** | Greedy (`s=1`) | **1531.8** | 19595.1 | **31.3** | **12.79x** | 644 / 980 MiB | **600.8 MiB** | +0.00 MiB | `2.16e-06` |
| **Kronos-base** | Stoch (`s=5`) | **2902.8** | 104559.7 | **82.7** | **36.02x** | 797 / 979 MiB | **740.6 MiB** | +6.73 MiB | stochastic |
| **Kronos-small** | Greedy (`s=1`) | **438.3** | 5305.2 | **109.5** | **12.11x** | 315 / 383 MiB | **258.0 MiB** | +0.00 MiB | `2.03e-06` |
| **Kronos-small** | Stoch (`s=5`) | **640.0** | 25690.5 | **375.0** | **40.14x** | 381 / 398 MiB | **326.5 MiB** | +4.14 MiB | stochastic |
| **Kronos-mini** | Greedy (`s=1`) | **139.8** | 1081.8 | **343.2** | **7.74x** | 219 / 229 MiB | **157.3 MiB** | +0.00 MiB | `2.37e-06` |
| **Kronos-mini** | Stoch (`s=5`) | **247.9** | 5108.2 | **968.2** | **20.61x** | 241 / 256 MiB | **184.6 MiB** | +0.00 MiB | stochastic |

### 3.2 2 vCores — OVH Essential Sweet Spot (`taskset -c 0,2`, `RAYON_NUM_THREADS=2`, `kronos-rs`)

| Model | `s=1` p50 (ms) | `s=1` Tok/s | `s=5` p50 (ms) | `s=5` Tok/s | Steady / Peak RSS (`s=5`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **Kronos-base** | **1450.2** | 33.1 | **1686.3** | 142.3 | 796 / 980 MiB |
| **Kronos-small** | **425.7** | 112.7 | **537.6** | 446.4 | 387 / 398 MiB |
| **Kronos-mini** | **181.5** | 264.5 | **290.9** | 824.9 | 242 / 257 MiB |

## 4. Long-Context Showcase (`Kronos-mini`, `lb=1024, max_context=2048, pred_len=24, s=1, F32`)

| Device | Rust p50 (ms) | PyTorch p50 (ms) | Rust Tok/s | Speedup | Rust Memory Footprint | Parity (`max_rel_diff`) |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| GPU (CUDA) | **47.71** | 135.71 | **1006.2** | **2.84x** | VRAM Δ `244.6 MiB` | `2.73e-06` |
| VPS 1 vCPU (`1536M`, 0 swap) | **680.1** | 3535.4 | **70.6** | **5.20x** | Cgroup Peak `236.1 MiB` / Steady `259.4 MiB` | `2.20e-06` |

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
