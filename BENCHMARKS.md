# Kronos Inference Benchmark: `kronos-rs` vs PyTorch Reference

Generated: `2026-11-30T09:19:10.558431+00:00` | Commit: `a4ec0e2`

> Looking for `Kronos-base` vs `Kronos-small` vs `Kronos-mini`? See [BENCHMARKS_MODELS.md](BENCHMARKS_MODELS.md).

## 1. Environment & Methodology

### Hardware & Software Stack
- **CPU**: `13th Gen Intel(R) Core(TM) i9-13900HX` (`32` logical threads)
- **RAM**: `15.61 GiB`
- **GPU**: `NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 621.14`
- **OS / Kernel**: `Linux 6.18.58.1-microsoft-standard-WSL2`
- **Python / PyTorch**: `Python 3.10.16`, `PyTorch 2.7.1+cu126` (CUDA `12.6`, `torch.get_num_threads()=16`)
- **Rust**: `rustc 1.100.1 (20ddd0171 2026-11-25)` (`candle-core` + CUDA, `--release`)
- **Model**: Kronos base (`d_model=832`, `n_layers=12`, `n_heads=16`, `s1_bits=10`, `s2_bits=10`)

### Standards & Accounting Conventions (MLPerf Inference / MLPerf Power)
- **Process Isolation**: Every engine & scenario runs in its own isolated subprocess (`--worker-config` for PyTorch, `--serve-jsonl` / `--batch-dir` / one-shot CLI for `kronos-rs`) with a 1.0s GPU cooldown between runs.
- **Warmup & Measurement Window**: Explicit warmup iterations execute before timing and before starting `/proc` & NVML monitors. Warm loops run at least `min_runs` iterations and at least `min_duration_s` seconds (up to 25 runs).
- **Latency & Throughput**: Reported as `p50` (median), `p95`, and `mean ± std` in milliseconds (using `torch.cuda.synchronize()` for PyTorch GPU and internal `elapsed_ms` synchronized on device for Rust). **Token definition**: Kronos emits **2 hierarchical BSQ tokens per predicted candle** (`s1` coarse + `s2` fine), so `tokens = 2 × batch_size × sample_count × pred_len` and `tok/s = tokens / (p50_ms / 1000)`.
- **Memory & Utilization**: `Peak RAM` is `VmHWM` from `/proc/<pid>/status` (`ru_maxrss` via `wait4` for one-shot). `Peak VRAM Δ` is `peak_vram_used - idle_vram_baseline` polled at ~25 Hz via NVML (`libnvidia-ml.so.1`), avoiding WSL2 `compute-apps` `[N/A]` limits. CPU utilization is exact `(Δutime + Δstime) / wall_time` (`100%` = 1 logical core; system-wide `%` also stored in `benchmarks/results.json`).
- **Power & Energy**: Mean and peak GPU board power (`W`) are sampled via NVML during the active window. `Energy/forecast (J) = P_mean × (mean_ms / 1000)`, and `tok/J = tokens_per_inf / Energy_per_inf`.
- **Architectural Note**: The official PyTorch reference (`scripts/Kronos_ref`) recomputes the full context window at every autoregressive step (no KV cache). `kronos-rs` implements pre-allocated `LayerKvCache`, fused QKV/SwiGLU weights, RoPE cache, and precomputed `TimeEmbedding`, plus `--exact-sliding-window` when exact parity beyond `max_context=512` is required.

## 2. GPU Performance & Throughput (CUDA)

| Scenario | Engine | p50 (ms) | p95 (ms) | Mean ± Std (ms) | Candles/s | Tok/s | Speedup | Max Rel Diff |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F32 Greedy (lb=400, p=24, s=1) | kronos-rs | **120.34** | 162.36 | 125.04 ± 20.76 | 199.4 | **398.9** | **3.57x** | `1.93e-06` |
| F32 Greedy (lb=400, p=24, s=1) | PyTorch ref | 429.90 | 433.84 | 428.52 ± 4.75 | 55.8 | 111.7 | 1.00x | ref |
| F32 Stoch (lb=400, p=24, s=5) | kronos-rs | **162.47** | 170.81 | 164.13 ± 5.26 | 738.6 | **1477.2** | **11.33x** | stochastic |
| F32 Stoch (lb=400, p=24, s=5) | PyTorch ref | 1841.47 | 1862.54 | 1837.64 ± 24.81 | 65.2 | 130.3 | 1.00x | ref |
| F32 Greedy (lb=400, p=96, s=1) | kronos-rs | **433.12** | 495.67 | 431.29 ± 45.51 | 221.7 | **443.3** | **4.40x** | `2.31e-06` |
| F32 Greedy (lb=400, p=96, s=1) | PyTorch ref | 1907.12 | 1923.52 | 1908.04 ± 13.09 | 50.3 | 100.7 | 1.00x | ref |
| F32 Sliding (lb=512, p=48, s=1) | kronos-rs (rolling KV) | **240.83** | 291.46 | 240.32 ± 35.23 | 199.3 | **398.6** | **4.19x** | `4.66e-01` |
| F32 Sliding (lb=512, p=48, s=1) | kronos-rs (exact window) | **1429.75** | 1434.24 | 1425.75 ± 10.47 | 33.6 | **67.1** | **0.71x** | `1.02e-06` |
| F32 Sliding (lb=512, p=48, s=1) | PyTorch ref | 1008.48 | 1013.66 | 1003.64 ± 11.87 | 47.6 | 95.2 | 1.00x | ref |
| F32 Batch 4x5 (lb=400, p=24) | kronos-rs (--batch-dir) | **338.45** | 338.45 | 338.45 ± 0.00 | 1418.2 | **2836.4** | **24.69x** | batch |
| F32 Batch 4x5 (lb=400, p=24) | PyTorch ref | 8357.33 | 8392.02 | 8343.38 ± 54.60 | 57.4 | 114.9 | 1.00x | ref |
| BF16 Stoch (lb=400, p=24, s=5) | kronos-rs | **116.57** | 144.08 | 121.59 ± 11.56 | 1029.4 | **2058.8** | **5.65x** | stochastic |
| BF16 Stoch (lb=400, p=24, s=5) | PyTorch ref | 658.62 | 663.95 | 657.49 ± 6.22 | 182.2 | 364.4 | 1.00x | ref |

> **Batch note (`gpu_f32_batch_4x5`)**: `kronos-rs` runs 5 consecutive batches of 4 series via `--batch-dir` (including CSV write I/O inside the timed loop); PyTorch runs `predict_batch` warm in memory.

## 3. GPU Resource Footprint, Utilization & Energy

| Scenario | Engine | Peak RAM (MiB) | Peak VRAM Δ (MiB) | GPU Util Mean/Peak (%) | Power Mean/Peak (W) | Energy (J/inf) | Tok/J | CPU Util (cores %) |
| :--- | :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: |
| F32 Greedy (lb=400, p=24, s=1) | kronos-rs | 797.7 | 660.6 | 74% / 83% | 57.6 / 65.9 | 7.21 | **6.7** | 77.4% |
| F32 Greedy (lb=400, p=24, s=1) | PyTorch ref | 1271.6 | 582.6 (alloc 445) | 96% / 98% | 112.8 / 115.1 | 48.34 | 1.0 | 99.7% |
| F32 Stoch (lb=400, p=24, s=5) | kronos-rs | 798.1 | 820.6 | 76% / 80% | 60.3 / 66.6 | 9.90 | **24.2** | 95.8% |
| F32 Stoch (lb=400, p=24, s=5) | PyTorch ref | 1271.2 | 730.6 (alloc 529) | 99% / 100% | 102.4 / 111.2 | 188.23 | 1.3 | 99.8% |
| F32 Greedy (lb=400, p=96, s=1) | kronos-rs | 798.2 | 660.6 | 67% / 87% | 53.1 / 57.0 | 22.91 | **8.4** | 79.5% |
| F32 Greedy (lb=400, p=96, s=1) | PyTorch ref | 1271.7 | 584.6 (alloc 448) | 96% / 98% | 99.5 / 104.5 | 189.89 | 1.0 | 99.8% |
| F32 Sliding (lb=512, p=48, s=1) | kronos-rs (rolling KV) | 798.0 | 692.6 | 72% / 88% | 55.3 / 61.4 | 13.30 | **7.2** | 80.4% |
| F32 Sliding (lb=512, p=48, s=1) | kronos-rs (exact window) | 798.0 | 660.6 | 100% / 100% | 99.9 / 104.0 | 142.42 | **0.7** | 99.6% |
| F32 Sliding (lb=512, p=48, s=1) | PyTorch ref | 1272.2 | 582.6 (alloc 449) | 98% / 99% | 103.3 / 109.3 | 103.68 | 0.9 | 99.9% |
| F32 Batch 4x5 (lb=400, p=24) | kronos-rs (--batch-dir) | 798.4 | 1588.6 | 60% / 92% | 53.9 / 82.3 | 18.26 | **52.6** | 91.7% |
| F32 Batch 4x5 (lb=400, p=24) | PyTorch ref | 1271.8 | 1688.8 (alloc 848) | 100% / 100% | 91.4 / 96.3 | 762.25 | 1.3 | 100.0% |
| BF16 Stoch (lb=400, p=24, s=5) | kronos-rs | 798.2 | 506.6 | 67% / 75% | 45.0 / 49.8 | 5.47 | **43.9** | 96.0% |
| BF16 Stoch (lb=400, p=24, s=5) | PyTorch ref | 1455.8 | 444.6 (alloc 278) | 98% / 99% | 88.0 / 90.0 | 57.89 | 4.2 | 99.7% |

## 4. CPU Performance, Throughput & Resource Footprint

| Scenario | Engine | p50 (ms) | p95 (ms) | Candles/s | Tok/s | Speedup | Peak RAM (MiB) | CPU Util (cores %) | CPU Time/inf (ms) | Max Rel Diff |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F32 Greedy (lb=400, p=24, s=1) | kronos-rs | **1133.39** | 1142.07 | 21.18 | **42.35** | **4.98x** | 979.3 | 215.8% | 2456.7 | `2.64e-06` |
| F32 Greedy (lb=400, p=24, s=1) | PyTorch ref | 5649.13 | 5706.43 | 4.25 | 8.50 | 1.00x | 1272.3 | 1599.9% | 90723.3 | ref |
| F32 Stoch (lb=400, p=24, s=5) | kronos-rs | **1939.94** | 1954.35 | 61.86 | **123.72** | **13.44x** | 979.2 | 224.7% | 4365.0 | stochastic |
| F32 Stoch (lb=400, p=24, s=5) | PyTorch ref | 26066.64 | 26704.62 | 4.60 | 9.21 | 1.00x | 1271.7 | 1598.9% | 416790.0 | ref |
| F32 Greedy (lb=400, p=96, s=1) | kronos-rs | **3091.67** | 3223.08 | 31.05 | **62.10** | **9.31x** | 979.3 | 145.6% | 4505.0 | `3.11e-06` |
| F32 Greedy (lb=400, p=96, s=1) | PyTorch ref | 28780.87 | 29158.00 | 3.34 | 6.67 | 1.00x | 1271.9 | 1598.2% | 460000.0 | ref |

## 5. Low-Resource VPS Simulation (1 vCPU, 1.5 GiB / 2 GiB RAM, 0 Swap)

- **Sandbox**: `systemd-run --user --scope` enforcing `CPUQuota=100%`, `taskset -c 0` (1 logical thread), `MemorySwapMax=0` (zero swap), and single-thread env (`RAYON_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`).
- **Memory Budget**: `MemoryMax=1536M` models a **2 GiB RAM VPS** leaving `512 MiB` headroom for Linux OS + systemd + trading bot orchestration. If an engine hits OOM at `1536M`, it is marked `OOM @ 1536M` and re-tested at `2G` (`2048M`).

### 5.1 Always-On Daemon (`--serve-jsonl` vs PyTorch Warm)

| Scenario | Engine | Limit / Status | p50 (ms) | p95 (ms) | Candles/s | Tok/s | Speedup | Peak RSS (MiB) | Steady RSS (MiB) | RssAnon Peak (MiB) | Cgroup Peak (MiB) | RAM Drift | Max Rel Diff |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F32 Greedy Daemon (lb=400, p=24, s=1) | kronos-rs (F32) | 1536M OK | **1637.4** | 1673.7 | 14.66 | **29.31** | **14.80x** | 979.5 | 640.0 | 598.8 | 600.8 | +0.00 MiB | `2.16e-06` |
| F32 Greedy Daemon (lb=400, p=24, s=1) | PyTorch ref (F32) | 1536M OK | **24227.2** | 24625.9 | 0.99 | **1.98** | 1.00x | 1274.0 | 931.8 | 718.2 | 722.9 | +2.19 MiB | ref |
| BF16 Ultra-Low-RAM Daemon (lb=400, p=24, s=1) | kronos-rs (BF16) | 1536M OK | **2309.3** | 2526.5 | 10.39 | **20.79** | **10.49x** | 788.4 | 435.8 | 376.8 | 378.3 | +0.00 MiB | `3.77e-01` |
| F32 Stoch Quantile Daemon (lb=400, p=24, s=5) | kronos-rs (F32) | 1536M OK | **2552.0** | 2832.3 | 47.02 | **94.04** | **40.18x** | 979.2 | 797.2 | 738.4 | 740.6 | +6.73 MiB | stochastic |
| F32 Stoch Quantile Daemon (lb=400, p=24, s=5) | PyTorch ref (F32) | 1536M OK | **102542.8** | 104885.9 | 1.17 | **2.34** | 1.00x | 1273.7 | 1030.8 | 864.1 | 867.8 | -54.21 MiB | ref |

### 5.2 One-Shot Cron Bot (`lb=400, pred_len=24, s=1, F32`)

| Engine | Limit / Status | Median Wall (ms) | Min–Max Wall (ms) | Peak RSS (MiB) | Cgroup Peak (MiB) | CPU Time (s) | Tok/s (e2e) |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: |
| kronos-rs | 1536M OK | **2077.9** | 1932.2–2125.4 | 979.2 | 606.0 | 2.074 | 23.10 |
| PyTorch ref | 1536M OK | **23168.3** | 21929.8–24224.2 | 1251.4 | 709.0 | 23.149 | 2.07 |

> **Trading-bot takeaways**: On 1 vCPU, `kronos-rs` fits comfortably inside `1536M` (0 swap) with ~700–1150 MiB of free cgroup headroom and `0.00 MiB` steady-state RAM drift. Note that `taskset -c 0` uses one core of an `i9-13900HX`; on a shared cloud VPS vCPU (EPYC/Xeon), expect ~1.3–2.0× longer inference (`~2.5–5.5 s`), which still gives <2% duty cycle on 5m–1h trading bars. Also note that `RAYON_NUM_THREADS=1` outperforms unrestricted 32-thread CPU inference on this hybrid CPU (`1.84s` vs `2.57s`) by avoiding P+E core thread-pool overhead.

### 5.3 Multi-vCore Thread Scaling & OVH VPS Tier Mapping (`kronos-rs`, F32, `lb=400, p=24`)

| vCores / OVH Tier | `RAYON_NUM_THREADS` | `s=1` p50 (ms) | `s=1` Tok/s | `s=5` p50 (ms) | `s=5` Tok/s | Peak / Steady RSS (MiB) | Scaling vs 1 vCore (`s=1` / `s=5`) |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| OVH Value (1 vCore, 2-4 GB) | `1` | **1475.1** | 32.5 | **2239.5** | 107.2 | 979 / 796 | 1.00x / 1.00x |
| OVH Essential (2 vCores, 4-8 GB) | `2` | **1107.8** | 43.3 | **1538.1** | 156.0 | 979 / 801 | 1.33x / 1.46x |
| OVH Comfort (4 vCores, 4-16 GB) | `4` | **1078.2** | 44.5 | **1718.2** | 139.7 | 979 / 803 | 1.37x / 1.30x |
| OVH Elite (8 vCores, 8-32 GB) | `8` | **1178.7** | 40.7 | **2521.3** | 95.2 | 979 / 805 | 1.25x / 0.89x |

> **Scaling note**: `RAYON_NUM_THREADS=2` is the single-worker sweet spot. Beyond 2 threads, Rayon pool synchronization on small single-series matmuls slows down a single worker; on 4–8 vCore VPS tiers (`Comfort` / `Elite`), scale horizontally by running multiple `1`- or `2`-thread `--serve-jsonl` workers in parallel (which share read-only `mmap` model weights in kernel page cache).

## 6. Cold Start / One-Shot CLI Footprint (`lb=400, pred_len=24, s=1, F32`)

| Device | Engine | Median Wall (ms) | Min–Max Wall (ms) | Peak RSS (MiB) | Peak VRAM Δ (MiB) | CPU Time (s) | CPU Util (cores %) | Power Mean/Peak (W) | Energy (J) |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: |
| GPU (CUDA) | kronos-rs | **541.6** | 497.5–674.6 | 798.3 | 660.6 | 0.389 | 71.8% | 23.3 / 26.9 | 12.63 |
| GPU (CUDA) | PyTorch ref | **3433.0** | 3284.7–3438.6 | 1250.0 | 582.6 | 7.133 | 207.8% | 20.5 / 60.9 | 70.48 |
| CPU | kronos-rs | **1404.6** | 1360.7–1615.3 | 979.3 | — | 2.791 | 198.7% | — | — |
| CPU | PyTorch ref | **8956.8** | 8740.0–9179.9 | 1249.8 | — | 108.949 | 1216.4% | — | — |

## 7. Reproducibility

Requires a Python 3.10+ virtual environment with PyTorch (CUDA build for GPU runs) and the upstream Kronos reference (`torch`, `numpy`, `pandas`, `einops`, `huggingface_hub`, `safetensors`, `tqdm`):

```bash
# 1. Build kronos-rs (with CUDA for GPU benchmarks)
cargo build --release --features cuda

# 2. Clone the official Kronos reference & create a Python venv
git clone https://github.com/shiyu-coder/Kronos scripts/Kronos_ref
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy pandas einops huggingface_hub safetensors tqdm

# 3. Run the benchmark suite
python scripts/benchmark_compare.py \
  --output-json benchmarks/results.json \
  --output-md BENCHMARKS.md
```
