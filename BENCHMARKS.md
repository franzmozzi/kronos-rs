# Kronos Inference Benchmark: `kronos-rs` vs PyTorch Reference

Generated: `2026-11-28T01:29:14.519984+00:00` | Commit: `dd83419`

> Looking for `Kronos-base` vs `Kronos-small` vs `Kronos-mini`? See [BENCHMARKS_MODELS.md](BENCHMARKS_MODELS.md).

## 1. Environment & Methodology

### Hardware & Software Stack
- **CPU**: `13th Gen Intel(R) Core(TM) i9-13900HX` (`32` logical threads)
- **RAM**: `15.61 GiB`
- **GPU**: `NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 621.14`
- **OS / Kernel**: `Linux 6.18.58.1-microsoft-standard-WSL2`
- **Python / PyTorch**: `Python 3.10.16`, `PyTorch 2.7.1+cu126` (CUDA `12.6`, `torch.get_num_threads()=16`)
- **Rust**: `rustc 1.100.0 (0ef1bc386 2026-11-09)` (`candle-core` + CUDA, `--release`)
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
| F32 Greedy (lb=400, p=24, s=1) | kronos-rs | **100.39** | 111.22 | 102.76 ± 9.08 | 239.1 | **478.1** | **4.17x** | `9.69e-07` |
| F32 Greedy (lb=400, p=24, s=1) | PyTorch ref | 418.88 | 420.88 | 418.95 ± 1.68 | 57.3 | 114.6 | 1.00x | ref |
| F32 Stoch (lb=400, p=24, s=5) | kronos-rs | **153.80** | 164.77 | 156.43 ± 5.18 | 780.2 | **1560.5** | **11.60x** | stochastic |
| F32 Stoch (lb=400, p=24, s=5) | PyTorch ref | 1784.05 | 1814.69 | 1782.55 ± 29.87 | 67.3 | 134.5 | 1.00x | ref |
| F32 Greedy (lb=400, p=96, s=1) | kronos-rs | **336.29** | 438.15 | 358.52 ± 46.78 | 285.5 | **570.9** | **5.59x** | `1.70e-06` |
| F32 Greedy (lb=400, p=96, s=1) | PyTorch ref | 1880.25 | 1902.04 | 1878.65 ± 23.11 | 51.1 | 102.1 | 1.00x | ref |
| F32 Sliding (lb=512, p=48, s=1) | kronos-rs (rolling KV) | **196.58** | 220.41 | 198.39 ± 10.05 | 244.2 | **488.4** | **5.10x** | `4.66e-01` |
| F32 Sliding (lb=512, p=48, s=1) | kronos-rs (exact window) | **1423.75** | 1439.24 | 1422.86 ± 13.61 | 33.7 | **67.4** | **0.70x** | `7.77e-07` |
| F32 Sliding (lb=512, p=48, s=1) | PyTorch ref | 1002.09 | 1022.46 | 1004.30 ± 13.67 | 47.9 | 95.8 | 1.00x | ref |
| F32 Batch 4x5 (lb=400, p=24) | kronos-rs (--batch-dir) | **343.99** | 343.99 | 343.99 ± 0.00 | 1395.4 | **2790.8** | **24.23x** | batch |
| F32 Batch 4x5 (lb=400, p=24) | PyTorch ref | 8335.15 | 8365.60 | 8326.11 ± 41.06 | 57.6 | 115.2 | 1.00x | ref |
| BF16 Stoch (lb=400, p=24, s=5) | kronos-rs | **130.62** | 149.90 | 132.80 ± 8.48 | 918.7 | **1837.4** | **5.08x** | stochastic |
| BF16 Stoch (lb=400, p=24, s=5) | PyTorch ref | 663.27 | 667.57 | 661.83 ± 6.66 | 180.9 | 361.9 | 1.00x | ref |

> **Batch note (`gpu_f32_batch_4x5`)**: `kronos-rs` runs 5 consecutive batches of 4 series via `--batch-dir` (including CSV write I/O inside the timed loop); PyTorch runs `predict_batch` warm in memory.

## 3. GPU Resource Footprint, Utilization & Energy

| Scenario | Engine | Peak RAM (MiB) | Peak VRAM Δ (MiB) | GPU Util Mean/Peak (%) | Power Mean/Peak (W) | Energy (J/inf) | Tok/J | CPU Util (cores %) |
| :--- | :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: |
| F32 Greedy (lb=400, p=24, s=1) | kronos-rs | 795.1 | 660.6 | 85% / 90% | 60.8 / 70.5 | 6.24 | **7.7** | 91.5% |
| F32 Greedy (lb=400, p=24, s=1) | PyTorch ref | 1269.4 | 582.6 (alloc 445) | 95% / 97% | 112.8 / 115.4 | 47.27 | 1.0 | 99.7% |
| F32 Stoch (lb=400, p=24, s=5) | kronos-rs | 795.3 | 820.6 | 81% / 84% | 63.6 / 70.3 | 9.95 | **24.1** | 94.2% |
| F32 Stoch (lb=400, p=24, s=5) | PyTorch ref | 1269.7 | 730.6 (alloc 529) | 100% / 100% | 109.0 / 114.9 | 194.24 | 1.2 | 100.0% |
| F32 Greedy (lb=400, p=96, s=1) | kronos-rs | 795.8 | 660.6 | 84% / 94% | 59.9 / 64.8 | 21.48 | **8.9** | 86.4% |
| F32 Greedy (lb=400, p=96, s=1) | PyTorch ref | 1269.8 | 584.6 (alloc 448) | 97% / 98% | 102.3 / 108.0 | 192.17 | 1.0 | 99.9% |
| F32 Sliding (lb=512, p=48, s=1) | kronos-rs (rolling KV) | 795.7 | 692.6 | 84% / 90% | 62.3 / 67.8 | 12.36 | **7.8** | 82.6% |
| F32 Sliding (lb=512, p=48, s=1) | kronos-rs (exact window) | 795.0 | 660.6 | 100% / 100% | 99.5 / 104.0 | 141.52 | **0.7** | 99.6% |
| F32 Sliding (lb=512, p=48, s=1) | PyTorch ref | 1269.2 | 582.6 (alloc 449) | 98% / 99% | 102.6 / 109.4 | 103.02 | 0.9 | 99.7% |
| F32 Batch 4x5 (lb=400, p=24) | kronos-rs (--batch-dir) | 794.9 | 1844.6 | 58% / 93% | 51.1 / 84.7 | 17.59 | **54.6** | 87.3% |
| F32 Batch 4x5 (lb=400, p=24) | PyTorch ref | 1269.7 | 1680.6 (alloc 848) | 100% / 100% | 90.1 / 96.1 | 750.35 | 1.3 | 99.9% |
| BF16 Stoch (lb=400, p=24, s=5) | kronos-rs | 795.6 | 570.6 | 64% / 70% | 45.2 / 49.6 | 6.00 | **40.0** | 95.9% |
| BF16 Stoch (lb=400, p=24, s=5) | PyTorch ref | 1453.3 | 444.6 (alloc 278) | 98% / 99% | 87.3 / 90.0 | 57.77 | 4.2 | 99.6% |

## 4. CPU Performance, Throughput & Resource Footprint

| Scenario | Engine | p50 (ms) | p95 (ms) | Candles/s | Tok/s | Speedup | Peak RAM (MiB) | CPU Util (cores %) | CPU Time/inf (ms) | Max Rel Diff |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F32 Greedy (lb=400, p=24, s=1) | kronos-rs | **2570.06** | 2650.53 | 9.34 | **18.68** | **2.47x** | 977.8 | 425.6% | 11063.3 | `2.61e-06` |
| F32 Greedy (lb=400, p=24, s=1) | PyTorch ref | 6358.78 | 6360.90 | 3.77 | 7.55 | 1.00x | 1269.4 | 1599.9% | 101026.7 | ref |
| F32 Stoch (lb=400, p=24, s=5) | kronos-rs | **6452.06** | 6477.88 | 18.60 | **37.20** | **4.26x** | 977.9 | 525.1% | 33895.0 | stochastic |
| F32 Stoch (lb=400, p=24, s=5) | PyTorch ref | 27490.16 | 27564.33 | 4.37 | 8.73 | 1.00x | 1270.4 | 1599.6% | 439750.0 | ref |
| F32 Greedy (lb=400, p=96, s=1) | kronos-rs | **6188.84** | 6228.92 | 15.51 | **31.02** | **4.09x** | 977.6 | 266.6% | 16510.0 | `3.11e-06` |
| F32 Greedy (lb=400, p=96, s=1) | PyTorch ref | 25301.69 | 25302.24 | 3.79 | 7.59 | 1.00x | 1270.3 | 1599.9% | 404820.0 | ref |

## 5. Low-Resource VPS Simulation (1 vCPU, 1.5 GiB / 2 GiB RAM, 0 Swap)

- **Sandbox**: `systemd-run --user --scope` enforcing `CPUQuota=100%`, `taskset -c 0` (1 logical thread), `MemorySwapMax=0` (zero swap), and single-thread env (`RAYON_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)`).
- **Memory Budget**: `MemoryMax=1536M` models a **2 GiB RAM VPS** leaving `512 MiB` headroom for Linux OS + systemd + trading bot orchestration. If an engine hits OOM at `1536M`, it is marked `OOM @ 1536M` and re-tested at `2G` (`2048M`).

### 5.1 Always-On Daemon (`--serve-jsonl` vs PyTorch Warm)

| Scenario | Engine | Limit / Status | p50 (ms) | p95 (ms) | Candles/s | Tok/s | Speedup | Peak RSS (MiB) | Steady RSS (MiB) | RssAnon Peak (MiB) | Cgroup Peak (MiB) | RAM Drift | Max Rel Diff |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F32 Greedy Daemon (lb=400, p=24, s=1) | kronos-rs (F32) | 1536M OK | **1507.0** | 1530.9 | 15.93 | **31.85** | **13.22x** | 976.2 | 633.8 | 594.8 | 855.2 | +0.00 MiB | `2.25e-06` |
| F32 Greedy Daemon (lb=400, p=24, s=1) | PyTorch ref (F32) | 1536M OK | **19915.1** | 20121.6 | 1.21 | **2.41** | 1.00x | 1271.1 | 928.8 | 716.6 | 1188.1 | -6.06 MiB | ref |
| BF16 Ultra-Low-RAM Daemon (lb=400, p=24, s=1) | kronos-rs (BF16) | 1536M OK | **2148.8** | 2265.9 | 11.17 | **22.34** | **9.27x** | 785.8 | 431.2 | 376.1 | 377.6 | +0.00 MiB | `3.77e-01` |
| F32 Stoch Quantile Daemon (lb=400, p=24, s=5) | kronos-rs (F32) | 1536M OK | **2359.5** | 2474.5 | 50.86 | **101.72** | **40.88x** | 976.3 | 791.4 | 772.7 | 781.1 | +6.73 MiB | stochastic |
| F32 Stoch Quantile Daemon (lb=400, p=24, s=5) | PyTorch ref (F32) | 1536M OK | **96461.9** | 96474.4 | 1.24 | **2.49** | 1.00x | 1271.5 | 1038.8 | 876.8 | 886.6 | +30.33 MiB | ref |

### 5.2 One-Shot Cron Bot (`lb=400, pred_len=24, s=1, F32`)

| Engine | Limit / Status | Median Wall (ms) | Min–Max Wall (ms) | Peak RSS (MiB) | Cgroup Peak (MiB) | CPU Time (s) | Tok/s (e2e) |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: |
| kronos-rs | 1536M OK | **1753.8** | 1730.8–1805.9 | 976.4 | 605.7 | 1.726 | 27.37 |
| PyTorch ref | 1536M OK | **21245.6** | 21040.7–21552.8 | 1251.5 | 709.7 | 21.231 | 2.26 |

> **Trading-bot takeaways**: On 1 vCPU, `kronos-rs` fits comfortably inside `1536M` (0 swap) with ~700–1150 MiB of free cgroup headroom and `0.00 MiB` steady-state RAM drift. Note that `taskset -c 0` uses one core of an `i9-13900HX`; on a shared cloud VPS vCPU (EPYC/Xeon), expect ~1.3–2.0× longer inference (`~2.5–5.5 s`), which still gives <2% duty cycle on 5m–1h trading bars. Also note that `RAYON_NUM_THREADS=1` outperforms unrestricted 32-thread CPU inference on this hybrid CPU (`1.84s` vs `2.57s`) by avoiding P+E core thread-pool overhead.

### 5.3 Multi-vCore Thread Scaling & OVH VPS Tier Mapping (`kronos-rs`, F32, `lb=400, p=24`)

| vCores / OVH Tier | `RAYON_NUM_THREADS` | `s=1` p50 (ms) | `s=1` Tok/s | `s=5` p50 (ms) | `s=5` Tok/s | Peak / Steady RSS (MiB) | Scaling vs 1 vCore (`s=1` / `s=5`) |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| OVH Value (1 vCore, 2-4 GB) | `1` | **1534.5** | 31.3 | **2441.8** | 98.3 | 976 / 791 | 1.00x / 1.00x |
| OVH Essential (2 vCores, 4-8 GB) | `2` | **1198.8** | 40.0 | **1872.8** | 128.2 | 976 / 792 | 1.28x / 1.30x |
| OVH Comfort (4 vCores, 4-16 GB) | `4` | **1103.2** | 43.5 | **1858.6** | 129.1 | 976 / 794 | 1.39x / 1.31x |
| OVH Elite (8 vCores, 8-32 GB) | `8` | **1160.8** | 41.4 | **2725.7** | 88.0 | 977 / 796 | 1.32x / 0.90x |

> **Scaling note**: `RAYON_NUM_THREADS=2` is the single-worker sweet spot. Beyond 2 threads, Rayon pool synchronization on small single-series matmuls slows down a single worker; on 4–8 vCore VPS tiers (`Comfort` / `Elite`), scale horizontally by running multiple `1`- or `2`-thread `--serve-jsonl` workers in parallel (which share read-only `mmap` model weights in kernel page cache).

## 6. Cold Start / One-Shot CLI Footprint (`lb=400, pred_len=24, s=1, F32`)

| Device | Engine | Median Wall (ms) | Min–Max Wall (ms) | Peak RSS (MiB) | Peak VRAM Δ (MiB) | CPU Time (s) | CPU Util (cores %) | Power Mean/Peak (W) | Energy (J) |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: |
| GPU (CUDA) | kronos-rs | **536.6** | 524.0–568.6 | 795.6 | 660.6 | 0.349 | 65.1% | 23.7 / 31.6 | 12.73 |
| GPU (CUDA) | PyTorch ref | **3330.3** | 3323.9–3388.3 | 1250.8 | 582.6 | 7.293 | 219.0% | 22.1 / 60.2 | 73.47 |
| CPU | kronos-rs | **2556.4** | 2513.0–2650.2 | 977.8 | — | 10.173 | 398.0% | — | — |
| CPU | PyTorch ref | **8070.9** | 8045.8–8121.1 | 1250.9 | — | 99.434 | 1232.0% | — | — |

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
