# kronos-rs

Standalone Rust inference engine for the [**Kronos**](https://github.com/shiyu-coder/Kronos) financial time-series foundation model, built on [Candle](https://github.com/huggingface/candle) and validated against the official PyTorch reference implementation.

> [!NOTE]
> **Model URI ([modeluri.org](https://modeluri.org/))**
>
> `kronos-rs` is a reference Rust implementation of [Model URI](https://modeluri.org/), an open standard I initiated for canonical AI model identifiers. Read the working draft and details in [modeluri/spec](https://github.com/modeluri/spec), open an issue if you find a real model that breaks it, and sign the moratorium with a pull request to [SIGNATORIES.md](https://github.com/modeluri/spec/blob/main/SIGNATORIES.md) if you want publishers and tooling to adopt it.

## Design Goal: Scenario Forecasting Engine for Always-On Trading Bots

`kronos-rs` is **not** a trading bot itself — it is a standalone **probabilistic scenario forecasting engine (inference sidecar)** built to support an always-on trading bot. It generates forward OHLCV price/volume trajectories, quantile bands (`--quantiles`), and uncertainty estimates (`--include-std`, `--include-samples`) over `--serve-jsonl` or CLI, while leaving signal rules, risk management, and order execution to the host bot.

It is engineered primarily to run **24/7 on an inexpensive CPU-only Linux VPS** as a single binary with no Python, PyTorch, or CUDA runtime required — while also scaling up to multi-core CPUs and CUDA/Metal GPUs when available.

- **Runs even at a 1 vCPU / 2 GiB RAM floor (0 swap)**: Under kernel-enforced `MemoryMax=1536M` (leaving `512 MiB` for Debian + `systemd` + trading-bot logic), `kronos-rs` peaks at `~601–741 MiB` cgroup memory in `F32` (`~378 MiB` in `BF16`) with `0.00 MiB` steady-state memory drift in `--serve-jsonl` daemon mode, delivering `1.64 s` (`s=1`) and `2.55 s` (`s=5`) vs `24.2 s` / `102.5 s` for PyTorch (**14.8x–40.2x** speedup).
- **2 vCores / 4 GiB RAM is the price/performance sweet spot**: Single-worker CPU scaling peaks at `RAYON_NUM_THREADS=2` (`1.11 s` greedy `s=1`, `1.54 s` quantile `s=5`), or lets you pin `kronos-rs` to 1 thread while keeping a dedicated second vCore free for WebSockets and order execution.
- **Predictable cold starts for cron bots**: `2.08 s` end-to-end (`606 MiB` cgroup peak) vs `23.17 s` for PyTorch.

## Features

- **PyTorch numerical parity**: `< 1e-6` relative error in `F32` greedy mode (`100%` token match on reference tensors), including `--exact-sliding-window` mode for sequences exceeding `max_context`.
- **Fast autoregressive decoding**:
  - Pre-allocated `LayerKvCache` with in-place `slice_set` updates and sliding-window views.
  - Fused `candle_nn::rotary_emb::rope` kernels with shared `RopeCache` and `CausalMaskCache`.
  - Load-time QKV / KV / SwiGLU weight fusion.
  - On-device bipolar lookup tables in `KronosTokenizer`.
  - Precomputed `TimeEmbedding` across the full horizon.
- **Precision & Device Control**: `F32`, `BF16`, and `F16` backbone support (tokenizer kept in `F32` for BSQ normalization precision), explicit `--device auto|cpu|cuda` and `--cuda-device <id>`.
- **Distributional & Production Outputs**:
  - Multi-series parallel batching (`predict_batch` / `predict_batch_detailed` and `--batch-dir`).
  - Streaming CSV reader with UTF-8 BOM stripping and `O(lookback)` ring buffer.
  - Quantiles (`--quantiles 0.1,0.5,0.9`), population standard deviation (`--include-std`), full sample trajectories (`--include-samples`), CSV/JSON output (`--format csv|json`), and optional `--enforce-ohlc` consistency post-processing.
  - Explicit `--future-timestamps` CSV support or median historical interval inference.

## Setup & Build

### Prerequisites

- **Rust toolchain** (`edition = "2024"`, `rustc >= 1.85`):
  ```bash
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  ```
- **Git** (and `pkg-config` + `libssl-dev` on Debian/Ubuntu if enabling `--features hf-hub`)
- **Optional**: NVIDIA CUDA toolkit (`nvcc`) for `--features cuda`, or Apple Xcode Command Line Tools for `--features metal`

### Build Commands

```bash
git clone https://github.com/franzmozzi/kronos-rs.git
cd kronos-rs

# CPU-only release build (minimal static-style binary, local models/ directory)
cargo build --release

# CPU + built-in Hugging Face Hub downloader (--hf-model / --hf-tokenizer)
cargo build --release --features hf-hub

# NVIDIA CUDA release build (local models or + hf-hub)
cargo build --release --features cuda
cargo build --release --features "cuda,hf-hub"

# Apple Silicon Metal release build (macOS, local models or + hf-hub)
cargo build --release --features metal
cargo build --release --features "metal,hf-hub"
```

## Models & Hugging Face Download

Official pretrained Kronos checkpoints and model cards on Hugging Face ([NeoQuasar](https://huggingface.co/NeoQuasar)):

| Model | Model URI (`modeluri.org`) | Tokenizer | Params | `max_context` | Notes |
| :--- | :--- | :--- | :---: | :---: | :--- |
| [`NeoQuasar/Kronos-base`](https://huggingface.co/NeoQuasar/Kronos-base) | `model:neoquasar/timeseries/core-finance-open:1@local` | [`NeoQuasar/Kronos-Tokenizer-base`](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base) | 102.3M | `512` | Best accuracy; used in all main benchmarks below |
| [`NeoQuasar/Kronos-small`](https://huggingface.co/NeoQuasar/Kronos-small) | `model:neoquasar/timeseries/light-finance-open:1@local` | [`NeoQuasar/Kronos-Tokenizer-base`](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base) | 24.7M | `512` | Faster & lighter CPU/VPS alternative |
| [`NeoQuasar/Kronos-mini`](https://huggingface.co/NeoQuasar/Kronos-mini) | `model:neoquasar/timeseries/nano-finance-open:1@local` | [`NeoQuasar/Kronos-Tokenizer-2k`](https://huggingface.co/NeoQuasar/Kronos-Tokenizer-2k) | 4.1M | `2048` | Ultra-lightweight; longer context (`--max-context 2048`) |

> See [BENCHMARKS_MODELS.md](BENCHMARKS_MODELS.md) for head-to-head GPU/VPS benchmarks (`Kronos-base` vs `Kronos-small` vs `Kronos-mini`), memory footprints, and selection trade-offs.

### Option A: Canonical Model URI (`--model`, [modeluri.org](https://modeluri.org/))

`kronos-rs` implements the [Model URI](https://modeluri.org/) specification ([spec](https://github.com/modeluri/spec), Working Draft `0.2.0` + proposed `timeseries` scope toward `0.3.0`) as a zero-dependency Rust parser, validator, and resolver (`kronos_rs::model_uri`).

Passing `--model` automatically resolves the backbone, its paired tokenizer, the model's `max_context` (`512` or `2048`), and optional runtime precision (`/bf16`, `/fp16`, `/fp32`), checking local `models/<tier>` weights first and falling back to Hugging Face Hub when built with `--features hf-hub`:

```bash
# Everyday default (unversioned -> resolves to pinned :1, auto-pairs Kronos-Tokenizer-base)
./target/release/kronos-rs \
  --model model:neoquasar/timeseries/core-finance-open@local \
  --input data/ohlcv.csv \
  --lookback 400 \
  --pred-len 24

# Ultra-lightweight long-context checkpoint in BF16 (auto-sets max_context=2048 and dtype=bf16)
./target/release/kronos-rs \
  --model model:neoquasar/timeseries/nano-finance-open/bf16:1@edge \
  --input data/ohlcv.csv \
  --pred-len 24

# Custom registry JSON file (same schema as modeluri/spec registry.json)
./target/release/kronos-rs \
  --registry path/to/registry.json \
  --model model:neoquasar/timeseries/light-finance-open@local \
  --input data/ohlcv.csv
```

> Both `--format json` and `--serve-jsonl` emit the resolved pinned Model URI in the `"model"` field alongside stderr logs (so unversioned configuration URIs stay reproducible in logs and downstream pipelines).

### Option B: Native Hugging Face IDs via `--features hf-hub` (zero Python)

When built with `--features hf-hub` (or `"cuda,hf-hub"`), `kronos-rs` fetches `config.json` and `model.safetensors` directly from Hugging Face Hub and caches them locally in `~/.cache/huggingface/hub` (override with `HF_HOME=/path/to/cache`, or set `HF_TOKEN` if needed):

```bash
./target/release/kronos-rs \
  --hf-tokenizer NeoQuasar/Kronos-Tokenizer-base \
  --hf-model NeoQuasar/Kronos-base \
  --input data/ohlcv.csv \
  --lookback 400 \
  --pred-len 24 \
  --device cpu --dtype f32
```

> Works identically with `--input`, `--batch-dir`, and `--serve-jsonl`. On subsequent runs, the cached files are reused offline.

### Option C: Manual download into `models/` (zero Python, ideal for minimal VPS builds)

If you prefer a minimal binary without `--features hf-hub` (e.g., on a lean CPU VPS), download `config.json` and `model.safetensors` directly into `models/` (or pass custom paths with `--tokenizer-dir` and `--model-dir`):

```bash
mkdir -p models/tokenizer models/base

# Tokenizer (NeoQuasar/Kronos-Tokenizer-base)
curl -fL -o models/tokenizer/config.json \
  https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base/resolve/main/config.json
curl -fL -o models/tokenizer/model.safetensors \
  https://huggingface.co/NeoQuasar/Kronos-Tokenizer-base/resolve/main/model.safetensors

# Backbone (NeoQuasar/Kronos-base — swap for Kronos-small if preferred)
curl -fL -o models/base/config.json \
  https://huggingface.co/NeoQuasar/Kronos-base/resolve/main/config.json
curl -fL -o models/base/model.safetensors \
  https://huggingface.co/NeoQuasar/Kronos-base/resolve/main/model.safetensors
```

Expected local directory layout:

```text
models/
├── tokenizer/
│   ├── config.json
│   └── model.safetensors
└── base/
    ├── config.json
    └── model.safetensors
```

## CLI Usage

### Single-series CSV forecast

```bash
./target/release/kronos-rs \
  --input data/ohlcv.csv \
  --output forecast.csv \
  --lookback 400 \
  --pred-len 24 \
  --sample-count 5 \
  --dtype f32
```

### Quantiles, standard deviation, JSON, and OHLC enforcement

```bash
./target/release/kronos-rs \
  --input data/ohlcv.csv \
  --lookback 400 \
  --pred-len 24 \
  --sample-count 10 \
  --seed 42 \
  --quantiles 0.1,0.5,0.9 \
  --include-std \
  --include-samples \
  --enforce-ohlc \
  --format json \
  --output forecast.json
```

### Multi-series batch directory mode

Groups `*.csv` files in `--batch-dir` by historical length, processes them in batches of `--batch-size`, and amortizes model loading:

```bash
./target/release/kronos-rs \
  --batch-dir data/tickers/ \
  --output-dir out/forecasts/ \
  --batch-size 8 \
  --lookback 400 \
  --pred-len 24 \
  --sample-count 5 \
  --quantiles 0.1,0.5,0.9
```

### Optional persistent JSONL worker (`--serve-jsonl`)

Keeps the tokenizer and backbone loaded in memory/VRAM and processes one JSON request per line on `stdin`, writing one compact JSON response per line on `stdout`:

```bash
./target/release/kronos-rs --serve-jsonl --device cuda --dtype f32
```

Example request (either `input_path` or inline `candles`):

```json
{"id":1,"input_path":"data/ohlcv.csv","lookback":400,"pred_len":24,"sample_count":1,"temperature":0,"quantiles":[0.1,0.9],"enforce_ohlc":true}
```

Example response (includes `"model"` with the pinned Model URI when resolved via `--model` or a recognized `--hf-model`):

```json
{"ok":true,"id":1,"model":"model:neoquasar/timeseries/core-finance-open:1@local","elapsed_ms":100.36,"forecast":{"timestamps":[...],"mean":[...],"quantiles":{"p10":[...],"p90":[...]}}}
```

### Key CLI Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-i, --input <PATH>` | — | Input OHLCV CSV (required unless `--batch-dir` is set) |
| `-o, --output <PATH>` | stdout | Output path (for single-series mode) |
| `--batch-dir <DIR>` | — | Directory of `*.csv` files for batched inference |
| `--output-dir <DIR>` | — | Output directory (required with `--batch-dir`) |
| `--batch-size <N>` | `8` | Max series per GPU batch in `--batch-dir` mode |
| `--future-timestamps <PATH>` | inferred | Explicit future timestamps file (plain lines or CSV) |
| `--pred-len <N>` | `24` | Number of future candles to forecast |
| `--lookback <N>` | `512` | Trailing historical candles to keep (`0` = all) |
| `--max-context <N>` | `512` *(or `2048` for `nano`)* | Model context window size |
| `--sample-count <N>` | `5` | Number of Monte Carlo trajectories |
| `-T, --temperature <F32>` | `1.0` | Sampling temperature (`0` = greedy) |
| `--top-k <N>` | `0` | Top-k filtering (`0` = disabled; takes precedence over `--top-p`) |
| `--top-p <F32>` | `0.9` | Nucleus sampling threshold in `(0, 1]` |
| `--clip <F32>` | `5.0` | Z-score clipping threshold (`> 0`) |
| `--seed <U64>` | random | RNG seed for reproducible sampling |
| `--exact-sliding-window` | `false` | Recompute exact window beyond `max_context` (matches PyTorch) |
| `--device <MODE>` | `auto` | `auto`, `cpu`, `cuda`, or `metal` |
| `--cuda-device <ID>` | `0` | CUDA device ordinal |
| `--threads <N>` | `min(4, cores)` | CPU worker threads for Rayon/Candle (overrides `RAYON_NUM_THREADS`; unset defaults to `min(4, cores)`) |
| `--dtype <DTYPE>` | `f32` *(or URI quant)* | Backbone precision: `f32`, `bf16`, or `f16` |
| `--serve-jsonl` | `false` | Optional persistent JSONL worker reading `stdin` and writing `stdout` |
| `--model <URI>` | — | Canonical Model URI (e.g. `model:neoquasar/timeseries/core-finance-open@local`) |
| `--registry <PATH>` | built-in | Custom Model URI `registry.json` file |
| `--hf-tokenizer <REPO>` | — | HuggingFace repo ID for tokenizer (requires `--features hf-hub`) |
| `--hf-model <REPO>` | — | HuggingFace repo ID for backbone (requires `--features hf-hub`) |
| `--format <FMT>` | `csv` | Output format: `csv` or `json` |
| `--quantiles <LIST>` | — | Comma-separated quantiles in `[0, 1]` (e.g. `0.1,0.5,0.9`) |
| `--include-std` | `false` | Include per-step population std across samples |
| `--include-samples` | `false` | Include all trajectories (JSON output only) |
| `--enforce-ohlc` | `false` | Enforce `high >= max(O,C)`, `low <= min(O,C)`, `vol/amt >= 0` |

### Deploying on a Low-Cost CPU VPS

For a 24/7 trading bot on a budget CPU VPS, run `kronos-rs` as a persistent `--serve-jsonl` worker and cap Rayon threads to `1` or `2` (`RAYON_NUM_THREADS=1` on 1-vCPU hosts or when reserving a core for the bot; `RAYON_NUM_THREADS=2` for fastest single-worker latency on 2+ vCores):

```bash
# Recommended F32 daemon (exact PyTorch parity, ~634–791 MiB steady RSS, ~781–855 MiB cgroup peak)
RAYON_NUM_THREADS=2 ./target/release/kronos-rs --serve-jsonl --device cpu --dtype f32

# 1-vCPU / core-isolated mode (leaves a second core uncontended for WebSockets & order routing)
RAYON_NUM_THREADS=1 ./target/release/kronos-rs --serve-jsonl --device cpu --dtype f32

# Ultra-low-RAM BF16 option (~431 MiB steady RSS, ~378 MiB cgroup peak; CPU BF16 trades F32 precision)
RAYON_NUM_THREADS=1 ./target/release/kronos-rs --serve-jsonl --device cpu --dtype bf16
```

Minimal `systemd` service unit (example capping inference memory at `1536M` with zero swap so the OS and bot orchestration always keep headroom):

```ini
[Service]
Environment="RAYON_NUM_THREADS=2"   # use 1 on 1-vCPU hosts or to keep core 2 free for the bot
ExecStart=/opt/kronos/kronos-rs --serve-jsonl --device cpu --dtype f32
MemoryMax=1536M
MemorySwapMax=0
Restart=always
```

**Why small thread counts win on CPU:**
- **Built-in `min(4, cores)` default + `RAYON_NUM_THREADS=1..2` tuning**: By default `kronos-rs` caps CPU threads to `min(4, available_cores)` (`1.13 s` greedy `s=1` and `1.94 s` quantile `s=5` out of the box), avoiding the 32-thread contention collapse; pinning `RAYON_NUM_THREADS=2` (or `--threads 2`) further improves `s=5` latency to `1.54 s`.
- **Memory headroom (0 swap)**: With `F32` (`~640–797 MiB` steady RSS, `~601–741 MiB` cgroup peak), `kronos-rs` fits comfortably even inside a 2 GiB VPS (`MemoryMax=1536M`) and has generous room for databases/monitoring on 4+ GiB plans. Using `BF16` drops cgroup peak to `378 MiB`, though CPU `BF16` diverges from `F32` (`3.77e-01` max rel diff vs `2.16e-06` in `F32`).
- **Bar-interval duty cycle & cloud vCPU scaling**: The local `taskset` benchmark runs on `i9-13900HX` P-cores. On a typical shared cloud VPS vCPU (EPYC/Xeon), expect roughly **1.3–2.0×** longer latency (`~1.6–4.7 s` per forecast) — still **< 2%** CPU duty cycle on 5m, 15m, or 1h trading bars (`< 8%` even on 1m bars).

#### VPS Sizing & Thread Tuning (OVH Reference Tiers)

Measured warm `--serve-jsonl` (`F32`, `lb=400, p=24`) pinned to 1, 2, 4, and 8 physical P-cores with `RAYON_NUM_THREADS=N` (see [Section 5.3 of BENCHMARKS.md](BENCHMARKS.md#53-multi-vcore-thread-scaling--ovh-vps-tier-mapping-kronos-rs-f32-lb400-p24)):

| OVH Tier (Specs / Base Price) | `s=1` p50 (`1T..NT`) | `s=5` p50 (`1T..NT`) | Optimal Worker Topology | Recommended Trading-Bot Workload |
| :--- | :---: | :---: | :--- | :--- |
| **Value** (1 vCore, 2–4 GB, 5.80 €/mo) | **1475.1 ms** (`1T`) | **2239.5 ms** (`1T`) | `1 × --serve-jsonl` (`RAYON_NUM_THREADS=1`, `Nice=10`) | Minimum viable floor: 1–5 tickers on 5m–1h bars |
| **Essential *(Sweet Spot)*** (2 vCores, 4–8 GB, 9.60 €/mo) | **1107.8 ms** (`2T`) | **1538.1 ms** (`2T`) | `1 × 2T` (min latency) or `1 × 1T` + 1 dedicated core for bot/DB | **Best price/performance**: hits the `2T` sweet spot or eliminates WS/order jitter |
| **Comfort** (4 vCores, 4–16 GB, 14.02 €/mo) | **1078.2 ms** (`4T`) | **1718.2 ms** (`4T`) | `2 × 2T` or `3–4 × 1T` parallel workers *(avoid `4T` on 1 worker)* | Horizontal multi-ticker fan-out on 1m–15m bars |
| **Elite** (8 vCores, 8–32 GB, 29.32 €/mo) | **1178.7 ms** (`8T`) | **2521.3 ms** (`8T`) | `4 × 2T` or `6–8 × 1T` parallel workers *(avoid `8T` on 1 worker)* | Large portfolios (20+ tickers on 1m) & backtesting |

> **Why OVH Essential (2 vCores, 4–8 GB, 9.60 €/mo) is the price/performance sweet spot:**
> - **Peak single-worker efficiency**: `RAYON_NUM_THREADS=2` cuts `s=1` / `s=5` latency by **25–31%** over `1T` (`1107.8 ms` / `1538.1 ms`), whereas 4–8 threads on a single worker yield negligible gains (`s=1`) or regress (`s=5`: `2521.3 ms` at `8T`) due to Rayon pool overhead.
> - **Zero inference-vs-bot contention**: For only `+3.80 €/mo` over Value, you can either run `2T` for minimum latency or pin `kronos-rs` to `1T` and keep a second vCore + `4 GiB` RAM completely free for exchange WebSockets, order execution, and Postgres/Redis.
> - **4–8 vCore tiers only pay off horizontally**: Moving to Comfort/Elite only helps if your bot fans out across multiple independent `1–2`-thread `--serve-jsonl` workers in parallel (which share read-only `mmap` model weights in kernel page cache).

## Library Usage

```rust
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use kronos_rs::model::{KronosConfig, KronosModel};
use kronos_rs::predictor::{PredictParams, predict_detailed};
use kronos_rs::tokenizer::{KronosTokenizer, TokenizerConfig};

// Load configs and weights (tokenizer in F32, backbone in F32/BF16/F16)
let tok_cfg: TokenizerConfig = serde_json::from_str(&std::fs::read_to_string("models/tokenizer/config.json")?)?;
let base_cfg: KronosConfig = serde_json::from_str(&std::fs::read_to_string("models/base/config.json")?)?;
let device = Device::new_cuda(0)?;

let vb_tok = unsafe { VarBuilder::from_mmaped_safetensors(&["models/tokenizer/model.safetensors"], DType::F32, &device)? };
let vb_base = unsafe { VarBuilder::from_mmaped_safetensors(&["models/base/model.safetensors"], DType::F32, &device)? };

let tok = KronosTokenizer::load(&tok_cfg, vb_tok)?;
let model = KronosModel::load(&base_cfg, vb_base)?;

let params = PredictParams {
    pred_len: 24,
    max_context: 512,
    clip: 5.0,
    temperature: 1.0,
    top_k: 0,
    top_p: 0.9,
    sample_count: 5,
    seed: Some(42),
    exact_sliding_window: false,
};

let forecast = predict_detailed(&tok, &model, &x_raw, &x_stamps, &y_stamps, &params, &device)?;
let p10 = forecast.quantile(0.1)?;
let p90 = forecast.quantile(0.9)?;

// Model URI parsing & resolution (modeluri.org)
let resolved = kronos_rs::model_uri::resolve_kronos_model(
    "model:neoquasar/timeseries/core-finance-open@local",
    None,
)?;
assert_eq!(resolved.hf_model_repo, "NeoQuasar/Kronos-base");
```

## Testing & Validation

```bash
# Unit & integration tests (CPU and CUDA)
cargo test --release
cargo test --release --features cuda

# Reference tensor validation
cargo run --release --features cuda --example validate

# End-to-end PyTorch parity regression
python scripts/test_regression.py
```

### Benchmarks (`kronos-rs` vs PyTorch Reference)

Measured on **NVIDIA GeForce RTX 4060 Laptop GPU** (8 GiB) & **Intel Core i9-13900HX** (32 threads) using `Kronos-base`. Each predicted candle emits **2 hierarchical BSQ tokens** (`s1` + `s2`), so `tok/s = 2 × batch_size × sample_count × pred_len / (p50_ms / 1000)`. Full methodology, `p95` latencies, utilization, cold-start CLI numbers, and parity checks are in [BENCHMARKS.md](BENCHMARKS.md) (raw data in [benchmarks/results.json](benchmarks/results.json)). For `Kronos-small` and `Kronos-mini` comparisons and trade-offs, see [BENCHMARKS_MODELS.md](BENCHMARKS_MODELS.md).

| Scenario | Rust p50 | PyTorch p50 | Rust Tok/s | PyTorch Tok/s | Speedup | Rust / PyTorch RAM | Rust / PyTorch VRAM Δ | Energy (J/inf) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| GPU F32 Greedy (`lb=400, p=24, s=1`) | **120.3 ms** | 429.9 ms | **398.9** | 111.7 | **3.57x** | 798 / 1272 MiB | 661 / 583 MiB | **7.21** vs 48.34 J |
| GPU F32 Stoch (`lb=400, p=24, s=5`) | **162.5 ms** | 1841.5 ms | **1477.2** | 130.3 | **11.33x** | 798 / 1271 MiB | 821 / 731 MiB | **9.90** vs 188.23 J |
| GPU F32 Greedy (`lb=400, p=96, s=1`) | **433.1 ms** | 1907.1 ms | **443.3** | 100.7 | **4.40x** | 798 / 1272 MiB | 661 / 585 MiB | **22.91** vs 189.89 J |
| GPU F32 Sliding (`lb=512, p=48, s=1`, rolling KV) | **240.8 ms** | 1008.5 ms | **398.6** | 95.2 | **4.19x** | 798 / 1272 MiB | 693 / 583 MiB | **13.30** vs 103.68 J |
| GPU F32 Batch 4×5 (`lb=400, p=24`, `--batch-dir`) | **338.5 ms** | 8357.3 ms | **2836.4** | 114.9 | **24.69x** | 798 / 1272 MiB | 1589 / 1689 MiB | **18.26** vs 762.25 J |
| GPU BF16 Stoch (`lb=400, p=24, s=5`) | **116.6 ms** | 658.6 ms | **2058.8** | 364.4 | **5.65x** | 798 / 1456 MiB | 507 / 445 MiB | **5.47** vs 57.89 J |
| CPU F32 Greedy (`lb=400, p=24, s=1`) | **1133.4 ms** | 5649.1 ms | **42.4** | 8.5 | **4.98x** | 979 / 1272 MiB | — | — |
| CPU F32 Stoch (`lb=400, p=24, s=5`) | **1939.9 ms** | 26066.6 ms | **123.7** | 9.2 | **13.44x** | 979 / 1272 MiB | — | — |
| CPU F32 Greedy (`lb=400, p=96, s=1`) | **3091.7 ms** | 28780.9 ms | **62.1** | 6.7 | **9.31x** | 979 / 1272 MiB | — | — |

#### 1 vCPU / 2 GB RAM VPS Simulation (`MemoryMax=1536M`, `MemorySwapMax=0`, `CPUQuota=100%`, `taskset -c 0`)

Kernel-enforced cgroup v2 simulation of a 2 GiB VPS with `512 MiB` reserved for OS + bot (`RAYON_NUM_THREADS=1` / `torch.set_num_threads(1)`). See [Section 5 of BENCHMARKS.md](BENCHMARKS.md#5-low-resource-vps-simulation-1-vcpu-15-gib--2-gib-ram-0-swap) for `RssAnon`, RAM drift, and methodology.

| VPS Scenario (`lb=400, p=24`) | Rust p50 | PyTorch p50 | Rust Tok/s | PyTorch Tok/s | Speedup | Rust / PyTorch Cgroup Peak | Rust / PyTorch Peak RSS |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| Daemon F32 Greedy (`s=1`, `--serve-jsonl`) | **1637.4 ms** | 24227.2 ms | **29.3** | 2.0 | **14.80x** | 601 / 723 MiB | 980 / 1274 MiB |
| Daemon BF16 Low-RAM (`s=1`, `--serve-jsonl`) | **2309.3 ms** | 24227.2 ms *(F32)* | **20.8** | 2.0 *(F32)* | **10.49x** | 378 / 723 MiB | 788 / 1274 MiB |
| Daemon F32 Stoch Quantile (`s=5`, `--serve-jsonl`) | **2552.0 ms** | 102542.8 ms | **94.0** | 2.3 | **40.18x** | 741 / 868 MiB | 979 / 1274 MiB |
| One-Shot Cron F32 (`s=1`, CLI cold start) | **2077.9 ms** | 23168.3 ms | **23.1** | 2.1 | **11.15x** | 606 / 709 MiB | 979 / 1251 MiB |

## Credits, License & Disclaimer

- **Upstream Model & Reference**: Built for the [**Kronos**](https://github.com/shiyu-coder/Kronos) financial time-series foundation model, with pretrained weights and model cards published by [NeoQuasar on Hugging Face](https://huggingface.co/NeoQuasar).
- **License**: Free and open-source software released under the **MIT License** (matching the upstream Kronos codebase and pretrained checkpoints).

> **Disclaimer (use at your own risk)**: `kronos-rs` is provided "as is", without warranty of any kind, express or implied. Nothing in this repository constitutes financial, investment, or trading advice. Any trading bot logic, strategy rules, risk controls, order execution, and financial decisions built on top of `kronos-rs` are solely your own responsibility; I assume **no liability** for any financial losses, bugs, or damages arising from its use.
