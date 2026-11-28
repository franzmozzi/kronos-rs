# kronos-rs

Standalone Rust inference engine for the **Kronos** financial time-series foundation model, built on [Candle](https://github.com/huggingface/candle) and validated against the official PyTorch reference implementation.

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

## Requirements & Build

- Rust toolchain (`edition = "2024"`)
- Optional: NVIDIA CUDA toolkit for GPU acceleration

```bash
# CPU-only release build
cargo build --release

# CUDA release build
cargo build --release --features cuda

# Apple Silicon Metal build (macOS)
cargo build --release --features metal

# Optional HuggingFace Hub model download support
cargo build --release --features "cuda,hf-hub"
```

## Model Layout

Place the Kronos tokenizer and base model files under `models/` (or pass `--tokenizer-dir` and `--model-dir`):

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

Example response:

```json
{"ok":true,"id":1,"elapsed_ms":100.36,"forecast":{"timestamps":[...],"mean":[...],"quantiles":{"p10":[...],"p90":[...]}}}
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
| `--max-context <N>` | `512` | Model context window size |
| `--sample-count <N>` | `5` | Number of Monte Carlo trajectories |
| `-T, --temperature <F32>` | `1.0` | Sampling temperature (`0` = greedy) |
| `--top-k <N>` | `0` | Top-k filtering (`0` = disabled; takes precedence over `--top-p`) |
| `--top-p <F32>` | `0.9` | Nucleus sampling threshold in `(0, 1]` |
| `--clip <F32>` | `5.0` | Z-score clipping threshold (`> 0`) |
| `--seed <U64>` | random | RNG seed for reproducible sampling |
| `--exact-sliding-window` | `false` | Recompute exact window beyond `max_context` (matches PyTorch) |
| `--device <MODE>` | `auto` | `auto`, `cpu`, `cuda`, or `metal` |
| `--cuda-device <ID>` | `0` | CUDA device ordinal |
| `--dtype <DTYPE>` | `f32` | Backbone precision: `f32`, `bf16`, or `f16` |
| `--serve-jsonl` | `false` | Optional persistent JSONL worker reading `stdin` and writing `stdout` |
| `--hf-tokenizer <REPO>` | — | HuggingFace repo ID for tokenizer (requires `--features hf-hub`) |
| `--hf-model <REPO>` | — | HuggingFace repo ID for backbone (requires `--features hf-hub`) |
| `--format <FMT>` | `csv` | Output format: `csv` or `json` |
| `--quantiles <LIST>` | — | Comma-separated quantiles in `[0, 1]` (e.g. `0.1,0.5,0.9`) |
| `--include-std` | `false` | Include per-step population std across samples |
| `--include-samples` | `false` | Include all trajectories (JSON output only) |
| `--enforce-ohlc` | `false` | Enforce `high >= max(O,C)`, `low <= min(O,C)`, `vol/amt >= 0` |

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

### Benchmarks (NVIDIA GeForce RTX 4060 Laptop GPU)

| Workload (`pred_len=24`) | Time |
| :--- | :---: |
| Single series, `F32`, `sample_count=1`, greedy, `lookback=400` | `139 ms` (`100 ms` warm `--serve-jsonl`) |
| Single series, `F32`, `sample_count=5`, `lookback=400` | `187 ms` |
| Single series, `BF16`, `sample_count=1`, greedy, `lookback=400` | `220 ms` |
| Single series, `BF16`, `sample_count=5`, `lookback=400` | `257 ms` |
| Batch 4 series × 5 samples, `F32`, `lookback=400` | `376 ms` (`~94 ms/series`) |
