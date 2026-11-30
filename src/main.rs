use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use chrono::{DateTime, Datelike, NaiveDate, NaiveDateTime, TimeDelta, Timelike};
use clap::{Parser, ValueEnum};
use kronos_rs::model_uri::{self, ModelUri, Registry};
use kronos_rs::predictor::{SeriesForecast, SeriesInput};
use kronos_rs::{model, predictor, tokenizer};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum Precision {
    F32,
    Bf16,
    F16,
}

impl Precision {
    fn to_dtype(self) -> DType {
        match self {
            Precision::F32 => DType::F32,
            Precision::Bf16 => DType::BF16,
            Precision::F16 => DType::F16,
        }
    }

    fn from_uri_quant(quant: &str) -> Result<Self> {
        match quant {
            "fp32" | "f32" => Ok(Precision::F32),
            "bf16" => Ok(Precision::Bf16),
            "fp16" | "f16" => Ok(Precision::F16),
            _ => anyhow::bail!(
                "unsupported quantisation '{quant}' in model URI for kronos-rs (supported: fp32, bf16, fp16)"
            ),
        }
    }

    fn uri_quant_if_non_default(self) -> Option<&'static str> {
        match self {
            Precision::F32 => None,
            Precision::Bf16 => Some("bf16"),
            Precision::F16 => Some("fp16"),
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum DeviceMode {
    Auto,
    Cpu,
    Cuda,
    Metal,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum OutputFormat {
    Csv,
    Json,
}

#[derive(Parser, Debug)]
#[command(name = "kronos-rs", about = "Standalone Rust inference engine for Kronos")]
struct Cli {
    #[arg(
        short,
        long,
        required_unless_present_any = ["batch_dir", "serve_jsonl"],
        conflicts_with_all = ["batch_dir", "serve_jsonl"]
    )]
    input: Option<PathBuf>,

    #[arg(short, long)]
    output: Option<PathBuf>,

    #[arg(long, requires = "output_dir", conflicts_with = "serve_jsonl")]
    batch_dir: Option<PathBuf>,

    #[arg(long)]
    output_dir: Option<PathBuf>,

    #[arg(long, default_value_t = 8)]
    batch_size: usize,

    #[arg(long, default_value_t = false, conflicts_with_all = ["input", "batch_dir"])]
    serve_jsonl: bool,

    #[arg(long)]
    future_timestamps: Option<PathBuf>,

    #[arg(long, default_value_t = 24)]
    pred_len: usize,

    #[arg(long, default_value_t = 512)]
    lookback: usize,

    #[arg(long)]
    max_context: Option<usize>,

    #[arg(long, default_value_t = 5)]
    sample_count: usize,

    #[arg(short = 'T', long, default_value_t = 1.0)]
    temperature: f32,

    #[arg(long, default_value_t = 0)]
    top_k: usize,

    #[arg(long, default_value_t = 0.9)]
    top_p: f32,

    #[arg(long, default_value_t = 5.0)]
    clip: f32,

    #[arg(long)]
    seed: Option<u64>,

    #[arg(long, default_value_t = false)]
    exact_sliding_window: bool,

    #[arg(long, default_value_t = false)]
    fit_context: bool,

    #[arg(long, value_enum, default_value_t = DeviceMode::Auto)]
    device: DeviceMode,

    #[arg(long, default_value_t = 0)]
    cuda_device: usize,

    /// CPU worker threads for Rayon/Candle (defaults to min(4, available cores) unless RAYON_NUM_THREADS is set)
    #[arg(long)]
    threads: Option<usize>,

    #[arg(long, value_enum)]
    dtype: Option<Precision>,

    #[arg(long, value_enum, default_value_t = OutputFormat::Csv)]
    format: OutputFormat,

    #[arg(long, value_delimiter = ',')]
    quantiles: Vec<f32>,

    #[arg(long, default_value_t = false)]
    include_std: bool,

    #[arg(long, default_value_t = false)]
    include_samples: bool,

    #[arg(long, default_value_t = false)]
    enforce_ohlc: bool,

    /// Canonical Model URI (e.g. model:neoquasar/timeseries/core-finance-open@local)
    #[arg(long, conflicts_with = "hf_model")]
    model: Option<String>,

    /// Optional Model URI registry JSON file (defaults to built-in Kronos registry)
    #[arg(long)]
    registry: Option<PathBuf>,

    #[arg(long)]
    tokenizer_dir: Option<PathBuf>,

    #[arg(long)]
    model_dir: Option<PathBuf>,

    #[arg(long)]
    hf_tokenizer: Option<String>,

    #[arg(long)]
    hf_model: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OhlcvRow {
    #[serde(alias = "timestamps", alias = "date", alias = "datetime")]
    timestamp: String,
    open: f32,
    high: f32,
    low: f32,
    close: f32,
    #[serde(default)]
    volume: Option<f32>,
    #[serde(default)]
    amount: Option<f32>,
}

#[derive(Debug, Serialize)]
struct OhlcvPoint {
    open: f32,
    high: f32,
    low: f32,
    close: f32,
    volume: f32,
    amount: f32,
}

impl From<[f32; 6]> for OhlcvPoint {
    fn from(c: [f32; 6]) -> Self {
        Self {
            open: c[0],
            high: c[1],
            low: c[2],
            close: c[3],
            volume: c[4],
            amount: c[5],
        }
    }
}

#[derive(Debug, Serialize)]
struct JsonForecast {
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    timestamps: Vec<String>,
    mean: Vec<OhlcvPoint>,
    #[serde(skip_serializing_if = "Option::is_none")]
    std: Option<Vec<OhlcvPoint>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    quantiles: Option<BTreeMap<String, Vec<OhlcvPoint>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    samples: Option<Vec<Vec<OhlcvPoint>>>,
}

#[derive(Debug, Deserialize)]
struct JsonlRequest {
    #[serde(default)]
    id: Option<serde_json::Value>,
    #[serde(default)]
    input_path: Option<PathBuf>,
    #[serde(default)]
    candles: Option<Vec<OhlcvRow>>,
    #[serde(default)]
    future_timestamps: Option<Vec<String>>,
    #[serde(default)]
    pred_len: Option<usize>,
    #[serde(default)]
    lookback: Option<usize>,
    #[serde(default)]
    max_context: Option<usize>,
    #[serde(default)]
    sample_count: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    clip: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    exact_sliding_window: Option<bool>,
    #[serde(default)]
    fit_context: Option<bool>,
    #[serde(default)]
    quantiles: Option<Vec<f32>>,
    #[serde(default)]
    include_std: Option<bool>,
    #[serde(default)]
    include_samples: Option<bool>,
    #[serde(default)]
    enforce_ohlc: Option<bool>,
}

#[derive(Debug, Serialize)]
struct JsonlResponse {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    elapsed_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    forecast: Option<JsonForecast>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

fn select_device(mode: DeviceMode, cuda_ordinal: usize) -> Result<Device> {
    match mode {
        DeviceMode::Cpu => Ok(Device::Cpu),
        DeviceMode::Cuda => {
            #[cfg(feature = "cuda")]
            {
                Device::new_cuda(cuda_ordinal)
                    .with_context(|| format!("failed to initialize CUDA device {cuda_ordinal}"))
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = cuda_ordinal;
                anyhow::bail!("--device cuda requires compiling with `--features cuda`")
            }
        }
        DeviceMode::Metal => {
            #[cfg(feature = "metal")]
            {
                Device::new_metal(0).context("failed to initialize Metal device 0")
            }
            #[cfg(not(feature = "metal"))]
            {
                anyhow::bail!("--device metal requires compiling with `--features metal`")
            }
        }
        DeviceMode::Auto => {
            #[cfg(feature = "cuda")]
            {
                if let Ok(dev) = Device::new_cuda(cuda_ordinal) {
                    return Ok(dev);
                }
            }
            #[cfg(not(feature = "cuda"))]
            let _ = cuda_ordinal;
            #[cfg(feature = "metal")]
            {
                if let Ok(dev) = Device::new_metal(0) {
                    return Ok(dev);
                }
            }
            Ok(Device::Cpu)
        }
    }
}

struct ModelPlan {
    pinned_uri: ModelUri,
    hf_model_repo: String,
    hf_tokenizer_repo: Option<String>,
    local_model_dir: String,
    local_tokenizer_dir: String,
    effective_dtype: Precision,
    effective_max_context: usize,
    hint: Option<String>,
}

struct ResolvedRuntimeModel {
    pinned_uri: Option<ModelUri>,
    native_repo: Option<String>,
    hint: Option<String>,
    tok_cfg_path: PathBuf,
    tok_weights_path: PathBuf,
    base_cfg_path: PathBuf,
    base_weights_path: PathBuf,
    effective_dtype: Precision,
    effective_max_context: usize,
}

fn dir_has_model_files(dir: &Path) -> bool {
    dir.join("config.json").is_file() && dir.join("model.safetensors").is_file()
}

fn resolve_cli_model_plan(
    uri_str: &str,
    custom_registry: Option<&Registry>,
    explicit_dtype: Option<Precision>,
    explicit_max_context: Option<usize>,
) -> Result<ModelPlan> {
    let profile = model_uri::resolve_kronos_model(uri_str, custom_registry)?;
    let effective_dtype = match profile.pinned_uri.quant.as_deref() {
        Some(q) => {
            let from_uri = Precision::from_uri_quant(q)?;
            if let Some(d) = explicit_dtype {
                if d != from_uri {
                    anyhow::bail!(
                        "--dtype {:?} conflicts with quantisation '/{q}' in Model URI '{}'",
                        d,
                        profile.pinned_uri
                    );
                }
            }
            from_uri
        }
        None => explicit_dtype.unwrap_or(Precision::F32),
    };
    let pinned_uri = if profile.pinned_uri.quant.is_none() {
        profile
            .pinned_uri
            .with_quant(effective_dtype.uri_quant_if_non_default().map(str::to_string))
    } else {
        profile.pinned_uri
    };
    let effective_max_context = explicit_max_context.unwrap_or(profile.default_max_context);
    Ok(ModelPlan {
        pinned_uri,
        hf_model_repo: profile.hf_model_repo,
        hf_tokenizer_repo: profile.hf_tokenizer_repo,
        local_model_dir: profile.local_model_dir,
        local_tokenizer_dir: profile.local_tokenizer_dir,
        effective_dtype,
        effective_max_context,
        hint: profile.hint,
    })
}

fn resolve_runtime_model(cli: &Cli) -> Result<ResolvedRuntimeModel> {
    if let Some(ref uri_str) = cli.model {
        let custom_reg = cli
            .registry
            .as_deref()
            .map(Registry::from_file)
            .transpose()
            .context("failed to load --registry file")?;
        let plan = resolve_cli_model_plan(
            uri_str,
            custom_reg.as_ref(),
            cli.dtype,
            cli.max_context,
        )?;

        let local_model = Path::new(&plan.local_model_dir);
        let (base_cfg_path, base_weights_path) = if let Some(ref dir) = cli.model_dir {
            resolve_model_paths(dir, None)?
        } else if dir_has_model_files(local_model) {
            resolve_model_paths(local_model, None)?
        } else {
            resolve_model_paths(local_model, Some(&plan.hf_model_repo)).with_context(|| {
                format!(
                    "failed to resolve {} (place weights in '{}' or build with `--features hf-hub`)",
                    plan.pinned_uri, plan.local_model_dir
                )
            })?
        };

        let local_tok = Path::new(&plan.local_tokenizer_dir);
        let (tok_cfg_path, tok_weights_path) = if let Some(ref repo) = cli.hf_tokenizer {
            resolve_model_paths(local_tok, Some(repo))?
        } else if let Some(ref dir) = cli.tokenizer_dir {
            resolve_model_paths(dir, None)?
        } else if dir_has_model_files(local_tok) {
            resolve_model_paths(local_tok, None)?
        } else if let Some(ref repo) = plan.hf_tokenizer_repo {
            resolve_model_paths(local_tok, Some(repo)).with_context(|| {
                format!(
                    "failed to resolve tokenizer for {} (place weights in '{}' or build with `--features hf-hub`)",
                    plan.pinned_uri, plan.local_tokenizer_dir
                )
            })?
        } else {
            resolve_model_paths(Path::new("models/tokenizer"), None)?
        };

        return Ok(ResolvedRuntimeModel {
            pinned_uri: Some(plan.pinned_uri),
            native_repo: Some(plan.hf_model_repo),
            hint: plan.hint,
            tok_cfg_path,
            tok_weights_path,
            base_cfg_path,
            base_weights_path,
            effective_dtype: plan.effective_dtype,
            effective_max_context: plan.effective_max_context,
        });
    }

    if cli.registry.is_some() {
        eprintln!("Note: --registry is ignored unless --model is specified");
    }
    let effective_dtype = cli.dtype.unwrap_or(Precision::F32);
    let effective_max_context = cli.max_context.unwrap_or(512);
    let tok_dir = cli
        .tokenizer_dir
        .as_deref()
        .unwrap_or(Path::new("models/tokenizer"));
    let mod_dir = cli
        .model_dir
        .as_deref()
        .unwrap_or(Path::new("models/base"));
    let (tok_cfg_path, tok_weights_path) =
        resolve_model_paths(tok_dir, cli.hf_tokenizer.as_deref())?;
    let (base_cfg_path, base_weights_path) =
        resolve_model_paths(mod_dir, cli.hf_model.as_deref())?;
    let pinned_uri = cli.hf_model.as_deref().and_then(|repo| {
        model_uri::lookup_kronos_uri_for_hf_repo(repo, "local").map(|u| {
            u.with_quant(
                effective_dtype
                    .uri_quant_if_non_default()
                    .map(str::to_string),
            )
        })
    });
    Ok(ResolvedRuntimeModel {
        pinned_uri,
        native_repo: cli.hf_model.clone(),
        hint: None,
        tok_cfg_path,
        tok_weights_path,
        base_cfg_path,
        base_weights_path,
        effective_dtype,
        effective_max_context,
    })
}

fn resolve_model_paths(local_dir: &Path, hf_repo: Option<&str>) -> Result<(PathBuf, PathBuf)> {
    match hf_repo {
        None => Ok((local_dir.join("config.json"), local_dir.join("model.safetensors"))),
        Some(repo_id) => {
            #[cfg(feature = "hf-hub")]
            {
                let api = hf_hub::api::sync::Api::new()
                    .context("failed to initialize HuggingFace Hub API")?;
                let repo = api.model(repo_id.to_string());
                let cfg = repo
                    .get("config.json")
                    .with_context(|| format!("failed to fetch config.json from {repo_id}"))?;
                let weights = repo
                    .get("model.safetensors")
                    .with_context(|| format!("failed to fetch model.safetensors from {repo_id}"))?;
                Ok((cfg, weights))
            }
            #[cfg(not(feature = "hf-hub"))]
            {
                let _ = repo_id;
                anyhow::bail!("--hf-model / --hf-tokenizer requires compiling with `--features hf-hub`")
            }
        }
    }
}

fn parse_timestamp(s: &str) -> Result<NaiveDateTime> {
    let trimmed = s.trim();
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Ok(dt.naive_utc());
    }
    for fmt in ["%Y-%m-%d %H:%M:%S%.f%:z", "%Y-%m-%d %H:%M:%S%:z"] {
        if let Ok(dt) = DateTime::parse_from_str(trimmed, fmt) {
            return Ok(dt.naive_utc());
        }
    }
    for fmt in [
        "%Y-%m-%d %H:%M:%S%.f",
        "%Y-%m-%dT%H:%M:%S%.f",
        "%Y/%m/%d %H:%M:%S%.f",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%dT%H:%M",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
    ] {
        if let Ok(dt) = NaiveDateTime::parse_from_str(trimmed, fmt) {
            return Ok(dt);
        }
    }
    if let Ok(d) = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
        return Ok(d.and_hms_opt(0, 0, 0).unwrap());
    }
    if let Ok(d) = NaiveDate::parse_from_str(trimmed, "%Y/%m/%d") {
        return Ok(d.and_hms_opt(0, 0, 0).unwrap());
    }
    anyhow::bail!("unsupported timestamp format: {trimmed}")
}

fn load_future_timestamps(path: &Path, pred_len: usize) -> Result<Vec<NaiveDateTime>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read future timestamps from {}", path.display()))?;
    let clean = raw.strip_prefix('\u{feff}').unwrap_or(&raw);

    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(false)
        .flexible(true)
        .from_reader(clean.as_bytes());

    let mut cells = Vec::new();
    for rec in rdr.records() {
        let rec = rec?;
        let first = rec.get(0).unwrap_or("").trim();
        if !first.is_empty() {
            cells.push(first.to_string());
        }
    }

    if cells.is_empty() {
        anyhow::bail!("future timestamps file is empty: {}", path.display());
    }

    let has_header = matches!(
        cells[0].to_ascii_lowercase().as_str(),
        "timestamp" | "timestamps" | "date" | "datetime"
    );
    let data_cells = if has_header { &cells[1..] } else { &cells[..] };

    let mut dts = Vec::with_capacity(data_cells.len());
    for cell in data_cells {
        dts.push(parse_timestamp(cell)?);
    }

    ensure!(
        dts.len() >= pred_len,
        "future timestamps file provides {} timestamps, expected at least pred_len={}",
        dts.len(),
        pred_len
    );
    dts.truncate(pred_len);
    Ok(dts)
}

fn infer_candle_step(dts: &[NaiveDateTime]) -> Result<TimeDelta> {
    let mut deltas: Vec<TimeDelta> = dts
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|d| *d > TimeDelta::zero())
        .collect();
    ensure!(
        !deltas.is_empty(),
        "unable to infer positive candle interval from historical timestamps"
    );
    deltas.sort_unstable();
    Ok(deltas[deltas.len() / 2])
}

fn row_to_candle(row: &OhlcvRow, row_num: usize, source: &str) -> Result<([f32; 6], NaiveDateTime)> {
    let dt = parse_timestamp(&row.timestamp)?;
    let vol = row.volume.unwrap_or(0.0);
    let amt = match (row.volume, row.amount) {
        (_, Some(a)) => a,
        (Some(v), None) => v * (row.open + row.high + row.low + row.close) / 4.0,
        (None, None) => 0.0,
    };
    let vals = [row.open, row.high, row.low, row.close, vol, amt];
    ensure!(
        vals.iter().all(|v| v.is_finite()),
        "non-finite OHLCV value in {source} row {row_num}"
    );
    Ok((vals, dt))
}

fn load_ohlcv_csv(path: &Path, lookback: usize) -> Result<(Vec<[f32; 6]>, Vec<NaiveDateTime>)> {
    let file = fs::File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let buf = reader.fill_buf()?;
    if buf.starts_with(&[0xEF, 0xBB, 0xBF]) {
        reader.consume(3);
    }

    let mut rdr = csv::Reader::from_reader(reader);
    let cap = if lookback > 0 { lookback } else { 512 };
    let mut x_raw: VecDeque<[f32; 6]> = VecDeque::with_capacity(cap);
    let mut x_dts: VecDeque<NaiveDateTime> = VecDeque::with_capacity(cap);
    let label = path.display().to_string();

    for (idx, rec) in rdr.deserialize::<OhlcvRow>().enumerate() {
        let row = rec?;
        let (vals, dt) = row_to_candle(&row, idx + 1, &label)?;
        if lookback > 0 && x_raw.len() == lookback {
            x_raw.pop_front();
            x_dts.pop_front();
        }
        x_raw.push_back(vals);
        x_dts.push_back(dt);
    }

    Ok((x_raw.into(), x_dts.into()))
}

fn to_stamp(dt: NaiveDateTime) -> [u32; 5] {
    [
        dt.minute(),
        dt.hour(),
        dt.weekday().num_days_from_monday(),
        dt.day(),
        dt.month(),
    ]
}

fn quantile_label(q: f32) -> String {
    let pct = q * 100.0;
    let rounded = pct.round();
    if (pct - rounded).abs() < 1e-4 {
        format!("p{:02}", rounded as u32)
    } else {
        format!("p{}", format!("{pct:.2}").replace('.', "_"))
    }
}

fn build_json_forecast(
    y_dts: &[NaiveDateTime],
    forecast: &SeriesForecast,
    quantiles: &[f32],
    include_std: bool,
    include_samples: bool,
    model_uri: Option<&str>,
) -> Result<JsonForecast> {
    let timestamps: Vec<String> = y_dts
        .iter()
        .map(|dt| dt.format("%Y-%m-%d %H:%M:%S").to_string())
        .collect();
    let mean: Vec<OhlcvPoint> = forecast.mean.iter().copied().map(OhlcvPoint::from).collect();
    let std = if include_std {
        Some(forecast.std().into_iter().map(OhlcvPoint::from).collect())
    } else {
        None
    };
    let q_map = if quantiles.is_empty() {
        None
    } else {
        let mut map = BTreeMap::new();
        for &q in quantiles {
            let pts = forecast
                .quantile(q)?
                .into_iter()
                .map(OhlcvPoint::from)
                .collect();
            map.insert(quantile_label(q), pts);
        }
        Some(map)
    };
    let samples = if include_samples {
        Some(
            forecast
                .samples
                .iter()
                .map(|traj| traj.iter().copied().map(OhlcvPoint::from).collect())
                .collect(),
        )
    } else {
        None
    };
    Ok(JsonForecast {
        model: model_uri.map(str::to_string),
        timestamps,
        mean,
        std,
        quantiles: q_map,
        samples,
    })
}

fn format_forecast(
    y_dts: &[NaiveDateTime],
    forecast: &SeriesForecast,
    format: OutputFormat,
    quantiles: &[f32],
    include_std: bool,
    include_samples: bool,
    model_uri: Option<&str>,
) -> Result<String> {
    match format {
        OutputFormat::Csv => {
            let mut out = String::from("timestamps,open,high,low,close,volume,amount");
            if include_std {
                out.push_str(",open_std,high_std,low_std,close_std,volume_std,amount_std");
            }
            let mut q_tables = Vec::with_capacity(quantiles.len());
            for &q in quantiles {
                let lbl = quantile_label(q);
                for col in ["open", "high", "low", "close", "volume", "amount"] {
                    out.push_str(&format!(",{col}_{lbl}"));
                }
                q_tables.push(forecast.quantile(q)?);
            }
            out.push('\n');

            let std_table = if include_std {
                Some(forecast.std())
            } else {
                None
            };

            for (step, (dt, c)) in y_dts.iter().zip(forecast.mean.iter()).enumerate() {
                out.push_str(&format!(
                    "{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
                    dt.format("%Y-%m-%d %H:%M:%S"),
                    c[0],
                    c[1],
                    c[2],
                    c[3],
                    c[4],
                    c[5]
                ));
                if let Some(ref st) = std_table {
                    let s = st[step];
                    out.push_str(&format!(
                        ",{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
                        s[0], s[1], s[2], s[3], s[4], s[5]
                    ));
                }
                for qt in &q_tables {
                    let qv = qt[step];
                    out.push_str(&format!(
                        ",{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
                        qv[0], qv[1], qv[2], qv[3], qv[4], qv[5]
                    ));
                }
                out.push('\n');
            }
            Ok(out)
        }
        OutputFormat::Json => {
            let payload = build_json_forecast(
                y_dts,
                forecast,
                quantiles,
                include_std,
                include_samples,
                model_uri,
            )?;
            let mut s = serde_json::to_string_pretty(&payload)?;
            s.push('\n');
            Ok(s)
        }
    }
}

struct LoadedSeries {
    stem: String,
    x_raw: Vec<[f32; 6]>,
    x_stamps: Vec<[u32; 5]>,
    y_dts: Vec<NaiveDateTime>,
    y_stamps: Vec<[u32; 5]>,
}

fn effective_lookback(
    lookback: usize,
    max_context: usize,
    pred_len: usize,
    fit_context: bool,
) -> Result<usize> {
    if !fit_context {
        return Ok(lookback);
    }
    ensure!(
        max_context > pred_len,
        "--fit-context requires max_context ({max_context}) > pred_len ({pred_len})"
    );
    let max_lb = max_context - pred_len;
    Ok(if lookback == 0 {
        max_lb
    } else {
        lookback.min(max_lb)
    })
}

fn prepare_series(
    path: &Path,
    lookback: usize,
    pred_len: usize,
    future_timestamps: Option<&Path>,
) -> Result<LoadedSeries> {
    let (x_raw, x_dts) = load_ohlcv_csv(path, lookback)?;
    ensure!(
        x_dts.len() >= 2 || future_timestamps.is_some(),
        "{}: at least 2 historical rows are required to infer candle interval",
        path.display()
    );

    let x_stamps: Vec<[u32; 5]> = x_dts.iter().map(|&dt| to_stamp(dt)).collect();
    let y_dts: Vec<NaiveDateTime> = match future_timestamps {
        Some(p) => load_future_timestamps(p, pred_len)?,
        None => {
            let step = infer_candle_step(&x_dts)?;
            let last_delta = x_dts[x_dts.len() - 1] - x_dts[x_dts.len() - 2];
            if last_delta != step {
                eprintln!(
                    "Warning ({}): last historical delta ({last_delta}) differs from median candle interval ({step}); using median {step}",
                    path.display()
                );
            }
            let last_dt = *x_dts.last().unwrap();
            (1..=pred_len)
                .map(|i| last_dt + step * (i as i32))
                .collect()
        }
    };
    let y_stamps: Vec<[u32; 5]> = y_dts.iter().map(|&dt| to_stamp(dt)).collect();
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("series")
        .to_string();

    Ok(LoadedSeries {
        stem,
        x_raw,
        x_stamps,
        y_dts,
        y_stamps,
    })
}

fn handle_jsonl_request(
    req: &JsonlRequest,
    tok: &tokenizer::KronosTokenizer,
    base: &model::KronosModel,
    cli: &Cli,
    effective_max_context: usize,
    device: &Device,
) -> Result<(JsonForecast, f64)> {
    let pred_len = req.pred_len.unwrap_or(cli.pred_len);
    let max_context = req.max_context.unwrap_or(effective_max_context);
    let fit_context = req.fit_context.unwrap_or(cli.fit_context);
    let lookback = effective_lookback(
        req.lookback.unwrap_or(cli.lookback),
        max_context,
        pred_len,
        fit_context,
    )?;
    let quantiles = req.quantiles.as_deref().unwrap_or(&cli.quantiles);
    for &q in quantiles {
        ensure!(
            q.is_finite() && (0.0..=1.0).contains(&q),
            "invalid quantile {q}: must be in [0.0, 1.0]"
        );
    }

    let (x_raw, x_dts) = match (&req.input_path, &req.candles) {
        (Some(_), Some(_)) => anyhow::bail!("provide either input_path or candles, not both"),
        (None, None) => anyhow::bail!("request must provide either input_path or candles"),
        (Some(p), None) => load_ohlcv_csv(p, lookback)?,
        (None, Some(rows)) => {
            let start = if lookback > 0 && rows.len() > lookback {
                rows.len() - lookback
            } else {
                0
            };
            let mut x = Vec::with_capacity(rows.len() - start);
            let mut dts = Vec::with_capacity(rows.len() - start);
            for (idx, r) in rows[start..].iter().enumerate() {
                let (vals, dt) = row_to_candle(r, start + idx + 1, "candles")?;
                x.push(vals);
                dts.push(dt);
            }
            (x, dts)
        }
    };

    let y_dts = match &req.future_timestamps {
        Some(ts_list) => {
            ensure!(
                ts_list.len() >= pred_len,
                "future_timestamps has {} entries, expected at least pred_len={pred_len}",
                ts_list.len()
            );
            ts_list[..pred_len]
                .iter()
                .map(|s| parse_timestamp(s))
                .collect::<Result<Vec<_>>>()?
        }
        None => {
            ensure!(
                x_dts.len() >= 2,
                "at least 2 historical candles are required when future_timestamps is omitted"
            );
            let step = infer_candle_step(&x_dts)?;
            let last_dt = *x_dts.last().unwrap();
            (1..=pred_len)
                .map(|i| last_dt + step * (i as i32))
                .collect()
        }
    };

    let x_stamps: Vec<[u32; 5]> = x_dts.iter().map(|&dt| to_stamp(dt)).collect();
    let y_stamps: Vec<[u32; 5]> = y_dts.iter().map(|&dt| to_stamp(dt)).collect();

    let params = predictor::PredictParams {
        pred_len,
        max_context,
        clip: req.clip.unwrap_or(cli.clip),
        temperature: req.temperature.unwrap_or(cli.temperature),
        top_k: req.top_k.unwrap_or(cli.top_k),
        top_p: req.top_p.unwrap_or(cli.top_p),
        sample_count: req.sample_count.unwrap_or(cli.sample_count),
        seed: req.seed.or(cli.seed),
        exact_sliding_window: req
            .exact_sliding_window
            .unwrap_or(cli.exact_sliding_window),
    };

    let t0 = Instant::now();
    let mut fc =
        predictor::predict_detailed(tok, base, &x_raw, &x_stamps, &y_stamps, &params, device)?;
    device.synchronize()?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if req.enforce_ohlc.unwrap_or(cli.enforce_ohlc) {
        fc.enforce_ohlc();
    }

    let jf = build_json_forecast(
        &y_dts,
        &fc,
        quantiles,
        req.include_std.unwrap_or(cli.include_std),
        req.include_samples.unwrap_or(cli.include_samples),
        None,
    )?;
    Ok((jf, elapsed_ms))
}

fn serve_jsonl<R: BufRead, W: Write>(
    reader: R,
    mut writer: W,
    tok: &tokenizer::KronosTokenizer,
    base: &model::KronosModel,
    cli: &Cli,
    effective_max_context: usize,
    resolved_model_uri: Option<&str>,
    device: &Device,
) -> Result<()> {
    eprintln!("kronos-rs JSONL worker ready");
    for line in reader.lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<JsonlRequest>(trimmed) {
            Err(e) => JsonlResponse {
                ok: false,
                id: None,
                model: resolved_model_uri.map(str::to_string),
                elapsed_ms: None,
                forecast: None,
                error: Some(format!("invalid JSON request: {e}")),
            },
            Ok(req) => {
                let req_id = req.id.clone();
                match handle_jsonl_request(
                    &req,
                    tok,
                    base,
                    cli,
                    effective_max_context,
                    device,
                ) {
                    Ok((forecast, elapsed_ms)) => JsonlResponse {
                        ok: true,
                        id: req_id,
                        model: resolved_model_uri.map(str::to_string),
                        elapsed_ms: Some(elapsed_ms),
                        forecast: Some(forecast),
                        error: None,
                    },
                    Err(e) => JsonlResponse {
                        ok: false,
                        id: req_id,
                        model: resolved_model_uri.map(str::to_string),
                        elapsed_ms: None,
                        forecast: None,
                        error: Some(format!("{e:#}")),
                    },
                }
            }
        };
        serde_json::to_writer(&mut writer, &resp)?;
        writer.write_all(b"\n")?;
        writer.flush()?;
    }
    Ok(())
}

const DEFAULT_MAX_CPU_THREADS: usize = 4;

fn resolve_cpu_threads(
    cli_threads: Option<usize>,
    env_rayon: Option<&str>,
    available_cores: usize,
) -> Option<usize> {
    if let Some(n) = cli_threads {
        return Some(n);
    }
    if env_rayon.is_some_and(|v| !v.trim().is_empty()) {
        return None;
    }
    Some(available_cores.clamp(1, DEFAULT_MAX_CPU_THREADS))
}

fn configure_cpu_threads(cli_threads: Option<usize>) {
    let env_rayon = std::env::var("RAYON_NUM_THREADS").ok();
    let available_cores = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    if let Some(n) = resolve_cpu_threads(cli_threads, env_rayon.as_deref(), available_cores) {
        // SAFETY: called once at startup in main() before any worker threads or Rayon pool are initialized.
        unsafe {
            std::env::set_var("RAYON_NUM_THREADS", n.to_string());
        }
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    ensure!(cli.batch_size >= 1, "--batch-size must be >= 1");
    if let Some(t) = cli.threads {
        ensure!(t >= 1, "--threads must be >= 1");
    }
    configure_cpu_threads(cli.threads);
    for &q in &cli.quantiles {
        ensure!(
            q.is_finite() && (0.0..=1.0).contains(&q),
            "invalid quantile {q}: must be in [0.0, 1.0]"
        );
    }
    if cli.include_samples && cli.format == OutputFormat::Csv && !cli.serve_jsonl {
        eprintln!(
            "Warning: --include-samples is only emitted with --format json or --serve-jsonl; ignoring in CSV mode"
        );
    }
    if cli.top_k > 0 && cli.top_p < 1.0 {
        eprintln!(
            "Warning: both --top-k ({}) and --top-p ({}) are set; top_k takes precedence (matching PyTorch)",
            cli.top_k, cli.top_p
        );
    }

    let resolved = resolve_runtime_model(&cli)?;
    let device = select_device(cli.device, cli.cuda_device)?;
    let model_dtype = resolved.effective_dtype.to_dtype();
    if device.is_cpu() && model_dtype != DType::F32 {
        eprintln!(
            "Warning: {:?} on CPU may be slow or unsupported; prefer --dtype f32 on CPU",
            model_dtype
        );
    }
    if let Some(ref uri) = resolved.pinned_uri {
        eprintln!(
            "Model URI: {} (native: {})",
            uri,
            resolved.native_repo.as_deref().unwrap_or("local")
        );
    }
    if let Some(ref hint) = resolved.hint {
        eprintln!("Note: {hint}");
    }
    if device.is_cpu() {
        eprintln!(
            "Device: {:?} | Threads: {} | Backbone dtype: {:?} | max_context: {}",
            device,
            candle_core::utils::get_num_threads(),
            model_dtype,
            resolved.effective_max_context
        );
    } else {
        eprintln!(
            "Device: {:?} | Backbone dtype: {:?} | max_context: {}",
            device, model_dtype, resolved.effective_max_context
        );
    }

    let resolved_model_uri = resolved.pinned_uri.as_ref().map(ToString::to_string);

    let tok_cfg: tokenizer::TokenizerConfig = serde_json::from_str(
        &fs::read_to_string(&resolved.tok_cfg_path)
            .with_context(|| format!("failed to read {}", resolved.tok_cfg_path.display()))?,
    )?;
    let base_cfg: model::KronosConfig = serde_json::from_str(
        &fs::read_to_string(&resolved.base_cfg_path)
            .with_context(|| format!("failed to read {}", resolved.base_cfg_path.display()))?,
    )?;

    // Keep tokenizer in F32 to preserve BSQ L2 normalization precision
    let vb_tok = unsafe {
        VarBuilder::from_mmaped_safetensors(&[resolved.tok_weights_path], DType::F32, &device)?
    };
    let vb_base = unsafe {
        VarBuilder::from_mmaped_safetensors(&[resolved.base_weights_path], model_dtype, &device)?
    };

    let tok = tokenizer::KronosTokenizer::load(&tok_cfg, vb_tok)?;
    let base = model::KronosModel::load(&base_cfg, vb_base)?;

    if cli.serve_jsonl {
        let stdin = io::stdin();
        let stdout = io::stdout();
        return serve_jsonl(
            stdin.lock(),
            stdout.lock(),
            &tok,
            &base,
            &cli,
            resolved.effective_max_context,
            resolved_model_uri.as_deref(),
            &device,
        );
    }

    let params = predictor::PredictParams {
        pred_len: cli.pred_len,
        max_context: resolved.effective_max_context,
        clip: cli.clip,
        temperature: cli.temperature,
        top_k: cli.top_k,
        top_p: cli.top_p,
        sample_count: cli.sample_count,
        seed: cli.seed,
        exact_sliding_window: cli.exact_sliding_window,
    };

    let lookback = effective_lookback(
        cli.lookback,
        resolved.effective_max_context,
        cli.pred_len,
        cli.fit_context,
    )?;
    if cli.fit_context && lookback != cli.lookback && !cli.serve_jsonl {
        eprintln!(
            "Note: --fit-context capped lookback from {} to {} (max_context={} - pred_len={})",
            cli.lookback, lookback, resolved.effective_max_context, cli.pred_len
        );
    }

    if let Some(batch_dir) = &cli.batch_dir {
        let out_dir = cli
            .output_dir
            .as_ref()
            .context("--output-dir is required with --batch-dir")?;
        fs::create_dir_all(out_dir)
            .with_context(|| format!("failed to create output dir {}", out_dir.display()))?;

        let mut csv_files: Vec<PathBuf> = fs::read_dir(batch_dir)
            .with_context(|| format!("failed to read batch dir {}", batch_dir.display()))?
            .filter_map(|e| e.ok().map(|ent| ent.path()))
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("csv"))
            })
            .collect();
        csv_files.sort();
        ensure!(
            !csv_files.is_empty(),
            "no .csv files found in {}",
            batch_dir.display()
        );

        let mut by_len: BTreeMap<usize, Vec<LoadedSeries>> = BTreeMap::new();
        for path in &csv_files {
            let loaded = prepare_series(
                path,
                lookback,
                cli.pred_len,
                cli.future_timestamps.as_deref(),
            )?;
            by_len.entry(loaded.x_raw.len()).or_default().push(loaded);
        }

        let ext = match cli.format {
            OutputFormat::Csv => "csv",
            OutputFormat::Json => "json",
        };
        let t0 = Instant::now();
        let mut total_batches = 0usize;

        for group in by_len.values() {
            for chunk in group.chunks(cli.batch_size) {
                let inputs: Vec<SeriesInput<'_>> = chunk
                    .iter()
                    .map(|s| SeriesInput {
                        x_raw: &s.x_raw,
                        x_stamps: &s.x_stamps,
                        y_stamps: &s.y_stamps,
                    })
                    .collect();
                let mut forecasts =
                    predictor::predict_batch_detailed(&tok, &base, &inputs, &params, &device)?;
                total_batches += 1;

                for (series, fc) in chunk.iter().zip(forecasts.iter_mut()) {
                    if cli.enforce_ohlc {
                        fc.enforce_ohlc();
                    }
                    let rendered = format_forecast(
                        &series.y_dts,
                        fc,
                        cli.format,
                        &cli.quantiles,
                        cli.include_std,
                        cli.include_samples,
                        resolved_model_uri.as_deref(),
                    )?;
                    let out_path = out_dir.join(format!("{}_forecast.{ext}", series.stem));
                    fs::write(&out_path, rendered)?;
                }
            }
        }
        device.synchronize()?;
        eprintln!(
            "Batch forecasted {} series across {} batch(es) (pred_len={}, sample_count={}, dtype={:?}) in {:?}",
            csv_files.len(),
            total_batches,
            cli.pred_len,
            cli.sample_count,
            model_dtype,
            t0.elapsed()
        );
        return Ok(());
    }

    let input_path = cli.input.as_ref().expect("clap enforces --input");
    let loaded = prepare_series(
        input_path,
        lookback,
        cli.pred_len,
        cli.future_timestamps.as_deref(),
    )?;

    let t0 = Instant::now();
    let mut forecast = predictor::predict_detailed(
        &tok,
        &base,
        &loaded.x_raw,
        &loaded.x_stamps,
        &loaded.y_stamps,
        &params,
        &device,
    )?;
    device.synchronize()?;
    if cli.enforce_ohlc {
        forecast.enforce_ohlc();
    }
    eprintln!(
        "Forecasted {} candles (lookback={}, sample_count={}, dtype={:?}) in {:?}",
        cli.pred_len,
        loaded.x_raw.len(),
        cli.sample_count,
        model_dtype,
        t0.elapsed()
    );

    let out_buf = format_forecast(
        &loaded.y_dts,
        &forecast,
        cli.format,
        &cli.quantiles,
        cli.include_std,
        cli.include_samples,
        resolved_model_uri.as_deref(),
    )?;

    match cli.output {
        Some(path) => fs::write(path, out_buf)?,
        None => io::stdout().write_all(out_buf.as_bytes())?,
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn parse_timestamp_variants() -> Result<()> {
        assert_eq!(
            parse_timestamp("2025-03-15 09:30:00")?,
            NaiveDate::from_ymd_opt(2025, 3, 15)
                .unwrap()
                .and_hms_opt(9, 30, 0)
                .unwrap()
        );
        assert_eq!(
            parse_timestamp("2025-03-15T09:30:00.123")?,
            NaiveDate::from_ymd_opt(2025, 3, 15)
                .unwrap()
                .and_hms_milli_opt(9, 30, 0, 123)
                .unwrap()
        );
        assert_eq!(
            parse_timestamp("2025-03-15T09:30:00Z")?,
            NaiveDate::from_ymd_opt(2025, 3, 15)
                .unwrap()
                .and_hms_opt(9, 30, 0)
                .unwrap()
        );
        assert_eq!(
            parse_timestamp("2025-03-15 11:30:00+02:00")?,
            NaiveDate::from_ymd_opt(2025, 3, 15)
                .unwrap()
                .and_hms_opt(9, 30, 0)
                .unwrap()
        );
        assert!(parse_timestamp("not-a-timestamp").is_err());
        Ok(())
    }

    #[test]
    fn load_future_timestamps_handles_quotes_bom_and_header() -> Result<()> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("kronos_ts_test_{nanos}.csv"));
        let content =
            "\u{feff}timestamps,note\n\"2025-01-01 09:30:00\",a\n\"2025-01-01 09:35:00\",b\n";
        fs::write(&path, content)?;

        let dts = load_future_timestamps(&path, 2)?;
        assert_eq!(dts.len(), 2);
        assert!(load_future_timestamps(&path, 3).is_err());
        let _ = fs::remove_file(&path);
        Ok(())
    }

    #[test]
    fn infer_candle_step_uses_median_ignoring_weekend_gap() -> Result<()> {
        let base = parse_timestamp("2025-01-03 16:00:00")?;
        let dts = vec![
            base,
            base + TimeDelta::minutes(5),
            base + TimeDelta::minutes(10),
            base + TimeDelta::minutes(15),
            base + TimeDelta::days(2),
        ];
        assert_eq!(infer_candle_step(&dts)?, TimeDelta::minutes(5));

        let non_inc = vec![base, base];
        assert!(infer_candle_step(&non_inc).is_err());
        Ok(())
    }

    #[test]
    fn load_ohlcv_csv_streaming_lookback_and_bom() -> Result<()> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("kronos_stream_test_{nanos}.csv"));
        let content = "\u{feff}timestamps,open,high,low,close,volume,amount\n\
            2025-01-01 09:30:00,1,2,0.5,1.5,10,15\n\
            2025-01-01 09:35:00,2,3,1.5,2.5,20,50\n\
            2025-01-01 09:40:00,3,4,2.5,3.5,30,105\n\
            2025-01-01 09:45:00,4,5,3.5,4.5,40,180\n";
        fs::write(&path, content)?;

        let (x, dts) = load_ohlcv_csv(&path, 2)?;
        assert_eq!(x.len(), 2);
        assert_eq!(dts.len(), 2);
        assert_eq!(x[0][0], 3.0);
        assert_eq!(x[1][0], 4.0);

        fs::write(
            &path,
            "timestamps,open,high,low,close\n2025-01-01 09:30:00,1,NaN,0.5,1.5\n",
        )?;
        assert!(load_ohlcv_csv(&path, 2).is_err());
        let _ = fs::remove_file(&path);
        Ok(())
    }

    #[test]
    fn format_forecast_csv_default_and_quantiles_and_json() -> Result<()> {
        let y_dts = vec![parse_timestamp("2025-01-01 09:30:00")?];
        let forecast = SeriesForecast {
            mean: vec![[10.0, 11.0, 9.0, 10.5, 100.0, 1000.0]],
            samples: vec![
                vec![[9.0, 10.0, 8.0, 9.5, 90.0, 900.0]],
                vec![[11.0, 12.0, 10.0, 11.5, 110.0, 1100.0]],
            ],
        };

        let default_csv =
            format_forecast(&y_dts, &forecast, OutputFormat::Csv, &[], false, false, None)?;
        let lines: Vec<&str> = default_csv.lines().collect();
        assert_eq!(lines[0], "timestamps,open,high,low,close,volume,amount");
        assert!(lines[1].starts_with("2025-01-01 09:30:00,10.000000,"));

        let rich_csv = format_forecast(
            &y_dts,
            &forecast,
            OutputFormat::Csv,
            &[0.1, 0.9],
            true,
            false,
            None,
        )?;
        let rich_header = rich_csv.lines().next().unwrap();
        assert!(rich_header.contains("open_std"));
        assert!(rich_header.contains("close_p10"));
        assert!(rich_header.contains("close_p90"));

        let json_str = format_forecast(
            &y_dts,
            &forecast,
            OutputFormat::Json,
            &[0.5],
            true,
            true,
            Some("model:neoquasar/timeseries/core-finance-open:1@local"),
        )?;
        let parsed: serde_json::Value = serde_json::from_str(&json_str)?;
        assert_eq!(
            parsed["model"],
            "model:neoquasar/timeseries/core-finance-open:1@local"
        );
        assert_eq!(parsed["timestamps"][0], "2025-01-01 09:30:00");
        assert!(parsed["std"].is_array());
        assert!(parsed["quantiles"]["p50"].is_array());
        assert_eq!(parsed["samples"].as_array().unwrap().len(), 2);

        let json_no_model =
            format_forecast(&y_dts, &forecast, OutputFormat::Json, &[], false, false, None)?;
        let parsed_no_model: serde_json::Value = serde_json::from_str(&json_no_model)?;
        assert!(parsed_no_model.get("model").is_none());
        Ok(())
    }

    #[test]
    fn jsonl_request_parses_inline_candles_and_overrides() -> Result<()> {
        let raw = r#"{"id":7,"candles":[{"timestamp":"2025-01-01 09:30:00","open":10,"high":11,"low":9,"close":10.5},{"timestamp":"2025-01-01 09:35:00","open":10.5,"high":11.5,"low":10,"close":11}],"pred_len":4,"temperature":0.0,"quantiles":[0.1,0.9],"enforce_ohlc":true}"#;
        let req: JsonlRequest = serde_json::from_str(raw)?;
        assert_eq!(req.id, Some(serde_json::json!(7)));
        assert_eq!(req.candles.as_ref().unwrap().len(), 2);
        assert_eq!(req.pred_len, Some(4));
        assert_eq!(req.temperature, Some(0.0));
        assert_eq!(req.quantiles, Some(vec![0.1, 0.9]));
        assert_eq!(req.enforce_ohlc, Some(true));
        Ok(())
    }

    #[test]
    fn jsonl_error_response_serialization() -> Result<()> {
        let resp = JsonlResponse {
            ok: false,
            id: Some(serde_json::json!("req-42")),
            model: None,
            elapsed_ms: None,
            forecast: None,
            error: Some("bad input".to_string()),
        };
        let line = serde_json::to_string(&resp)?;
        assert!(line.contains("\"ok\":false"));
        assert!(line.contains("\"id\":\"req-42\""));
        assert!(!line.contains("\"model\""));
        assert!(line.contains("\"error\":\"bad input\""));
        assert!(!line.contains("\"forecast\""));

        let resp_with_model = JsonlResponse {
            ok: false,
            id: Some(serde_json::json!(1)),
            model: Some("model:neoquasar/timeseries/core-finance-open:1@local".to_string()),
            elapsed_ms: None,
            forecast: None,
            error: Some("err".to_string()),
        };
        let line2 = serde_json::to_string(&resp_with_model)?;
        assert!(line2.contains("\"model\":\"model:neoquasar/timeseries/core-finance-open:1@local\""));
        Ok(())
    }

    #[test]
    fn model_uri_plan_resolves_dtype_and_max_context() -> Result<()> {
        let mini = resolve_cli_model_plan(
            "model:neoquasar/timeseries/nano-finance-open/bf16@local",
            None,
            None,
            None,
        )?;
        assert_eq!(
            mini.pinned_uri.to_string(),
            "model:neoquasar/timeseries/nano-finance-open/bf16:1@local"
        );
        assert_eq!(mini.effective_dtype, Precision::Bf16);
        assert_eq!(mini.effective_max_context, 2048);

        let base_override = resolve_cli_model_plan(
            "model:neoquasar/timeseries/core-finance-open@local",
            None,
            Some(Precision::F16),
            Some(256),
        )?;
        assert_eq!(
            base_override.pinned_uri.to_string(),
            "model:neoquasar/timeseries/core-finance-open/fp16:1@local"
        );
        assert_eq!(base_override.effective_dtype, Precision::F16);
        assert_eq!(base_override.effective_max_context, 256);

        assert!(resolve_cli_model_plan(
            "model:neoquasar/timeseries/core-finance-open/bf16@local",
            None,
            Some(Precision::F32),
            None,
        )
        .is_err());

        assert!(resolve_cli_model_plan(
            "model:neoquasar/timeseries/core-finance-open/q4@local",
            None,
            None,
            None,
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn effective_lookback_respects_fit_context() -> Result<()> {
        assert_eq!(effective_lookback(512, 512, 24, false)?, 512);
        assert_eq!(effective_lookback(512, 512, 24, true)?, 488);
        assert_eq!(effective_lookback(0, 512, 24, true)?, 488);
        assert_eq!(effective_lookback(200, 512, 24, true)?, 200);
        assert!(effective_lookback(512, 24, 24, true).is_err());
        Ok(())
    }

    #[test]
    fn resolve_cpu_threads_respects_cli_env_and_cap() {
        // Explicit CLI flag overrides RAYON_NUM_THREADS and cap
        assert_eq!(resolve_cpu_threads(Some(8), Some("2"), 32), Some(8));
        assert_eq!(resolve_cpu_threads(Some(1), None, 32), Some(1));

        // Existing non-empty RAYON_NUM_THREADS is preserved when CLI flag is absent
        assert_eq!(resolve_cpu_threads(None, Some("2"), 32), None);
        assert_eq!(resolve_cpu_threads(None, Some("16"), 32), None);

        // Empty/whitespace RAYON_NUM_THREADS falls back to default cap
        assert_eq!(resolve_cpu_threads(None, Some(""), 32), Some(4));
        assert_eq!(resolve_cpu_threads(None, Some("  "), 2), Some(2));

        // Default caps at 4 for large hosts and preserves smaller counts
        assert_eq!(resolve_cpu_threads(None, None, 32), Some(4));
        assert_eq!(resolve_cpu_threads(None, None, 16), Some(4));
        assert_eq!(resolve_cpu_threads(None, None, 4), Some(4));
        assert_eq!(resolve_cpu_threads(None, None, 2), Some(2));
        assert_eq!(resolve_cpu_threads(None, None, 1), Some(1));

        // Zero cores clamps safely to 1
        assert_eq!(resolve_cpu_threads(None, None, 0), Some(1));
    }
}
