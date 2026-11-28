use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;
use kronos_rs::model::{KronosConfig, KronosModel};
use kronos_rs::tokenizer::{KronosTokenizer, TokenizerConfig};
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

#[derive(Deserialize)]
struct FullConfig {
    tokenizer: TokenizerConfig,
    model: KronosConfig,
}

fn select_device(mode: &str) -> candle_core::Result<Device> {
    match mode {
        "cpu" => Ok(Device::Cpu),
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                Device::new_cuda(0)
            }
            #[cfg(not(feature = "cuda"))]
            {
                Err(candle_core::Error::Msg(
                    "binary compiled without `cuda` feature".into(),
                ))
            }
        }
        "metal" => {
            #[cfg(feature = "metal")]
            {
                Device::new_metal(0)
            }
            #[cfg(not(feature = "metal"))]
            {
                Err(candle_core::Error::Msg(
                    "binary compiled without `metal` feature".into(),
                ))
            }
        }
        _ => {
            #[cfg(feature = "cuda")]
            {
                if let Ok(dev) = Device::new_cuda(0) {
                    return Ok(dev);
                }
            }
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

fn max_abs_diff(a: &Tensor, b: &Tensor) -> candle_core::Result<f64> {
    let diff = a.sub(b)?.abs()?.flatten_all()?.to_vec1::<f32>()?;
    Ok(diff.into_iter().fold(0.0f64, |acc, v| acc.max(v as f64)))
}

fn token_match_rate(a: &Tensor, b: &Tensor) -> candle_core::Result<f64> {
    let va = a.flatten_all()?.to_vec1::<u32>()?;
    let vb = b.flatten_all()?.to_vec1::<u32>()?;
    let total = va.len().max(1);
    let matches = va
        .iter()
        .zip(vb.iter())
        .filter(|(x, y)| x == y)
        .count();
    Ok((matches as f64 / total as f64) * 100.0)
}

fn main() -> anyhow::Result<()> {
    let dev_arg = std::env::args()
        .skip_while(|a| a != "--device")
        .nth(1)
        .unwrap_or_else(|| "auto".to_string());
    let device = select_device(&dev_arg)?;
    println!("Active device: {:?}", device);

    let cfg_path = PathBuf::from("models/config.json");
    let cfg: FullConfig = if cfg_path.exists() {
        serde_json::from_str(&fs::read_to_string(&cfg_path)?)?
    } else {
        FullConfig {
            tokenizer: serde_json::from_str(&fs::read_to_string("models/tokenizer/config.json")?)?,
            model: serde_json::from_str(&fs::read_to_string("models/base/config.json")?)?,
        }
    };

    let vb_tok = unsafe {
        VarBuilder::from_mmaped_safetensors(
            &["models/tokenizer/model.safetensors"],
            candle_core::DType::F32,
            &device,
        )?
    };
    let vb_base = unsafe {
        VarBuilder::from_mmaped_safetensors(
            &["models/base/model.safetensors"],
            candle_core::DType::F32,
            &device,
        )?
    };

    let tok = KronosTokenizer::load(&cfg.tokenizer, vb_tok)?;
    let base = KronosModel::load(&cfg.model, vb_base)?;

    let refs: HashMap<String, Tensor> =
        candle_core::safetensors::load("scripts/ref_tensors/ref.safetensors", &device)?;

    let x = &refs["x"];
    let stamps = &refs["time_stamps"];

    let (s1_ids, s2_ids) = tok.encode(x)?;
    let hidden = base.forward_backbone(&s1_ids, &s2_ids, stamps)?;
    let logits_s1 = base.decode_s1(&hidden)?;
    let pred_s1 = logits_s1.argmax(candle_core::D::Minus1)?;
    let logits_s2 = base.decode_s2(&hidden, &pred_s1)?;
    let pred_s2 = logits_s2.argmax(candle_core::D::Minus1)?;
    let recon = tok.decode(&pred_s1, &pred_s2)?;

    let s1_match = token_match_rate(&s1_ids, &refs["s1_ids"])?;
    let s2_match = token_match_rate(&s2_ids, &refs["s2_ids"])?;
    let pred_s1_match = token_match_rate(&pred_s1, &refs["pred_s1"])?;
    let pred_s2_match = token_match_rate(&pred_s2, &refs["pred_s2"])?;
    let logits_s1_diff = max_abs_diff(&logits_s1, &refs["logits_s1"])?;
    let logits_s2_diff = max_abs_diff(&logits_s2, &refs["logits_s2"])?;
    let recon_diff = max_abs_diff(&recon, &refs["recon"])?;

    println!("s1_ids match:     {s1_match:.2}%");
    println!("s2_ids match:     {s2_match:.2}%");
    println!("pred_s1 match:    {pred_s1_match:.2}%");
    println!("pred_s2 match:    {pred_s2_match:.2}%");
    println!("logits_s1 diff:   {logits_s1_diff:.6e}");
    println!("logits_s2 diff:   {logits_s2_diff:.6e}");
    println!("recon diff:       {recon_diff:.6e}");

    anyhow::ensure!(s1_match == 100.0, "s1_ids match < 100%: {s1_match}");
    anyhow::ensure!(s2_match == 100.0, "s2_ids match < 100%: {s2_match}");
    anyhow::ensure!(pred_s1_match == 100.0, "pred_s1 match < 100%: {pred_s1_match}");
    anyhow::ensure!(pred_s2_match == 100.0, "pred_s2 match < 100%: {pred_s2_match}");
    anyhow::ensure!(logits_s1_diff < 1e-4, "logits_s1 diff too high: {logits_s1_diff}");
    anyhow::ensure!(logits_s2_diff < 1e-4, "logits_s2 diff too high: {logits_s2_diff}");
    anyhow::ensure!(recon_diff < 1e-4, "recon diff too high: {recon_diff}");

    // Cached vs uncached multi-step parity check (prefill 10 + 6 incremental steps)
    let seq_len = s1_ids.dim(1)?;
    let prefill_len = 10usize;
    let mut cache = base.new_cache(512);
    let h_pre = base.forward_backbone_cached(
        &s1_ids.narrow(1, 0, prefill_len)?,
        &s2_ids.narrow(1, 0, prefill_len)?,
        &stamps.narrow(1, 0, prefill_len)?,
        &mut cache,
    )?;
    let mut h_steps = vec![h_pre];
    for pos in prefill_len..seq_len {
        h_steps.push(base.forward_backbone_cached(
            &s1_ids.narrow(1, pos, 1)?,
            &s2_ids.narrow(1, pos, 1)?,
            &stamps.narrow(1, pos, 1)?,
            &mut cache,
        )?);
    }
    let h_refs: Vec<&Tensor> = h_steps.iter().collect();
    let hidden_cached = Tensor::cat(&h_refs, 1)?;
    let cached_hidden_diff = max_abs_diff(&hidden, &hidden_cached)?;
    let h_last_cached = hidden_cached.narrow(1, seq_len - 1, 1)?.contiguous()?;
    let h_last_uncached = hidden.narrow(1, seq_len - 1, 1)?.contiguous()?;
    let s1_last = pred_s1.narrow(1, seq_len - 1, 1)?;
    let logits_s2_cached = base.decode_s2_cached(&h_last_cached, &s1_last, &cache)?;
    let logits_s2_last = base.decode_s2_last(&hidden, &h_last_uncached, &s1_last)?;
    let cached_s2_diff = max_abs_diff(&logits_s2_last, &logits_s2_cached)?;
    println!("cached hidden diff: {cached_hidden_diff:.6e}");
    println!("cached s2 diff:     {cached_s2_diff:.6e}");
    anyhow::ensure!(cached_hidden_diff < 1e-4, "cached hidden diff too high: {cached_hidden_diff}");
    anyhow::ensure!(cached_s2_diff < 1e-4, "cached s2 diff too high: {cached_s2_diff}");

    Ok(())
}
