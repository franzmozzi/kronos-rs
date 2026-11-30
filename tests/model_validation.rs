use candle_core::{D, DType, Device, Tensor};
use candle_nn::VarBuilder;
use kronos_rs::model::{KronosConfig, KronosModel};
use kronos_rs::predictor::{
    PredictParams, SeriesInput, predict, predict_batch, predict_batch_detailed,
};
use kronos_rs::tokenizer::{KronosTokenizer, TokenizerConfig};
use std::collections::HashMap;
use std::fs;
use std::sync::Mutex;

static MODEL_LOCK: Mutex<()> = Mutex::new(());

fn test_device() -> Device {
    #[cfg(feature = "cuda")]
    {
        if let Ok(dev) = Device::new_cuda(0) {
            return dev;
        }
    }
    Device::Cpu
}

fn load_configs() -> anyhow::Result<(TokenizerConfig, KronosConfig)> {
    let tok_cfg: TokenizerConfig =
        serde_json::from_str(&fs::read_to_string("models/tokenizer/config.json")?)?;
    let base_cfg: KronosConfig =
        serde_json::from_str(&fs::read_to_string("models/base/config.json")?)?;
    Ok((tok_cfg, base_cfg))
}

fn load_models(
    model_dtype: DType,
    device: &Device,
) -> anyhow::Result<(KronosTokenizer, KronosModel)> {
    let (tok_cfg, base_cfg) = load_configs()?;
    let vb_tok = unsafe {
        VarBuilder::from_mmaped_safetensors(
            &["models/tokenizer/model.safetensors"],
            DType::F32,
            device,
        )?
    };
    let vb_base = unsafe {
        VarBuilder::from_mmaped_safetensors(
            &["models/base/model.safetensors"],
            model_dtype,
            device,
        )?
    };
    let tok = KronosTokenizer::load(&tok_cfg, vb_tok)?;
    let base = KronosModel::load(&base_cfg, vb_base)?;
    Ok((tok, base))
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> anyhow::Result<f64> {
    let diff = a
        .to_dtype(DType::F32)?
        .sub(&b.to_dtype(DType::F32)?)?
        .abs()?
        .flatten_all()?
        .to_vec1::<f32>()?;
    Ok(diff.into_iter().fold(0.0f64, |acc, v| acc.max(v as f64)))
}

fn token_match_rate(a: &Tensor, b: &Tensor) -> anyhow::Result<f64> {
    let va = a.flatten_all()?.to_vec1::<u32>()?;
    let vb = b.flatten_all()?.to_vec1::<u32>()?;
    let total = va.len().max(1);
    let matches = va.iter().zip(vb.iter()).filter(|(x, y)| x == y).count();
    Ok((matches as f64 / total as f64) * 100.0)
}

fn make_synthetic_series(len: usize) -> (Vec<[f32; 6]>, Vec<[u32; 5]>) {
    let mut x = Vec::with_capacity(len);
    let mut stamps = Vec::with_capacity(len);
    for i in 0..len {
        let base = 100.0 + (i as f32) * 0.25 + ((i % 5) as f32 - 2.0) * 0.1;
        x.push([base, base + 0.5, base - 0.5, base + 0.1, 1000.0 + i as f32 * 10.0, 100000.0]);
        stamps.push([((i * 5) % 60) as u32, (9 + (i * 5) / 60) as u32 % 24, 2, 15, 6]);
    }
    (x, stamps)
}

#[test]
fn ref_safetensors_parity_f32() -> anyhow::Result<()> {
    let _guard = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let device = test_device();
    let (tok, base) = load_models(DType::F32, &device)?;
    let refs: HashMap<String, Tensor> =
        candle_core::safetensors::load("scripts/ref_tensors/ref.safetensors", &device)?;

    let x = &refs["x"];
    let stamps = &refs["time_stamps"];

    let (s1_ids, s2_ids) = tok.encode(x)?;
    let hidden = base.forward_backbone(&s1_ids, &s2_ids, stamps)?;
    let logits_s1 = base.decode_s1(&hidden)?;
    let pred_s1 = logits_s1.argmax(D::Minus1)?;
    let logits_s2 = base.decode_s2(&hidden, &pred_s1)?;
    let pred_s2 = logits_s2.argmax(D::Minus1)?;
    let recon = tok.decode(&pred_s1, &pred_s2)?;

    assert_eq!(token_match_rate(&s1_ids, &refs["s1_ids"])?, 100.0);
    assert_eq!(token_match_rate(&s2_ids, &refs["s2_ids"])?, 100.0);
    assert_eq!(token_match_rate(&pred_s1, &refs["pred_s1"])?, 100.0);
    assert_eq!(token_match_rate(&pred_s2, &refs["pred_s2"])?, 100.0);
    assert!(max_abs_diff(&logits_s1, &refs["logits_s1"])? < 1e-4);
    assert!(max_abs_diff(&logits_s2, &refs["logits_s2"])? < 1e-4);
    assert!(max_abs_diff(&recon, &refs["recon"])? < 1e-4);
    Ok(())
}

#[test]
fn cached_matches_uncached_multistep_f32() -> anyhow::Result<()> {
    let _guard = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let device = test_device();
    let (_, base) = load_models(DType::F32, &device)?;
    let refs: HashMap<String, Tensor> =
        candle_core::safetensors::load("scripts/ref_tensors/ref.safetensors", &device)?;

    let s1_ids = &refs["s1_ids"];
    let s2_ids = &refs["s2_ids"];
    let stamps = &refs["time_stamps"];
    let seq_len = s1_ids.dim(1)?;
    let prefill_len = 10usize;

    let hidden_uncached = base.forward_backbone(s1_ids, s2_ids, stamps)?;
    let logits_s1_uncached = base.decode_s1(&hidden_uncached)?;
    let pred_s1_uncached = logits_s1_uncached.argmax(D::Minus1)?;

    let mut cache = base.new_cache(512);
    let h_pre = base.forward_backbone_cached(
        &s1_ids.narrow(1, 0, prefill_len)?,
        &s2_ids.narrow(1, 0, prefill_len)?,
        &stamps.narrow(1, 0, prefill_len)?,
        &mut cache,
    )?;
    let mut h_steps = vec![h_pre];
    for pos in prefill_len..seq_len {
        let h_step = base.forward_backbone_cached(
            &s1_ids.narrow(1, pos, 1)?,
            &s2_ids.narrow(1, pos, 1)?,
            &stamps.narrow(1, pos, 1)?,
            &mut cache,
        )?;
        h_steps.push(h_step);
    }
    let h_refs: Vec<&Tensor> = h_steps.iter().collect();
    let hidden_cached = Tensor::cat(&h_refs, 1)?;

    assert!(max_abs_diff(&hidden_uncached, &hidden_cached)? < 1e-4);

    let h_last_cached = hidden_cached.narrow(1, seq_len - 1, 1)?.contiguous()?;
    let logits_s1_last_cached = base.decode_s1(&h_last_cached.squeeze(1)?)?;
    let logits_s1_last_uncached = logits_s1_uncached.narrow(1, seq_len - 1, 1)?.squeeze(1)?;
    assert!(max_abs_diff(&logits_s1_last_uncached, &logits_s1_last_cached)? < 1e-4);

    let h_last_uncached = hidden_uncached.narrow(1, seq_len - 1, 1)?.contiguous()?;
    let s1_last = pred_s1_uncached.narrow(1, seq_len - 1, 1)?;
    let logits_s2_last_cached = base.decode_s2_cached(&h_last_cached, &s1_last, &cache)?;
    let logits_s2_last_uncached = base.decode_s2_last(&hidden_uncached, &h_last_uncached, &s1_last)?;
    assert!(max_abs_diff(&logits_s2_last_uncached, &logits_s2_last_cached)? < 1e-4);
    Ok(())
}

#[test]
fn exact_sliding_window_matches_uncached_reference() -> anyhow::Result<()> {
    let _guard = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let device = test_device();
    let (tok, base) = load_models(DType::F32, &device)?;

    let init_len = 16usize;
    let pred_len = 6usize;
    let max_context = 12usize;
    let (x_raw, x_stamps) = make_synthetic_series(init_len);
    let (_, all_future_stamps) = make_synthetic_series(init_len + pred_len);
    let y_stamps = all_future_stamps[init_len..].to_vec();

    let params_exact = PredictParams {
        pred_len,
        max_context,
        clip: 5.0,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        sample_count: 1,
        seed: Some(1),
        exact_sliding_window: true,
    };
    let preds_exact = predict(&tok, &base, &x_raw, &x_stamps, &y_stamps, &params_exact, &device)?;

    // Manual uncached reference over sliding window [current - max_context .. current]
    let mut mean_f64 = [0.0f64; 6];
    for row in &x_raw {
        for c in 0..6 {
            mean_f64[c] += row[c] as f64;
        }
    }
    for m in &mut mean_f64 {
        *m /= init_len as f64;
    }
    let mut std_f64 = [0.0f64; 6];
    for row in &x_raw {
        for c in 0..6 {
            let d = row[c] as f64 - mean_f64[c];
            std_f64[c] += d * d;
        }
    }
    for s in &mut std_f64 {
        *s = (*s / init_len as f64).sqrt();
    }
    let mean: [f32; 6] = mean_f64.map(|v| v as f32);
    let std: [f32; 6] = std_f64.map(|v| v as f32);

    let mut x_norm = Vec::with_capacity(init_len * 6);
    for row in &x_raw {
        for c in 0..6 {
            x_norm.push(((row[c] - mean[c]) / (std[c] + 1e-5)).clamp(-5.0, 5.0));
        }
    }
    let x_tensor = Tensor::from_vec(x_norm, (1, init_len, 6), &device)?;
    let (s1_init_t, s2_init_t) = tok.encode(&x_tensor)?;
    let mut all_s1 = s1_init_t.squeeze(0)?.to_vec1::<u32>()?;
    let mut all_s2 = s2_init_t.squeeze(0)?.to_vec1::<u32>()?;

    let mut stamps_flat = Vec::with_capacity((init_len + pred_len) * 5);
    for st in x_stamps.iter().chain(y_stamps.iter()) {
        stamps_flat.extend_from_slice(st);
    }
    let full_stamp = Tensor::from_vec(stamps_flat, (1, init_len + pred_len, 5), &device)?;

    for i in 0..pred_len {
        let cur = init_len + i;
        let start = cur.saturating_sub(max_context);
        let win = cur - start;
        let s1_t = Tensor::from_vec(all_s1[start..cur].to_vec(), (1, win), &device)?;
        let s2_t = Tensor::from_vec(all_s2[start..cur].to_vec(), (1, win), &device)?;
        let st_t = full_stamp.narrow(1, start, win)?.contiguous()?;
        let hidden = base.forward_backbone(&s1_t, &s2_t, &st_t)?;
        let h_last = hidden.narrow(1, win - 1, 1)?.contiguous()?;
        let next_s1 = base
            .decode_s1(&h_last.squeeze(1)?)?
            .argmax(D::Minus1)?
            .to_vec1::<u32>()?[0];
        let s1_last = Tensor::from_vec(vec![next_s1], (1, 1), &device)?;
        let next_s2 = base
            .decode_s2_last(&hidden, &h_last, &s1_last)?
            .argmax(D::Minus1)?
            .to_vec1::<u32>()?[0];
        all_s1.push(next_s1);
        all_s2.push(next_s2);
    }

    let total_len = init_len + pred_len;
    let dec_start = total_len.saturating_sub(max_context);
    let dec_len = total_len - dec_start;
    let dec_s1 = Tensor::from_vec(all_s1[dec_start..total_len].to_vec(), (1, dec_len), &device)?;
    let dec_s2 = Tensor::from_vec(all_s2[dec_start..total_len].to_vec(), (1, dec_len), &device)?;
    let decoded = tok
        .decode(&dec_s1, &dec_s2)?
        .narrow(1, dec_len - pred_len, pred_len)?
        .squeeze(0)?
        .to_vec2::<f32>()?;

    for (step, (got, exp_norm)) in preds_exact.iter().zip(decoded.iter()).enumerate() {
        for c in 0..6 {
            let exp = exp_norm[c] * (std[c] + 1e-5) + mean[c];
            let diff = (got[c] - exp).abs();
            assert!(diff < 1e-4, "step {step} col {c} diff={diff}");
        }
    }

    // Also smoke-test the rolling KV-cache path when exact_sliding_window = false
    let params_rolling = PredictParams {
        exact_sliding_window: false,
        ..params_exact
    };
    let preds_rolling = predict(&tok, &base, &x_raw, &x_stamps, &y_stamps, &params_rolling, &device)?;
    assert_eq!(preds_rolling.len(), pred_len);
    assert!(preds_rolling.iter().flatten().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn predict_seed_reproducibility() -> anyhow::Result<()> {
    let _guard = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let device = test_device();
    let (tok, base) = load_models(DType::F32, &device)?;

    let (x_raw, x_stamps) = make_synthetic_series(12);
    let (_, all_stamps) = make_synthetic_series(16);
    let y_stamps = all_stamps[12..].to_vec();

    let params = PredictParams {
        pred_len: 4,
        max_context: 64,
        clip: 5.0,
        temperature: 1.0,
        top_k: 0,
        top_p: 0.9,
        sample_count: 3,
        seed: Some(42),
        exact_sliding_window: false,
    };

    let a = predict(&tok, &base, &x_raw, &x_stamps, &y_stamps, &params, &device)?;
    let b = predict(&tok, &base, &x_raw, &x_stamps, &y_stamps, &params, &device)?;
    assert_eq!(a, b);
    Ok(())
}

#[test]
fn predict_rejects_invalid_params_and_nan() -> anyhow::Result<()> {
    let _guard = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let device = test_device();
    let (tok, base) = load_models(DType::F32, &device)?;

    let (x_raw, x_stamps) = make_synthetic_series(8);
    let (_, all_stamps) = make_synthetic_series(12);
    let y_stamps = all_stamps[8..].to_vec();

    let base_params = PredictParams {
        pred_len: 4,
        max_context: 64,
        clip: 5.0,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        sample_count: 1,
        seed: Some(0),
        exact_sliding_window: false,
    };

    assert!(predict(
        &tok,
        &base,
        &x_raw,
        &x_stamps,
        &y_stamps,
        &PredictParams { clip: 0.0, ..base_params },
        &device
    )
    .is_err());

    assert!(predict(
        &tok,
        &base,
        &x_raw,
        &x_stamps,
        &[],
        &PredictParams { pred_len: 0, ..base_params },
        &device
    )
    .is_err());

    assert!(predict(
        &tok,
        &base,
        &x_raw,
        &x_stamps,
        &y_stamps,
        &PredictParams { top_p: 0.0, ..base_params },
        &device
    )
    .is_err());

    let mut x_nan = x_raw.clone();
    x_nan[2][3] = f32::NAN;
    assert!(predict(&tok, &base, &x_nan, &x_stamps, &y_stamps, &base_params, &device).is_err());

    let mut bad_stamps = x_stamps.clone();
    bad_stamps[0][0] = 60;
    assert!(predict(&tok, &base, &x_raw, &bad_stamps, &y_stamps, &base_params, &device).is_err());
    Ok(())
}

#[test]
fn bf16_and_f16_smoke_and_inv_freq_precision() -> anyhow::Result<()> {
    let _guard = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let device = test_device();

    let (tok_f32, base_f32) = load_models(DType::F32, &device)?;
    let expected_inv_freq = base_f32.transformer[0]
        .self_attn
        .inv_freq()
        .to_vec1::<f32>()?;

    let (x_raw, x_stamps) = make_synthetic_series(12);
    let (_, all_stamps) = make_synthetic_series(16);
    let y_stamps = all_stamps[12..].to_vec();
    let params = PredictParams {
        pred_len: 4,
        max_context: 64,
        clip: 5.0,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        sample_count: 1,
        seed: Some(0),
        exact_sliding_window: false,
    };
    let preds_f32 = if device.is_cuda() {
        Some(predict(&tok_f32, &base_f32, &x_raw, &x_stamps, &y_stamps, &params, &device)?)
    } else {
        None
    };
    drop(base_f32);

    for dtype in [DType::BF16, DType::F16] {
        let (tok, base) = load_models(dtype, &device)?;
        for (i, block) in base.transformer.iter().enumerate() {
            assert_eq!(
                block.self_attn.inv_freq().dtype(),
                DType::F32,
                "layer {i} inv_freq not F32 under {dtype:?}"
            );
            if i == 0 {
                let actual = block.self_attn.inv_freq().to_vec1::<f32>()?;
                assert_eq!(actual, expected_inv_freq, "layer 0 inv_freq drifted under {dtype:?}");
            }
        }
        assert_eq!(base.dep_layer.cross_attn.inv_freq().dtype(), DType::F32);

        if device.is_cuda() {
            let preds = predict(&tok, &base, &x_raw, &x_stamps, &y_stamps, &params, &device)?;
            assert_eq!(preds.len(), 4);
            assert!(preds.iter().flatten().all(|v| v.is_finite()));
            if let Some(ref ref_p) = preds_f32 {
                for (r, p) in ref_p.iter().zip(preds.iter()) {
                    for c in 0..4 {
                        let rel = (r[c] - p[c]).abs() / r[c].abs().max(1e-6);
                        assert!(rel < 0.05, "{dtype:?} OHLC col {c} rel diff too large: {rel}");
                    }
                }
            }
        }
    }

    Ok(())
}

#[test]
fn predict_batch_matches_single_series_greedy() -> anyhow::Result<()> {
    let _guard = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let device = test_device();
    let (tok, base) = load_models(DType::F32, &device)?;

    let init_len = 16usize;
    let pred_len = 6usize;
    let (x0, s0) = make_synthetic_series(init_len);
    let mut x1 = x0.clone();
    let mut x2 = x0.clone();
    for (i, row) in x1.iter_mut().enumerate() {
        for val in row.iter_mut().take(4) {
            *val += 20.0 + (i as f32) * 0.1;
        }
    }
    for (i, row) in x2.iter_mut().enumerate() {
        for val in row.iter_mut().take(4) {
            *val = *val * 2.5 - (i as f32) * 0.05;
        }
    }
    let (_, all_stamps) = make_synthetic_series(init_len + pred_len);
    let y_stamps = all_stamps[init_len..].to_vec();

    let params = PredictParams {
        pred_len,
        max_context: 64,
        clip: 5.0,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        sample_count: 1,
        seed: Some(0),
        exact_sliding_window: false,
    };

    let single0 = predict(&tok, &base, &x0, &s0, &y_stamps, &params, &device)?;
    let single1 = predict(&tok, &base, &x1, &s0, &y_stamps, &params, &device)?;
    let single2 = predict(&tok, &base, &x2, &s0, &y_stamps, &params, &device)?;

    let batch = predict_batch(
        &tok,
        &base,
        &[
            SeriesInput {
                x_raw: &x0,
                x_stamps: &s0,
                y_stamps: &y_stamps,
            },
            SeriesInput {
                x_raw: &x1,
                x_stamps: &s0,
                y_stamps: &y_stamps,
            },
            SeriesInput {
                x_raw: &x2,
                x_stamps: &s0,
                y_stamps: &y_stamps,
            },
        ],
        &params,
        &device,
    )?;

    assert_eq!(batch.len(), 3);
    for (series_idx, (got_s, exp_s)) in batch.iter().zip([single0, single1, single2]).enumerate() {
        for (step, (g, e)) in got_s.iter().zip(exp_s.iter()).enumerate() {
            for c in 0..6 {
                let diff = (g[c] - e[c]).abs();
                let rel = diff / e[c].abs().max(1.0);
                assert!(
                    rel < 1e-5,
                    "batch series {series_idx} step {step} col {c} diff={diff} rel={rel}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn predict_batch_with_multiple_samples_and_quantiles() -> anyhow::Result<()> {
    let _guard = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let device = test_device();
    let (tok, base) = load_models(DType::F32, &device)?;

    let init_len = 14usize;
    let pred_len = 4usize;
    let (x0, s0) = make_synthetic_series(init_len);
    let mut x1 = x0.clone();
    for row in &mut x1 {
        for val in row.iter_mut().take(4) {
            *val += 15.0;
        }
    }
    let (_, all_stamps) = make_synthetic_series(init_len + pred_len);
    let y_stamps = all_stamps[init_len..].to_vec();

    let params = PredictParams {
        pred_len,
        max_context: 64,
        clip: 5.0,
        temperature: 1.0,
        top_k: 0,
        top_p: 0.9,
        sample_count: 4,
        seed: Some(7),
        exact_sliding_window: false,
    };

    let forecasts = predict_batch_detailed(
        &tok,
        &base,
        &[
            SeriesInput {
                x_raw: &x0,
                x_stamps: &s0,
                y_stamps: &y_stamps,
            },
            SeriesInput {
                x_raw: &x1,
                x_stamps: &s0,
                y_stamps: &y_stamps,
            },
        ],
        &params,
        &device,
    )?;

    assert_eq!(forecasts.len(), 2);
    for f in &forecasts {
        assert_eq!(f.samples.len(), 4);
        let std = f.std();
        let p10 = f.quantile(0.1)?;
        let p50 = f.quantile(0.5)?;
        let p90 = f.quantile(0.9)?;
        for step in 0..pred_len {
            for col in 0..6 {
                let avg = f.samples.iter().map(|s| s[step][col] as f64).sum::<f64>() / 4.0;
                assert!((f.mean[step][col] as f64 - avg).abs() < 1e-4);
                assert!(std[step][col].is_finite() && std[step][col] >= 0.0);
                assert!(p10[step][col] <= p50[step][col] + 1e-6);
                assert!(p50[step][col] <= p90[step][col] + 1e-6);
            }
        }
    }
    Ok(())
}

#[test]
fn tokenizer_decode_tail_with_shared_prefix_matches_full_decode() -> anyhow::Result<()> {
    let _guard = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let device = test_device();
    let (tok_cfg, _) = load_configs()?;
    let vb_tok = unsafe {
        VarBuilder::from_mmaped_safetensors(
            &["models/tokenizer/model.safetensors"],
            DType::F32,
            &device,
        )?
    };
    let tok = KronosTokenizer::load(&tok_cfg, vb_tok)?;

    let make_ids = |rows: usize, cols: usize, seed_offset: u32| -> anyhow::Result<Tensor> {
        let data: Vec<u32> = (0..(rows * cols))
            .map(|i| (i as u32 * 37 + seed_offset) % 1024)
            .collect();
        Ok(Tensor::from_vec(data, (rows, cols), &device)?)
    };

    for (n_series, s_count, prefix_len, tail_len) in [
        (2usize, 4usize, 20usize, 8usize),
        (1, 1, 20, 8),
        (2, 3, 0, 8),
        (1, 2, 500, 24),
    ] {
        let b_total = n_series * s_count;
        let tail_s1 = make_ids(b_total, tail_len, 11)?;
        let tail_s2 = make_ids(b_total, tail_len, 73)?;

        let (expected, got) = if prefix_len == 0 {
            let exp = tok.decode(&tail_s1, &tail_s2)?;
            let g = tok.decode_tail_with_shared_prefix(None, &tail_s1, &tail_s2, s_count)?;
            (exp, g)
        } else {
            let prefix_s1 = make_ids(n_series, prefix_len, 3)?;
            let prefix_s2 = make_ids(n_series, prefix_len, 19)?;
            let prefix_s1_exp = if s_count == 1 {
                prefix_s1.clone()
            } else {
                prefix_s1
                    .unsqueeze(1)?
                    .repeat((1, s_count, 1))?
                    .reshape((b_total, prefix_len))?
                    .contiguous()?
            };
            let prefix_s2_exp = if s_count == 1 {
                prefix_s2.clone()
            } else {
                prefix_s2
                    .unsqueeze(1)?
                    .repeat((1, s_count, 1))?
                    .reshape((b_total, prefix_len))?
                    .contiguous()?
            };
            let full_s1 = Tensor::cat(&[&prefix_s1_exp, &tail_s1], 1)?;
            let full_s2 = Tensor::cat(&[&prefix_s2_exp, &tail_s2], 1)?;
            let exp = tok
                .decode(&full_s1, &full_s2)?
                .narrow(1, prefix_len, tail_len)?
                .contiguous()?;
            let g = tok.decode_tail_with_shared_prefix(
                Some((&prefix_s1, &prefix_s2)),
                &tail_s1,
                &tail_s2,
                s_count,
            )?;
            (exp, g)
        };

        let diff = max_abs_diff(&expected, &got)?;
        assert!(
            diff < 1e-4,
            "shared-prefix decode mismatch for n={n_series}, s={s_count}, prefix={prefix_len}, tail={tail_len}: diff={diff}"
        );
    }
    Ok(())
}

#[test]
fn predict_greedy_multiple_samples_matches_single_sample() -> anyhow::Result<()> {
    let _guard = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let device = test_device();
    let (tok, base) = load_models(DType::F32, &device)?;

    let init_len = 16usize;
    let pred_len = 4usize;
    let (x0, s0) = make_synthetic_series(init_len);
    let (_, all_stamps) = make_synthetic_series(init_len + pred_len);
    let y_stamps = all_stamps[init_len..].to_vec();

    let params_s1 = PredictParams {
        pred_len,
        max_context: 64,
        clip: 5.0,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        sample_count: 1,
        seed: Some(0),
        exact_sliding_window: false,
    };
    let params_s4 = PredictParams {
        sample_count: 4,
        ..params_s1
    };

    let fc1 = predict_batch_detailed(
        &tok,
        &base,
        &[SeriesInput {
            x_raw: &x0,
            x_stamps: &s0,
            y_stamps: &y_stamps,
        }],
        &params_s1,
        &device,
    )?
    .pop()
    .unwrap();
    let fc4 = predict_batch_detailed(
        &tok,
        &base,
        &[SeriesInput {
            x_raw: &x0,
            x_stamps: &s0,
            y_stamps: &y_stamps,
        }],
        &params_s4,
        &device,
    )?
    .pop()
    .unwrap();

    assert_eq!(fc4.samples.len(), 4);
    for traj in &fc4.samples {
        assert_eq!(traj, &fc4.mean);
    }
    for (a, b) in fc1.mean.iter().zip(fc4.mean.iter()) {
        for c in 0..6 {
            let diff = (a[c] - b[c]).abs();
            assert!(diff < 1e-5, "greedy s=1 vs s=4 diff={diff}");
        }
    }
    Ok(())
}

#[test]
fn predict_stochastic_exact_sliding_window_multisample() -> anyhow::Result<()> {
    let _guard = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let device = test_device();
    let (tok, base) = load_models(DType::F32, &device)?;

    let init_len = 16usize;
    let pred_len = 4usize;
    let (x0, s0) = make_synthetic_series(init_len);
    let (_, all_stamps) = make_synthetic_series(init_len + pred_len);
    let y_stamps = all_stamps[init_len..].to_vec();

    let params = PredictParams {
        pred_len,
        max_context: 12,
        clip: 5.0,
        temperature: 1.0,
        top_k: 0,
        top_p: 0.9,
        sample_count: 3,
        seed: Some(42),
        exact_sliding_window: true,
    };

    let fc_a = predict_batch_detailed(
        &tok,
        &base,
        &[SeriesInput {
            x_raw: &x0,
            x_stamps: &s0,
            y_stamps: &y_stamps,
        }],
        &params,
        &device,
    )?
    .pop()
    .unwrap();
    let fc_b = predict_batch_detailed(
        &tok,
        &base,
        &[SeriesInput {
            x_raw: &x0,
            x_stamps: &s0,
            y_stamps: &y_stamps,
        }],
        &params,
        &device,
    )?
    .pop()
    .unwrap();

    assert_eq!(fc_a.samples.len(), 3);
    assert_eq!(fc_a, fc_b);
    assert!(
        fc_a.samples
            .iter()
            .flatten()
            .flatten()
            .all(|v| v.is_finite())
    );
    assert!(
        fc_a.samples.windows(2).any(|w| w[0] != w[1]),
        "expected stochastic samples to diverge"
    );
    Ok(())
}
