use crate::model::KronosModel;
use crate::tokenizer::KronosTokenizer;
use anyhow::{Result, ensure};
use candle_core::{D, DType, Device, Tensor};
use rand::{Rng, SeedableRng, rngs::StdRng};

pub struct PredictParams {
    pub pred_len: usize,
    pub max_context: usize,
    pub clip: f32,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub sample_count: usize,
    pub seed: Option<u64>,
    pub exact_sliding_window: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct SeriesInput<'a> {
    pub x_raw: &'a [[f32; 6]],
    pub x_stamps: &'a [[u32; 5]],
    pub y_stamps: &'a [[u32; 5]],
}

pub fn enforce_ohlc_candle(c: &mut [f32; 6]) {
    let hi = c[0].max(c[3]).max(c[1]).max(c[2]);
    let lo = c[0].min(c[3]).min(c[1]).min(c[2]);
    c[1] = hi;
    c[2] = lo;
    c[4] = c[4].max(0.0);
    c[5] = c[5].max(0.0);
}

#[derive(Debug, Clone, PartialEq)]
pub struct SeriesForecast {
    pub mean: Vec<[f32; 6]>,
    pub samples: Vec<Vec<[f32; 6]>>,
}

impl SeriesForecast {
    pub fn enforce_ohlc(&mut self) {
        if self.samples.is_empty() {
            for c in &mut self.mean {
                enforce_ohlc_candle(c);
            }
            return;
        }
        for traj in &mut self.samples {
            for c in traj {
                enforce_ohlc_candle(c);
            }
        }
        let n_samples = self.samples.len() as f64;
        let pred_len = self.mean.len();
        for (step, mean_row) in self.mean.iter_mut().enumerate().take(pred_len) {
            let mut acc = [0.0f64; 6];
            for traj in &self.samples {
                for c in 0..6 {
                    acc[c] += traj[step][c] as f64;
                }
            }
            *mean_row = acc.map(|v| (v / n_samples) as f32);
        }
    }
    pub fn std(&self) -> Vec<[f32; 6]> {
        let n_samples = self.samples.len();
        if n_samples == 0 || self.mean.is_empty() {
            return Vec::new();
        }
        let pred_len = self.mean.len();
        let mut out = vec![[0.0f32; 6]; pred_len];
        for step in 0..pred_len {
            for col in 0..6 {
                let m = self.mean[step][col] as f64;
                let mut var = 0.0f64;
                for s in &self.samples {
                    let d = s[step][col] as f64 - m;
                    var += d * d;
                }
                out[step][col] = (var / n_samples as f64).sqrt() as f32;
            }
        }
        out
    }

    pub fn quantile(&self, q: f32) -> Result<Vec<[f32; 6]>> {
        ensure!(
            q.is_finite() && (0.0..=1.0).contains(&q),
            "quantile must be in [0, 1], got {q}"
        );
        ensure!(!self.samples.is_empty(), "forecast has no samples");

        let pred_len = self.mean.len();
        let n = self.samples.len();
        let mut out = vec![[0.0f32; 6]; pred_len];
        let mut vals = Vec::with_capacity(n);

        for step in 0..pred_len {
            for col in 0..6 {
                vals.clear();
                for s in &self.samples {
                    vals.push(s[step][col]);
                }
                vals.sort_unstable_by(|a, b| a.total_cmp(b));
                if n == 1 {
                    out[step][col] = vals[0];
                } else {
                    let pos = (q as f64) * ((n - 1) as f64);
                    let lo = pos.floor() as usize;
                    let hi = pos.ceil() as usize;
                    let frac = (pos - lo as f64) as f32;
                    out[step][col] = vals[lo] + (vals[hi] - vals[lo]) * frac;
                }
            }
        }
        Ok(out)
    }
}

fn validate_stamps(stamps: &[[u32; 5]], label: &str) -> Result<()> {
    for (idx, st) in stamps.iter().enumerate() {
        ensure!(
            st[0] < 60,
            "{label}[{idx}] minute out of range [0, 59]: {}",
            st[0]
        );
        ensure!(
            st[1] < 24,
            "{label}[{idx}] hour out of range [0, 23]: {}",
            st[1]
        );
        ensure!(
            st[2] < 7,
            "{label}[{idx}] weekday out of range [0, 6]: {}",
            st[2]
        );
        ensure!(
            st[3] < 32,
            "{label}[{idx}] day out of range [0, 31]: {}",
            st[3]
        );
        ensure!(
            st[4] < 13,
            "{label}[{idx}] month out of range [0, 12]: {}",
            st[4]
        );
    }
    Ok(())
}

fn sample_batch(
    logits: &Tensor,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut StdRng,
) -> Result<Vec<u32>> {
    let rows = logits.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    let mut out = Vec::with_capacity(rows.len());

    for row in rows {
        ensure!(!row.is_empty(), "empty logits row");
        ensure!(
            row.iter().all(|v| v.is_finite()),
            "non-finite logits encountered during sampling"
        );

        if temperature <= 0.0 {
            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = i;
                }
            }
            out.push(best_idx as u32);
            continue;
        }

        let inv_t = 1.0 / temperature;
        let mut pairs: Vec<(usize, f32)> = row
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v * inv_t))
            .collect();
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let (weights, sum) = if top_k > 0 {
            let k = top_k.clamp(1, pairs.len());
            pairs.truncate(k);
            let max_v = pairs[0].1;
            let weights: Vec<f32> = pairs.iter().map(|&(_, v)| (v - max_v).exp()).collect();
            let sum: f32 = weights.iter().sum();
            (weights, sum)
        } else if top_p < 1.0 {
            let max_v = pairs[0].1;
            let mut exps: Vec<f32> = pairs.iter().map(|&(_, v)| (v - max_v).exp()).collect();
            let full_sum: f32 = exps.iter().sum();

            let mut cum = 0.0f32;
            let mut keep = pairs.len();
            for (idx, &e) in exps.iter().enumerate() {
                cum += e / full_sum;
                if cum > top_p {
                    keep = (idx + 1).max(1);
                    break;
                }
            }
            pairs.truncate(keep);
            exps.truncate(keep);
            let weights_sum: f32 = exps.iter().sum();
            (exps, weights_sum)
        } else {
            let max_v = pairs[0].1;
            let weights: Vec<f32> = pairs.iter().map(|&(_, v)| (v - max_v).exp()).collect();
            let sum: f32 = weights.iter().sum();
            (weights, sum)
        };

        let target = rng.random::<f32>() * sum;

        let mut acc = 0.0f32;
        let mut chosen = pairs.last().unwrap().0 as u32;
        for (&(tok_id, _), &w) in pairs.iter().zip(weights.iter()) {
            acc += w;
            if acc >= target {
                chosen = tok_id as u32;
                break;
            }
        }
        out.push(chosen);
    }

    Ok(out)
}

pub fn predict(
    tok: &KronosTokenizer,
    model: &KronosModel,
    x_raw: &[[f32; 6]],
    x_stamps: &[[u32; 5]],
    y_stamps: &[[u32; 5]],
    params: &PredictParams,
    device: &Device,
) -> Result<Vec<[f32; 6]>> {
    Ok(predict_detailed(tok, model, x_raw, x_stamps, y_stamps, params, device)?.mean)
}

pub fn predict_detailed(
    tok: &KronosTokenizer,
    model: &KronosModel,
    x_raw: &[[f32; 6]],
    x_stamps: &[[u32; 5]],
    y_stamps: &[[u32; 5]],
    params: &PredictParams,
    device: &Device,
) -> Result<SeriesForecast> {
    let mut out = predict_batch_detailed(
        tok,
        model,
        &[SeriesInput {
            x_raw,
            x_stamps,
            y_stamps,
        }],
        params,
        device,
    )?;
    Ok(out.pop().unwrap())
}

pub fn predict_batch(
    tok: &KronosTokenizer,
    model: &KronosModel,
    inputs: &[SeriesInput<'_>],
    params: &PredictParams,
    device: &Device,
) -> Result<Vec<Vec<[f32; 6]>>> {
    let detailed = predict_batch_detailed(tok, model, inputs, params, device)?;
    Ok(detailed.into_iter().map(|f| f.mean).collect())
}

pub fn predict_batch_detailed(
    tok: &KronosTokenizer,
    model: &KronosModel,
    inputs: &[SeriesInput<'_>],
    params: &PredictParams,
    device: &Device,
) -> Result<Vec<SeriesForecast>> {
    ensure!(!inputs.is_empty(), "inputs batch is empty");
    ensure!(params.pred_len > 0, "pred_len must be >= 1");
    ensure!(params.max_context > 0, "max_context must be >= 1");
    ensure!(
        params.clip.is_finite() && params.clip > 0.0,
        "clip must be finite and > 0, got {}",
        params.clip
    );
    ensure!(
        params.temperature.is_finite() && params.temperature >= 0.0,
        "temperature must be finite and >= 0, got {}",
        params.temperature
    );
    ensure!(
        params.top_p.is_finite() && params.top_p > 0.0 && params.top_p <= 1.0,
        "top_p must be finite and in (0, 1], got {}",
        params.top_p
    );
    ensure!(
        params.pred_len <= params.max_context,
        "pred_len ({}) exceeds max_context ({})",
        params.pred_len,
        params.max_context
    );
    ensure!(params.sample_count > 0, "sample_count must be >= 1");

    let n_series = inputs.len();
    let init_len = inputs[0].x_raw.len();
    ensure!(init_len > 0, "input series is empty");

    for (idx, inp) in inputs.iter().enumerate() {
        ensure!(
            inp.x_raw.len() == init_len,
            "series {idx} length ({}) differs from series 0 length ({init_len})",
            inp.x_raw.len()
        );
        ensure!(
            inp.x_stamps.len() == init_len,
            "series {idx} x_stamps length mismatch"
        );
        ensure!(
            inp.y_stamps.len() == params.pred_len,
            "series {idx} y_stamps length mismatch"
        );
        for (r, row) in inp.x_raw.iter().enumerate() {
            for (c, &val) in row.iter().enumerate() {
                ensure!(
                    val.is_finite(),
                    "non-finite input value in series {idx} at row {r}, col {c}: {val}"
                );
            }
        }
        validate_stamps(inp.x_stamps, &format!("series[{idx}].x_stamps"))?;
        validate_stamps(inp.y_stamps, &format!("series[{idx}].y_stamps"))?;
    }

    let mut means = Vec::with_capacity(n_series);
    let mut stds = Vec::with_capacity(n_series);
    let mut x_norm = Vec::with_capacity(n_series * init_len * 6);

    for inp in inputs {
        let mut mean_f64 = [0.0f64; 6];
        for row in inp.x_raw {
            for c in 0..6 {
                mean_f64[c] += row[c] as f64;
            }
        }
        for m in &mut mean_f64 {
            *m /= init_len as f64;
        }

        let mut std_f64 = [0.0f64; 6];
        for row in inp.x_raw {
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

        for row in inp.x_raw {
            for c in 0..6 {
                let v = ((row[c] - mean[c]) / (std[c] + 1e-5)).clamp(-params.clip, params.clip);
                x_norm.push(v);
            }
        }
        means.push(mean);
        stds.push(std);
    }

    let x_tensor = Tensor::from_vec(x_norm, (n_series, init_len, 6), device)?;
    let (s1_init_t, s2_init_t) = tok.encode(&x_tensor)?;

    let s_count = params.sample_count;
    let b_total = n_series * s_count;
    let total_len = init_len + params.pred_len;

    let mut stamps_flat = Vec::with_capacity(n_series * total_len * 5);
    for inp in inputs {
        for st in inp.x_stamps.iter().chain(inp.y_stamps.iter()) {
            stamps_flat.extend_from_slice(st);
        }
    }
    let full_stamp = Tensor::from_vec(stamps_flat, (n_series, total_len, 5), device)?;
    let full_time_emb = model.time_emb.forward(&full_stamp)?;
    let d_model = full_time_emb.dim(2)?;
    let decode_time_emb = if s_count == 1 {
        full_time_emb.clone()
    } else {
        full_time_emb
            .unsqueeze(1)?
            .repeat((1, s_count, 1, 1))?
            .reshape((b_total, total_len, d_model))?
            .contiguous()?
    };

    let prefill_len = init_len.min(params.max_context);
    let mut cache = model.new_cache_with_capacity(params.max_context, prefill_len + params.pred_len);

    let greedy_on_device = params.temperature <= 0.0 || params.top_k == 1;
    let skip_kv_cache = params.exact_sliding_window && init_len >= params.max_context;

    let (dec_s1, dec_s2, dec_len) = if greedy_on_device {
        let mut gen_s1_steps: Vec<Tensor> = Vec::with_capacity(params.pred_len);
        let mut gen_s2_steps: Vec<Tensor> = Vec::with_capacity(params.pred_len);
        let mut prev_s1_t: Option<Tensor> = None;
        let mut prev_s2_t: Option<Tensor> = None;
        let mut win_s1_t: Option<Tensor> = None;
        let mut win_s2_t: Option<Tensor> = None;

        let expand_init = |t: &Tensor| -> Result<Tensor> {
            if s_count == 1 {
                Ok(t.clone())
            } else {
                Ok(t.unsqueeze(1)?
                    .repeat((1, s_count, 1))?
                    .reshape((b_total, init_len))?
                    .contiguous()?)
            }
        };
        let expand_step = |t: &Tensor| -> Result<Tensor> {
            if s_count == 1 {
                Ok(t.clone())
            } else {
                Ok(t.unsqueeze(1)?
                    .repeat((1, s_count, 1))?
                    .reshape((b_total, 1))?
                    .contiguous()?)
            }
        };
        let init_s1_b = expand_init(&s1_init_t)?;
        let init_s2_b = expand_init(&s2_init_t)?;

        for i in 0..params.pred_len {
            let current_seq_len = init_len + i;
            let (next_s1_t, next_s2_t) = if params.exact_sliding_window
                && (current_seq_len > params.max_context || skip_kv_cache)
            {
                let win_len = current_seq_len.min(params.max_context);
                let win_start = current_seq_len - win_len;

                if i == 0 && skip_kv_cache {
                    let s1_in = s1_init_t.narrow(1, win_start, win_len)?;
                    let s2_in = s2_init_t.narrow(1, win_start, win_len)?;
                    let t_emb_win = full_time_emb.narrow(1, win_start, win_len)?;
                    let hidden = model.forward_backbone_with_time_emb(&s1_in, &s2_in, &t_emb_win)?;
                    let h_last = hidden.narrow(1, win_len - 1, 1)?.contiguous()?;
                    let s1_logits = model.decode_s1(&h_last.squeeze(1)?.contiguous()?)?;
                    let s1_n = s1_logits.argmax(D::Minus1)?.unsqueeze(1)?;
                    let s2_logits = model.decode_s2_last(&hidden, &h_last, &s1_n)?;
                    let s2_n = s2_logits.argmax(D::Minus1)?.unsqueeze(1)?;

                    if params.pred_len > 1 {
                        win_s1_t = Some(
                            init_s1_b
                                .narrow(1, win_start, win_len)?
                                .contiguous()?,
                        );
                        win_s2_t = Some(
                            init_s2_b
                                .narrow(1, win_start, win_len)?
                                .contiguous()?,
                        );
                    }
                    (expand_step(&s1_n)?, expand_step(&s2_n)?)
                } else {
                    let (cur_w1, cur_w2) = match (win_s1_t.take(), win_s2_t.take()) {
                        (Some(w1), Some(w2)) => {
                            let p1 = prev_s1_t.as_ref().unwrap();
                            let p2 = prev_s2_t.as_ref().unwrap();
                            let next_w1 = if w1.dim(1)? == params.max_context {
                                Tensor::cat(&[&w1.narrow(1, 1, params.max_context - 1)?, p1], 1)?
                            } else {
                                Tensor::cat(&[&w1, p1], 1)?
                            };
                            let next_w2 = if w2.dim(1)? == params.max_context {
                                Tensor::cat(&[&w2.narrow(1, 1, params.max_context - 1)?, p2], 1)?
                            } else {
                                Tensor::cat(&[&w2, p2], 1)?
                            };
                            (next_w1, next_w2)
                        }
                        _ => {
                            let mut p1 = Vec::with_capacity(1 + gen_s1_steps.len());
                            p1.push(&init_s1_b);
                            p1.extend(gen_s1_steps.iter());
                            let w1 = Tensor::cat(&p1, 1)?
                                .narrow(1, win_start, win_len)?
                                .contiguous()?;

                            let mut p2 = Vec::with_capacity(1 + gen_s2_steps.len());
                            p2.push(&init_s2_b);
                            p2.extend(gen_s2_steps.iter());
                            let w2 = Tensor::cat(&p2, 1)?
                                .narrow(1, win_start, win_len)?
                                .contiguous()?;
                            (w1, w2)
                        }
                    };
                    let t_emb_win = decode_time_emb.narrow(1, win_start, win_len)?;
                    let hidden =
                        model.forward_backbone_with_time_emb(&cur_w1, &cur_w2, &t_emb_win)?;
                    let h_last = hidden.narrow(1, win_len - 1, 1)?.contiguous()?;
                    let s1_logits = model.decode_s1(&h_last.squeeze(1)?.contiguous()?)?;
                    let next_s1_t = s1_logits.argmax(D::Minus1)?.unsqueeze(1)?;
                    let s2_logits = model.decode_s2_last(&hidden, &h_last, &next_s1_t)?;
                    let next_s2_t = s2_logits.argmax(D::Minus1)?.unsqueeze(1)?;

                    win_s1_t = Some(cur_w1);
                    win_s2_t = Some(cur_w2);
                    (next_s1_t, next_s2_t)
                }
            } else {
                let h_last = if i == 0 {
                    let ctx_start = init_len.saturating_sub(params.max_context);
                    let win_len = init_len - ctx_start;
                    let s1_prefill = s1_init_t.narrow(1, ctx_start, win_len)?;
                    let s2_prefill = s2_init_t.narrow(1, ctx_start, win_len)?;
                    let t_emb_prefill = full_time_emb.narrow(1, ctx_start, win_len)?;

                    let hidden = model.forward_backbone_cached_with_time_emb(
                        &s1_prefill,
                        &s2_prefill,
                        &t_emb_prefill,
                        &mut cache,
                    )?;
                    let h_last_n = hidden.narrow(1, win_len - 1, 1)?.contiguous()?;

                    if s_count > 1 {
                        cache.repeat_batch(s_count)?;
                        h_last_n
                            .unsqueeze(1)?
                            .repeat((1, s_count, 1, 1))?
                            .reshape((b_total, 1, d_model))?
                            .contiguous()?
                    } else {
                        h_last_n
                    }
                } else {
                    let s1_step = prev_s1_t.as_ref().unwrap();
                    let s2_step = prev_s2_t.as_ref().unwrap();
                    let t_emb_step = decode_time_emb.narrow(1, init_len + i - 1, 1)?;
                    model.forward_backbone_cached_with_time_emb(
                        s1_step,
                        s2_step,
                        &t_emb_step,
                        &mut cache,
                    )?
                };

                let h_last_2d = h_last.squeeze(1)?.contiguous()?;
                let s1_logits = model.decode_s1(&h_last_2d)?;
                let next_s1_t = s1_logits.argmax(D::Minus1)?.unsqueeze(1)?;

                let s2_logits = model.decode_s2_cached(&h_last, &next_s1_t, &cache)?;
                let next_s2_t = s2_logits.argmax(D::Minus1)?.unsqueeze(1)?;
                (next_s1_t, next_s2_t)
            };

            prev_s1_t = Some(next_s1_t.clone());
            prev_s2_t = Some(next_s2_t.clone());
            gen_s1_steps.push(next_s1_t);
            gen_s2_steps.push(next_s2_t);
        }

        let ctx_start = total_len.saturating_sub(params.max_context);
        let dec_len = total_len - ctx_start;

        let mut s1_parts = Vec::with_capacity(1 + gen_s1_steps.len());
        s1_parts.push(&init_s1_b);
        s1_parts.extend(gen_s1_steps.iter());
        let full_s1 = Tensor::cat(&s1_parts, 1)?;

        let mut s2_parts = Vec::with_capacity(1 + gen_s2_steps.len());
        s2_parts.push(&init_s2_b);
        s2_parts.extend(gen_s2_steps.iter());
        let full_s2 = Tensor::cat(&s2_parts, 1)?;

        (
            full_s1.narrow(1, ctx_start, dec_len)?.contiguous()?,
            full_s2.narrow(1, ctx_start, dec_len)?.contiguous()?,
            dec_len,
        )
    } else {
        let s1_init_rows = s1_init_t.to_vec2::<u32>()?;
        let s2_init_rows = s2_init_t.to_vec2::<u32>()?;

        let mut all_s1 = Vec::with_capacity(b_total);
        let mut all_s2 = Vec::with_capacity(b_total);
        for n in 0..n_series {
            for _ in 0..s_count {
                let mut v1 = Vec::with_capacity(total_len);
                v1.extend_from_slice(&s1_init_rows[n]);
                all_s1.push(v1);

                let mut v2 = Vec::with_capacity(total_len);
                v2.extend_from_slice(&s2_init_rows[n]);
                all_s2.push(v2);
            }
        }

        let mut rng = match params.seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };

        let mut prev_s1: Vec<u32> = Vec::new();
        let mut prev_s2: Vec<u32> = Vec::new();

        for i in 0..params.pred_len {
            let current_seq_len = init_len + i;
            let (next_s1, next_s2) = if params.exact_sliding_window
                && (current_seq_len > params.max_context || skip_kv_cache)
            {
                let win_len = current_seq_len.min(params.max_context);
                let win_start = current_seq_len - win_len;
                let mut s1_win_flat = Vec::with_capacity(b_total * win_len);
                let mut s2_win_flat = Vec::with_capacity(b_total * win_len);
                for idx in 0..b_total {
                    s1_win_flat.extend_from_slice(&all_s1[idx][win_start..current_seq_len]);
                    s2_win_flat.extend_from_slice(&all_s2[idx][win_start..current_seq_len]);
                }
                let s1_win = Tensor::from_vec(s1_win_flat, (b_total, win_len), device)?;
                let s2_win = Tensor::from_vec(s2_win_flat, (b_total, win_len), device)?;
                let t_emb_win = decode_time_emb.narrow(1, win_start, win_len)?;

                let hidden = model.forward_backbone_with_time_emb(&s1_win, &s2_win, &t_emb_win)?;
                let h_last = hidden.narrow(1, win_len - 1, 1)?.contiguous()?;
                let h_last_2d = h_last.squeeze(1)?.contiguous()?;
                let s1_logits = model.decode_s1(&h_last_2d)?;
                let next_s1 = sample_batch(
                    &s1_logits,
                    params.temperature,
                    params.top_k,
                    params.top_p,
                    &mut rng,
                )?;

                let s1_last = Tensor::from_vec(next_s1.clone(), (b_total, 1), device)?;
                let s2_logits = model.decode_s2_last(&hidden, &h_last, &s1_last)?;
                let next_s2 = sample_batch(
                    &s2_logits,
                    params.temperature,
                    params.top_k,
                    params.top_p,
                    &mut rng,
                )?;
                (next_s1, next_s2)
            } else {
                let h_last = if i == 0 {
                    // Prefill shared history once per series (N, win_len), then expand KV cache across S samples
                    let ctx_start = init_len.saturating_sub(params.max_context);
                    let win_len = init_len - ctx_start;

                    let mut s1_pre_flat = Vec::with_capacity(n_series * win_len);
                    let mut s2_pre_flat = Vec::with_capacity(n_series * win_len);
                    for n in 0..n_series {
                        s1_pre_flat.extend_from_slice(&s1_init_rows[n][ctx_start..init_len]);
                        s2_pre_flat.extend_from_slice(&s2_init_rows[n][ctx_start..init_len]);
                    }
                    let s1_prefill = Tensor::from_vec(s1_pre_flat, (n_series, win_len), device)?;
                    let s2_prefill = Tensor::from_vec(s2_pre_flat, (n_series, win_len), device)?;
                    let t_emb_prefill = full_time_emb.narrow(1, ctx_start, win_len)?;

                    let hidden = model.forward_backbone_cached_with_time_emb(
                        &s1_prefill,
                        &s2_prefill,
                        &t_emb_prefill,
                        &mut cache,
                    )?;
                    let h_last_n = hidden.narrow(1, win_len - 1, 1)?.contiguous()?;

                    if s_count > 1 {
                        cache.repeat_batch(s_count)?;
                        h_last_n
                            .unsqueeze(1)?
                            .repeat((1, s_count, 1, 1))?
                            .reshape((b_total, 1, d_model))?
                            .contiguous()?
                    } else {
                        h_last_n
                    }
                } else {
                    // Single-token incremental decode step
                    let s1_step = Tensor::from_vec(prev_s1.clone(), (b_total, 1), device)?;
                    let s2_step = Tensor::from_vec(prev_s2.clone(), (b_total, 1), device)?;
                    let t_emb_step = decode_time_emb.narrow(1, init_len + i - 1, 1)?;

                    model.forward_backbone_cached_with_time_emb(
                        &s1_step,
                        &s2_step,
                        &t_emb_step,
                        &mut cache,
                    )?
                };

                let h_last_2d = h_last.squeeze(1)?.contiguous()?;
                let s1_logits = model.decode_s1(&h_last_2d)?;
                let next_s1 = sample_batch(
                    &s1_logits,
                    params.temperature,
                    params.top_k,
                    params.top_p,
                    &mut rng,
                )?;

                let s1_last = Tensor::from_vec(next_s1.clone(), (b_total, 1), device)?;
                let s2_logits = model.decode_s2_cached(&h_last, &s1_last, &cache)?;
                let next_s2 = sample_batch(
                    &s2_logits,
                    params.temperature,
                    params.top_k,
                    params.top_p,
                    &mut rng,
                )?;
                (next_s1, next_s2)
            };

            for idx in 0..b_total {
                all_s1[idx].push(next_s1[idx]);
                all_s2[idx].push(next_s2[idx]);
            }
            prev_s1 = next_s1;
            prev_s2 = next_s2;
        }

        let ctx_start = total_len.saturating_sub(params.max_context);
        let dec_len = total_len - ctx_start;

        let mut dec_s1_flat = Vec::with_capacity(b_total * dec_len);
        let mut dec_s2_flat = Vec::with_capacity(b_total * dec_len);
        for idx in 0..b_total {
            dec_s1_flat.extend_from_slice(&all_s1[idx][ctx_start..total_len]);
            dec_s2_flat.extend_from_slice(&all_s2[idx][ctx_start..total_len]);
        }

        (
            Tensor::from_vec(dec_s1_flat, (b_total, dec_len), device)?,
            Tensor::from_vec(dec_s2_flat, (b_total, dec_len), device)?,
            dec_len,
        )
    };

    let decoded = tok.decode(&dec_s1, &dec_s2)?;
    let tail = decoded
        .narrow(1, dec_len - params.pred_len, params.pred_len)?
        .contiguous()?;
    let tail_rows = tail.to_vec3::<f32>()?;

    let mut forecasts = Vec::with_capacity(n_series);
    for n in 0..n_series {
        let mut samples = Vec::with_capacity(s_count);
        let mut mean_acc = vec![[0.0f64; 6]; params.pred_len];

        for s in 0..s_count {
            let traj_norm = &tail_rows[n * s_count + s];
            let mut traj = Vec::with_capacity(params.pred_len);
            for (step, row) in traj_norm.iter().enumerate() {
                let mut candle = [0.0f32; 6];
                for c in 0..6 {
                    let val = row[c] * (stds[n][c] + 1e-5) + means[n][c];
                    ensure!(
                        val.is_finite(),
                        "non-finite decoded output in series {n} step {step} col {c}"
                    );
                    candle[c] = val;
                    mean_acc[step][c] += val as f64;
                }
                traj.push(candle);
            }
            samples.push(traj);
        }

        let mut mean = Vec::with_capacity(params.pred_len);
        for acc in mean_acc {
            mean.push(acc.map(|v| (v / s_count as f64) as f32));
        }

        forecasts.push(SeriesForecast { mean, samples });
    }

    Ok(forecasts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_batch_greedy_tie_breaks_first() -> Result<()> {
        let logits = Tensor::from_vec(vec![1.0f32, 5.0, 5.0, 2.0], (1, 4), &Device::Cpu)?;
        let mut rng = StdRng::seed_from_u64(0);
        let chosen = sample_batch(&logits, 0.0, 0, 1.0, &mut rng)?;
        assert_eq!(chosen, vec![1]);
        Ok(())
    }

    #[test]
    fn sample_batch_rejects_nan_and_inf_logits() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(0);
        let nan_logits = Tensor::from_vec(vec![0.1f32, f32::NAN, 0.2], (1, 3), &Device::Cpu)?;
        assert!(sample_batch(&nan_logits, 1.0, 0, 1.0, &mut rng).is_err());

        let inf_logits =
            Tensor::from_vec(vec![0.1f32, f32::INFINITY, 0.2], (1, 3), &Device::Cpu)?;
        assert!(sample_batch(&inf_logits, 0.0, 0, 1.0, &mut rng).is_err());
        Ok(())
    }

    #[test]
    fn sample_batch_top_k_and_top_p_deterministic_with_seed() -> Result<()> {
        let logits = Tensor::from_vec(
            vec![0.5f32, 2.0, 1.5, -1.0, 0.2, 2.2, 1.9, 0.1],
            (2, 4),
            &Device::Cpu,
        )?;
        let mut rng1 = StdRng::seed_from_u64(12345);
        let mut rng2 = StdRng::seed_from_u64(12345);

        let a = sample_batch(&logits, 0.8, 2, 0.9, &mut rng1)?;
        let b = sample_batch(&logits, 0.8, 2, 0.9, &mut rng2)?;
        assert_eq!(a, b);
        assert!(a.iter().all(|&tok| tok == 1 || tok == 2));
        Ok(())
    }

    #[test]
    fn sample_batch_top_p_single_pass_distribution() -> Result<()> {
        let logits = Tensor::from_vec(vec![2.0f32, 1.0, 0.0], (1, 3), &Device::Cpu)?;
        let mut rng = StdRng::seed_from_u64(99);
        for _ in 0..50 {
            let chosen = sample_batch(&logits, 1.0, 0, 0.70, &mut rng)?;
            assert!(
                chosen[0] == 0 || chosen[0] == 1,
                "unexpected token {}",
                chosen[0]
            );
        }

        for _ in 0..20 {
            let chosen = sample_batch(&logits, 1.0, 0, 0.01, &mut rng)?;
            assert_eq!(chosen[0], 0);
        }
        Ok(())
    }

    #[test]
    fn series_forecast_std_and_quantiles() -> Result<()> {
        let forecast = SeriesForecast {
            mean: vec![[2.5; 6]],
            samples: vec![
                vec![[1.0; 6]],
                vec![[2.0; 6]],
                vec![[3.0; 6]],
                vec![[4.0; 6]],
            ],
        };
        let std = forecast.std();
        // pop std of [1,2,3,4] is sqrt(1.25) ~= 1.118034
        assert!((std[0][0] - 1.25f32.sqrt()).abs() < 1e-5);
        assert!((forecast.quantile(0.0)?[0][0] - 1.0).abs() < 1e-6);
        assert!((forecast.quantile(0.5)?[0][0] - 2.5).abs() < 1e-6);
        assert!((forecast.quantile(1.0)?[0][0] - 4.0).abs() < 1e-6);
        assert!(forecast.quantile(1.5).is_err());

        let single = SeriesForecast {
            mean: vec![[5.0; 6]],
            samples: vec![vec![[5.0; 6]]],
        };
        assert_eq!(single.quantile(0.9)?[0][0], 5.0);
        assert_eq!(single.std()[0][0], 0.0);
        Ok(())
    }

    #[test]
    fn series_forecast_enforce_ohlc_preserves_invariants_across_mean_and_quantiles() -> Result<()> {
        let mut fc = SeriesForecast {
            mean: vec![[10.0, 9.5, 10.5, 10.2, -5.0, -10.0]],
            samples: vec![
                vec![[10.0, 9.8, 10.1, 10.4, -3.0, 100.0]],
                vec![[11.0, 10.5, 11.2, 10.8, 20.0, -50.0]],
                vec![[9.5, 9.9, 9.0, 9.2, 10.0, 30.0]],
            ],
        };
        fc.enforce_ohlc();

        for traj in &fc.samples {
            let c = traj[0];
            assert!(c[1] >= c[0].max(c[3]));
            assert!(c[2] <= c[0].min(c[3]));
            assert!(c[4] >= 0.0 && c[5] >= 0.0);
        }
        assert!(fc.mean[0][1] >= fc.mean[0][0].max(fc.mean[0][3]));
        assert!(fc.mean[0][2] <= fc.mean[0][0].min(fc.mean[0][3]));
        assert!(fc.mean[0][4] >= 0.0 && fc.mean[0][5] >= 0.0);

        for q in [0.1, 0.5, 0.9] {
            let qc = fc.quantile(q)?[0];
            assert!(qc[1] >= qc[0].max(qc[3]) - 1e-6);
            assert!(qc[2] <= qc[0].min(qc[3]) + 1e-6);
            assert!(qc[4] >= 0.0 && qc[5] >= 0.0);
        }
        Ok(())
    }
}
