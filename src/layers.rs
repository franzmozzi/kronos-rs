use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{Linear, RmsNorm, VarBuilder, linear, linear_no_bias, ops, rms_norm, rotary_emb};
use std::sync::Arc;

const ROPE_CACHE_LEN: usize = 2048;
const CAUSAL_MASK_LEN: usize = 512;

pub struct RopeCache {
    pub inv_freq: Tensor,
    cos: Tensor,
    sin: Tensor,
}

impl RopeCache {
    pub fn from_inv_freq(
        inv_freq: Tensor,
        max_len: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let inv_freq = inv_freq.to_dtype(DType::F32)?;
        let (cos, sin) = Self::compute_tables(&inv_freq, 0, max_len, dtype, device)?;
        Ok(Self { inv_freq, cos, sin })
    }

    fn compute_tables(
        inv_freq: &Tensor,
        pos_offset: usize,
        seq_len: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let start = pos_offset as u32;
        let end = (pos_offset + seq_len) as u32;
        let t = Tensor::arange(start, end, device)?.to_dtype(DType::F32)?;
        let freqs = t.unsqueeze(1)?.matmul(&inv_freq.unsqueeze(0)?)?;
        let cos = freqs.cos()?.to_dtype(dtype)?.contiguous()?;
        let sin = freqs.sin()?.to_dtype(dtype)?.contiguous()?;
        Ok((cos, sin))
    }

    pub fn slice(
        &self,
        pos_offset: usize,
        seq_len: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        if pos_offset + seq_len <= self.cos.dim(0)? && self.cos.dtype() == dtype {
            Ok((
                self.cos.narrow(0, pos_offset, seq_len)?,
                self.sin.narrow(0, pos_offset, seq_len)?,
            ))
        } else {
            Self::compute_tables(&self.inv_freq, pos_offset, seq_len, dtype, device)
        }
    }
}

pub struct CausalMaskCache {
    mask: Tensor,
    max_len: usize,
    dtype: DType,
}

impl CausalMaskCache {
    pub fn new(max_len: usize, dtype: DType, device: &Device) -> Result<Self> {
        let mask = Self::build_mask(max_len, max_len, dtype, device)?;
        Ok(Self {
            mask,
            max_len,
            dtype,
        })
    }

    fn build_mask(t_q: usize, t_kv: usize, dtype: DType, device: &Device) -> Result<Tensor> {
        let offset = t_kv.saturating_sub(t_q);
        let mut mask = vec![0f32; t_q * t_kv];
        for i in 0..t_q {
            for j in (offset + i + 1)..t_kv {
                mask[i * t_kv + j] = f32::NEG_INFINITY;
            }
        }
        Tensor::from_vec(mask, (1, 1, t_q, t_kv), device)?.to_dtype(dtype)
    }

    pub fn get(&self, t_q: usize, t_kv: usize, dtype: DType, device: &Device) -> Result<Tensor> {
        if t_kv <= self.max_len && t_q <= t_kv && self.dtype == dtype {
            let offset = t_kv - t_q;
            Ok(self.mask.narrow(2, offset, t_q)?.narrow(3, 0, t_kv)?)
        } else {
            Self::build_mask(t_q, t_kv, dtype, device)
        }
    }
}

pub struct LayerKvCache {
    k_buf: Tensor,
    v_buf: Tensor,
    len: usize,
    capacity: usize,
}

impl LayerKvCache {
    pub fn active_view(&self, max_context: usize) -> Result<(Tensor, Tensor)> {
        let start = self.len.saturating_sub(max_context);
        let active = self.len - start;
        Ok((
            self.k_buf.narrow(2, start, active)?,
            self.v_buf.narrow(2, start, active)?,
        ))
    }

    pub fn repeat_batch(&mut self, repeats: usize, capacity_hint: usize) -> Result<()> {
        if repeats <= 1 {
            return Ok(());
        }
        let (n, h, _, d) = self.k_buf.dims4()?;
        let new_b = n * repeats;
        let new_cap = capacity_hint.max(self.capacity).max(self.len);
        let dtype = self.k_buf.dtype();
        let device = self.k_buf.device();

        let k_cur = self
            .k_buf
            .narrow(2, 0, self.len)?
            .unsqueeze(1)?
            .repeat((1, repeats, 1, 1, 1))?
            .reshape((new_b, h, self.len, d))?
            .contiguous()?;
        let v_cur = self
            .v_buf
            .narrow(2, 0, self.len)?
            .unsqueeze(1)?
            .repeat((1, repeats, 1, 1, 1))?
            .reshape((new_b, h, self.len, d))?
            .contiguous()?;

        let k_buf = Tensor::zeros((new_b, h, new_cap, d), dtype, device)?;
        let v_buf = Tensor::zeros((new_b, h, new_cap, d), dtype, device)?;
        if self.len > 0 {
            k_buf.slice_set(&k_cur, 2, 0)?;
            v_buf.slice_set(&v_cur, 2, 0)?;
        }

        self.k_buf = k_buf;
        self.v_buf = v_buf;
        self.capacity = new_cap;
        Ok(())
    }

    pub fn append_and_view(
        slot: &mut Option<Self>,
        k_new: &Tensor,
        v_new: &Tensor,
        max_context: usize,
        capacity_hint: usize,
    ) -> Result<(Tensor, Tensor)> {
        let (b, h, t_new, d) = k_new.dims4()?;

        match slot {
            None => {
                let cap = capacity_hint.max(max_context).max(t_new);
                let k_buf = Tensor::zeros((b, h, cap, d), k_new.dtype(), k_new.device())?;
                let v_buf = Tensor::zeros((b, h, cap, d), v_new.dtype(), v_new.device())?;
                k_buf.slice_set(k_new, 2, 0)?;
                v_buf.slice_set(v_new, 2, 0)?;
                let cache = Self {
                    k_buf,
                    v_buf,
                    len: t_new,
                    capacity: cap,
                };
                let view = cache.active_view(max_context)?;
                *slot = Some(cache);
                Ok(view)
            }
            Some(cache) => {
                if cache.len + t_new > cache.capacity {
                    let keep = cache.len.min(max_context.saturating_sub(t_new));
                    let new_cap = (keep + t_new).max(cache.capacity);
                    let k_buf = Tensor::zeros((b, h, new_cap, d), k_new.dtype(), k_new.device())?;
                    let v_buf = Tensor::zeros((b, h, new_cap, d), v_new.dtype(), v_new.device())?;
                    if keep > 0 {
                        let start = cache.len - keep;
                        let k_tail = cache.k_buf.narrow(2, start, keep)?.contiguous()?;
                        let v_tail = cache.v_buf.narrow(2, start, keep)?.contiguous()?;
                        k_buf.slice_set(&k_tail, 2, 0)?;
                        v_buf.slice_set(&v_tail, 2, 0)?;
                    }
                    k_buf.slice_set(k_new, 2, keep)?;
                    v_buf.slice_set(v_new, 2, keep)?;
                    cache.k_buf = k_buf;
                    cache.v_buf = v_buf;
                    cache.len = keep + t_new;
                    cache.capacity = new_cap;
                } else {
                    cache.k_buf.slice_set(k_new, 2, cache.len)?;
                    cache.v_buf.slice_set(v_new, 2, cache.len)?;
                    cache.len += t_new;
                }
                cache.active_view(max_context)
            }
        }
    }
}

pub struct SwiGlu {
    pub w13: Linear,
    pub w2: Linear,
}

impl SwiGlu {
    pub fn load(d_model: usize, ff_dim: usize, vb: VarBuilder) -> Result<Self> {
        let w1_w = vb.pp("w1").get((ff_dim, d_model), "weight")?;
        let w3_w = vb.pp("w3").get((ff_dim, d_model), "weight")?;
        let w13 = Linear::new(Tensor::cat(&[&w1_w, &w3_w], 0)?, None);
        Ok(Self {
            w13,
            w2: linear_no_bias(ff_dim, d_model, vb.pp("w2"))?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gated = ops::swiglu(&self.w13.forward(x)?)?;
        self.w2.forward(&gated)
    }
}

pub enum QkvProjection {
    SelfFused { qkv_proj: Linear },
    CrossFusedKv { q_proj: Linear, kv_proj: Linear },
}

pub struct Attention {
    pub proj: QkvProjection,
    pub out_proj: Linear,
    pub rope: Arc<RopeCache>,
    pub causal_mask: Arc<CausalMaskCache>,
    pub n_heads: usize,
    pub head_dim: usize,
}

impl Attention {
    pub fn load(d_model: usize, n_heads: usize, vb: VarBuilder) -> Result<Self> {
        Self::load_self(d_model, n_heads, vb, None, None)
    }

    pub fn load_self(
        d_model: usize,
        n_heads: usize,
        vb: VarBuilder,
        rope: Option<Arc<RopeCache>>,
        causal_mask: Option<Arc<CausalMaskCache>>,
    ) -> Result<Self> {
        let head_dim = d_model / n_heads;
        let q_w = vb.pp("q_proj").get((d_model, d_model), "weight")?;
        let k_w = vb.pp("k_proj").get((d_model, d_model), "weight")?;
        let v_w = vb.pp("v_proj").get((d_model, d_model), "weight")?;
        let q_b = vb.pp("q_proj").get(d_model, "bias")?;
        let k_b = vb.pp("k_proj").get(d_model, "bias")?;
        let v_b = vb.pp("v_proj").get(d_model, "bias")?;

        let dtype = q_w.dtype();
        let device = q_w.device().clone();
        let qkv_proj = Linear::new(
            Tensor::cat(&[&q_w, &k_w, &v_w], 0)?,
            Some(Tensor::cat(&[&q_b, &k_b, &v_b], 0)?),
        );

        let rope = match rope {
            Some(r) => r,
            None => {
                let inv_freq = vb.to_dtype(DType::F32).get(head_dim / 2, "rotary.inv_freq")?;
                Arc::new(RopeCache::from_inv_freq(
                    inv_freq,
                    ROPE_CACHE_LEN,
                    dtype,
                    &device,
                )?)
            }
        };
        let causal_mask = match causal_mask {
            Some(m) => m,
            None => Arc::new(CausalMaskCache::new(CAUSAL_MASK_LEN, dtype, &device)?),
        };

        Ok(Self {
            proj: QkvProjection::SelfFused { qkv_proj },
            out_proj: linear(d_model, d_model, vb.pp("out_proj"))?,
            rope,
            causal_mask,
            n_heads,
            head_dim,
        })
    }

    pub fn load_cross(
        d_model: usize,
        n_heads: usize,
        vb: VarBuilder,
        rope: Option<Arc<RopeCache>>,
        causal_mask: Option<Arc<CausalMaskCache>>,
    ) -> Result<Self> {
        let head_dim = d_model / n_heads;
        let q_proj = linear(d_model, d_model, vb.pp("q_proj"))?;
        let k_w = vb.pp("k_proj").get((d_model, d_model), "weight")?;
        let v_w = vb.pp("v_proj").get((d_model, d_model), "weight")?;
        let k_b = vb.pp("k_proj").get(d_model, "bias")?;
        let v_b = vb.pp("v_proj").get(d_model, "bias")?;

        let dtype = q_proj.weight().dtype();
        let device = q_proj.weight().device().clone();
        let kv_proj = Linear::new(
            Tensor::cat(&[&k_w, &v_w], 0)?,
            Some(Tensor::cat(&[&k_b, &v_b], 0)?),
        );

        let rope = match rope {
            Some(r) => r,
            None => {
                let inv_freq = vb.to_dtype(DType::F32).get(head_dim / 2, "rotary.inv_freq")?;
                Arc::new(RopeCache::from_inv_freq(
                    inv_freq,
                    ROPE_CACHE_LEN,
                    dtype,
                    &device,
                )?)
            }
        };
        let causal_mask = match causal_mask {
            Some(m) => m,
            None => Arc::new(CausalMaskCache::new(CAUSAL_MASK_LEN, dtype, &device)?),
        };

        Ok(Self {
            proj: QkvProjection::CrossFusedKv { q_proj, kv_proj },
            out_proj: linear(d_model, d_model, vb.pp("out_proj"))?,
            rope,
            causal_mask,
            n_heads,
            head_dim,
        })
    }

    pub fn inv_freq(&self) -> &Tensor {
        &self.rope.inv_freq
    }

    fn split_qkv(&self, x: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let (b, t, _) = x.dims3()?;
        match &self.proj {
            QkvProjection::SelfFused { qkv_proj } => {
                let qkv = qkv_proj
                    .forward(x)?
                    .reshape((b, t, 3, self.n_heads, self.head_dim))?;
                let q = qkv
                    .narrow(2, 0, 1)?
                    .squeeze(2)?
                    .transpose(1, 2)?
                    .contiguous()?;
                let k = qkv
                    .narrow(2, 1, 1)?
                    .squeeze(2)?
                    .transpose(1, 2)?
                    .contiguous()?;
                let v = qkv
                    .narrow(2, 2, 1)?
                    .squeeze(2)?
                    .transpose(1, 2)?
                    .contiguous()?;
                Ok((q, k, v))
            }
            QkvProjection::CrossFusedKv { q_proj, kv_proj } => {
                let q = q_proj
                    .forward(x)?
                    .reshape((b, t, self.n_heads, self.head_dim))?
                    .transpose(1, 2)?
                    .contiguous()?;
                let kv = kv_proj
                    .forward(x)?
                    .reshape((b, t, 2, self.n_heads, self.head_dim))?;
                let k = kv
                    .narrow(2, 0, 1)?
                    .squeeze(2)?
                    .transpose(1, 2)?
                    .contiguous()?;
                let v = kv
                    .narrow(2, 1, 1)?
                    .squeeze(2)?
                    .transpose(1, 2)?
                    .contiguous()?;
                Ok((q, k, v))
            }
        }
    }

    fn scaled_attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        causal: bool,
    ) -> Result<Tensor> {
        let (b, _, t_q, _) = q.dims4()?;
        let t_kv = k.dim(2)?;
        let q_dtype = q.dtype();
        let scale = 1.0 / (self.head_dim as f64).sqrt();

        #[cfg(feature = "flash-attn")]
        if q.device().is_cuda()
            && matches!(q_dtype, DType::BF16 | DType::F16)
            && t_q > 1
            && (!causal || t_q == t_kv)
            && self.head_dim <= 256
        {
            let pad = (8 - (self.head_dim % 8)) % 8;
            let prep_fa = |t: &Tensor| -> Result<Tensor> {
                let x = t.transpose(1, 2)?.contiguous()?;
                if pad > 0 {
                    x.pad_with_zeros(candle_core::D::Minus1, 0, pad)
                } else {
                    Ok(x)
                }
            };
            let q_fa = prep_fa(q)?;
            let k_fa = prep_fa(k)?;
            let v_fa = prep_fa(v)?;
            let fa_out =
                candle_flash_attn::flash_attn(&q_fa, &k_fa, &v_fa, scale as f32, causal)?;
            let out = if pad > 0 {
                fa_out
                    .narrow(candle_core::D::Minus1, 0, self.head_dim)?
                    .contiguous()?
            } else {
                fa_out
            };
            let out = out.reshape((b, t_q, self.n_heads * self.head_dim))?;
            return self.out_proj.forward(&out);
        }

        // Scale Q before Q@K^T to prevent F16 overflow when head_dim is large (e.g. 208 in dep_layer).
        let q_scaled = (q * scale)?;
        let scores = q_scaled.matmul(&k.transpose(2, 3)?)?;

        let probs = if q_dtype == DType::F32 || q.device().is_cuda() || q.device().is_metal() {
            let scores = if causal && t_q > 1 {
                let mask = self.causal_mask.get(t_q, t_kv, q_dtype, q.device())?;
                scores.broadcast_add(&mask)?
            } else {
                scores
            };
            ops::softmax_last_dim(&scores)?
        } else {
            let mut scores = scores.to_dtype(DType::F32)?;
            if causal && t_q > 1 {
                let mask = self
                    .causal_mask
                    .get(t_q, t_kv, DType::F32, q.device())?;
                scores = scores.broadcast_add(&mask)?;
            }
            ops::softmax_last_dim(&scores)?.to_dtype(q_dtype)?
        };
        let out = probs
            .matmul(v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t_q, self.n_heads * self.head_dim))?;

        self.out_proj.forward(&out)
    }

    pub fn forward(&self, q_in: &Tensor, kv_in: &Tensor, causal: bool) -> Result<Tensor> {
        let (b, t_q, _) = q_in.dims3()?;
        let (_, t_kv, _) = kv_in.dims3()?;

        let (q, k, v) = if std::ptr::eq(q_in, kv_in) {
            self.split_qkv(q_in)?
        } else {
            let q = match &self.proj {
                QkvProjection::SelfFused { qkv_proj } => {
                    let qkv = qkv_proj
                        .forward(q_in)?
                        .reshape((b, t_q, 3, self.n_heads, self.head_dim))?;
                    qkv.narrow(2, 0, 1)?
                        .squeeze(2)?
                        .transpose(1, 2)?
                        .contiguous()?
                }
                QkvProjection::CrossFusedKv { q_proj, .. } => q_proj
                    .forward(q_in)?
                    .reshape((b, t_q, self.n_heads, self.head_dim))?
                    .transpose(1, 2)?
                    .contiguous()?,
            };
            let (k, v) = self.project_kv(kv_in)?;
            (q, k, v)
        };

        // In cross-attention with t_q == 1 && t_kv > 1, PyTorch broadcasts pos=0 (identity) across q and k.
        let (q, k) = if t_q == 1 && t_kv > 1 {
            (q, k)
        } else {
            let (cos, sin) = self.rope.slice(0, t_q, q.dtype(), q_in.device())?;
            (
                rotary_emb::rope(&q, &cos, &sin)?,
                rotary_emb::rope(&k, &cos, &sin)?,
            )
        };

        self.scaled_attention(&q, &k, &v, causal)
    }

    pub fn forward_self_cached(
        &self,
        x: &Tensor,
        pos_offset: usize,
        max_context: usize,
        capacity_hint: usize,
        cache: &mut Option<LayerKvCache>,
    ) -> Result<Tensor> {
        let (_, t_new, _) = x.dims3()?;
        let (q, k_new, v_new) = self.split_qkv(x)?;

        let (cos, sin) = self.rope.slice(pos_offset, t_new, q.dtype(), x.device())?;
        let q = rotary_emb::rope(&q, &cos, &sin)?;
        let k_new = rotary_emb::rope(&k_new, &cos, &sin)?;

        let (k, v) =
            LayerKvCache::append_and_view(cache, &k_new, &v_new, max_context, capacity_hint)?;
        self.scaled_attention(&q, &k, &v, true)
    }

    pub fn project_kv(&self, kv_in: &Tensor) -> Result<(Tensor, Tensor)> {
        let (b, t_kv, _) = kv_in.dims3()?;
        match &self.proj {
            QkvProjection::CrossFusedKv { kv_proj, .. } => {
                let kv = kv_proj
                    .forward(kv_in)?
                    .reshape((b, t_kv, 2, self.n_heads, self.head_dim))?;
                let k = kv
                    .narrow(2, 0, 1)?
                    .squeeze(2)?
                    .transpose(1, 2)?
                    .contiguous()?;
                let v = kv
                    .narrow(2, 1, 1)?
                    .squeeze(2)?
                    .transpose(1, 2)?
                    .contiguous()?;
                Ok((k, v))
            }
            QkvProjection::SelfFused { qkv_proj } => {
                let qkv = qkv_proj
                    .forward(kv_in)?
                    .reshape((b, t_kv, 3, self.n_heads, self.head_dim))?;
                let k = qkv
                    .narrow(2, 1, 1)?
                    .squeeze(2)?
                    .transpose(1, 2)?
                    .contiguous()?;
                let v = qkv
                    .narrow(2, 2, 1)?
                    .squeeze(2)?
                    .transpose(1, 2)?
                    .contiguous()?;
                Ok((k, v))
            }
        }
    }

    // Single-token cross-attention: RoPE at pos=0 is identity on both q and k
    pub fn forward_cross_cached(
        &self,
        q_in: &Tensor,
        dep_kv: &LayerKvCache,
        max_context: usize,
    ) -> Result<Tensor> {
        let (b, t_q, _) = q_in.dims3()?;
        let q = match &self.proj {
            QkvProjection::CrossFusedKv { q_proj, .. } => q_proj
                .forward(q_in)?
                .reshape((b, t_q, self.n_heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()?,
            QkvProjection::SelfFused { qkv_proj } => qkv_proj
                .forward(q_in)?
                .reshape((b, t_q, 3, self.n_heads, self.head_dim))?
                .narrow(2, 0, 1)?
                .squeeze(2)?
                .transpose(1, 2)?
                .contiguous()?,
        };

        let (k, v) = dep_kv.active_view(max_context)?;
        self.scaled_attention(&q, &k, &v, false)
    }
}

pub struct TransformerBlock {
    pub norm1: RmsNorm,
    pub self_attn: Attention,
    pub norm2: RmsNorm,
    pub ffn: SwiGlu,
}

impl TransformerBlock {
    pub fn load(d_model: usize, n_heads: usize, ff_dim: usize, vb: VarBuilder) -> Result<Self> {
        Self::load_shared(d_model, n_heads, ff_dim, vb, None, None)
    }

    pub fn load_shared(
        d_model: usize,
        n_heads: usize,
        ff_dim: usize,
        vb: VarBuilder,
        rope: Option<Arc<RopeCache>>,
        causal_mask: Option<Arc<CausalMaskCache>>,
    ) -> Result<Self> {
        Ok(Self {
            norm1: rms_norm(d_model, 1e-5, vb.pp("norm1"))?,
            self_attn: Attention::load_self(
                d_model,
                n_heads,
                vb.pp("self_attn"),
                rope,
                causal_mask,
            )?,
            norm2: rms_norm(d_model, 1e-5, vb.pp("norm2"))?,
            ffn: SwiGlu::load(d_model, ff_dim, vb.pp("ffn"))?,
        })
    }

    pub fn forward(&self, x: &Tensor, causal: bool) -> Result<Tensor> {
        let h = self.norm1.forward(x)?;
        let x = (x + self.self_attn.forward(&h, &h, causal)?)?;
        let h = self.norm2.forward(&x)?;
        &x + self.ffn.forward(&h)?
    }

    pub fn forward_cached(
        &self,
        x: &Tensor,
        pos_offset: usize,
        max_context: usize,
        capacity_hint: usize,
        cache: &mut Option<LayerKvCache>,
    ) -> Result<Tensor> {
        let h = self.norm1.forward(x)?;
        let x = (x + self.self_attn.forward_self_cached(
            &h,
            pos_offset,
            max_context,
            capacity_hint,
            cache,
        )?)?;
        let h = self.norm2.forward(&x)?;
        &x + self.ffn.forward(&h)?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn make_attn_tensors(
        d_model: usize,
        n_heads: usize,
        device: &Device,
    ) -> Result<HashMap<String, Tensor>> {
        let head_dim = d_model / n_heads;
        let half = head_dim / 2;
        let inv_freq_vals: Vec<f32> = (0..half)
            .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / head_dim as f32))
            .collect();

        let mut map = HashMap::new();
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            let w: Vec<f32> = (0..d_model * d_model)
                .map(|idx| ((idx % 29) as f32 - 14.0) * 0.01)
                .collect();
            let b: Vec<f32> = (0..d_model).map(|idx| (idx % 7) as f32 * 0.005).collect();
            map.insert(
                format!("{proj}.weight"),
                Tensor::from_vec(w, (d_model, d_model), device)?,
            );
            map.insert(
                format!("{proj}.bias"),
                Tensor::from_vec(b, d_model, device)?,
            );
        }
        map.insert(
            "rotary.inv_freq".to_string(),
            Tensor::from_vec(inv_freq_vals, half, device)?,
        );
        Ok(map)
    }

    #[test]
    fn inv_freq_preserves_f32_under_bf16_and_f16_varbuilder() -> Result<()> {
        let device = Device::Cpu;
        let tensors = make_attn_tensors(64, 4, &device)?;
        let expected = tensors["rotary.inv_freq"].to_vec1::<f32>()?;

        for dtype in [DType::BF16, DType::F16] {
            let vb = VarBuilder::from_tensors(tensors.clone(), dtype, &device);
            let attn = Attention::load(64, 4, vb)?;
            assert_eq!(attn.inv_freq().dtype(), DType::F32);
            let actual = attn.inv_freq().to_vec1::<f32>()?;
            let max_diff = expected
                .iter()
                .zip(actual.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(max_diff, 0.0, "inv_freq lost precision under {dtype:?}");
        }
        Ok(())
    }

    #[test]
    fn scaled_attention_f16_does_not_overflow() -> Result<()> {
        let device = {
            #[cfg(feature = "cuda")]
            {
                Device::new_cuda(0).unwrap_or(Device::Cpu)
            }
            #[cfg(not(feature = "cuda"))]
            {
                Device::Cpu
            }
        };
        let d_model = 832;
        let n_heads = 4; // head_dim = 208
        let head_dim = d_model / n_heads;
        let tensors = make_attn_tensors(d_model, n_heads, &device)?;
        let vb = VarBuilder::from_tensors(tensors, DType::F16, &device);
        let attn = Attention::load(d_model, n_heads, vb)?;

        let q = Tensor::full(25.0f32, (1, n_heads, 2, head_dim), &device)?.to_dtype(DType::F16)?;
        let k = Tensor::full(25.0f32, (1, n_heads, 2, head_dim), &device)?.to_dtype(DType::F16)?;
        let v = Tensor::full(1.0f32, (1, n_heads, 2, head_dim), &device)?.to_dtype(DType::F16)?;

        let out = attn.scaled_attention(&q, &k, &v, false)?;
        let vals = out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        assert!(
            vals.iter().all(|x| x.is_finite()),
            "F16 scaled_attention produced non-finite values"
        );
        Ok(())
    }

    #[test]
    fn self_attn_cached_matches_uncached_f32() -> Result<()> {
        let device = Device::Cpu;
        let d_model = 32;
        let n_heads = 4;
        let tensors = make_attn_tensors(d_model, n_heads, &device)?;
        let vb = VarBuilder::from_tensors(tensors, DType::F32, &device);
        let attn = Attention::load(d_model, n_heads, vb)?;

        let seq_len = 10;
        let x_data: Vec<f32> = (0..seq_len * d_model)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.1)
            .collect();
        let x = Tensor::from_vec(x_data, (1, seq_len, d_model), &device)?;

        let uncached = attn.forward(&x, &x, true)?;

        let mut cache: Option<LayerKvCache> = None;
        let prefill = attn.forward_self_cached(&x.narrow(1, 0, 6)?, 0, 16, 16, &mut cache)?;
        let mut steps = vec![prefill];
        for pos in 6..seq_len {
            let tok = x.narrow(1, pos, 1)?;
            steps.push(attn.forward_self_cached(&tok, pos, 16, 16, &mut cache)?);
        }
        let step_refs: Vec<&Tensor> = steps.iter().collect();
        let cached = Tensor::cat(&step_refs, 1)?;

        let diff = (uncached - cached)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-5, "self_attn cached vs uncached diff={diff}");
        Ok(())
    }

    #[test]
    fn transformer_block_cached_matches_uncached_f32() -> Result<()> {
        let device = Device::Cpu;
        let d_model = 32;
        let n_heads = 4;
        let ff_dim = 64;

        let mut tensors = HashMap::new();
        for (k, v) in make_attn_tensors(d_model, n_heads, &device)? {
            tensors.insert(format!("self_attn.{k}"), v);
        }
        tensors.insert(
            "norm1.weight".into(),
            Tensor::ones(d_model, DType::F32, &device)?,
        );
        tensors.insert(
            "norm2.weight".into(),
            Tensor::ones(d_model, DType::F32, &device)?,
        );
        for (name, rows, cols) in [
            ("ffn.w1.weight", ff_dim, d_model),
            ("ffn.w2.weight", d_model, ff_dim),
            ("ffn.w3.weight", ff_dim, d_model),
        ] {
            let w: Vec<f32> = (0..rows * cols)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.01)
                .collect();
            tensors.insert(name.into(), Tensor::from_vec(w, (rows, cols), &device)?);
        }

        let vb = VarBuilder::from_tensors(tensors, DType::F32, &device);
        let block = TransformerBlock::load(d_model, n_heads, ff_dim, vb)?;

        let seq_len = 10;
        let x_data: Vec<f32> = (0..seq_len * d_model)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
            .collect();
        let x = Tensor::from_vec(x_data, (1, seq_len, d_model), &device)?;

        let uncached = block.forward(&x, true)?;

        let mut cache: Option<LayerKvCache> = None;
        let prefill = block.forward_cached(&x.narrow(1, 0, 6)?, 0, 16, 16, &mut cache)?;
        let mut steps = vec![prefill];
        for pos in 6..seq_len {
            let tok = x.narrow(1, pos, 1)?;
            steps.push(block.forward_cached(&tok, pos, 16, 16, &mut cache)?);
        }
        let step_refs: Vec<&Tensor> = steps.iter().collect();
        let cached = Tensor::cat(&step_refs, 1)?;

        let diff = (uncached - cached)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-5, "transformer_block cached vs uncached diff={diff}");
        Ok(())
    }

    #[test]
    fn kv_cache_compaction_and_sliding_window_view() -> Result<()> {
        let device = Device::Cpu;
        let mut slot: Option<LayerKvCache> = None;
        let max_context = 4;
        let capacity_hint = 6;

        // Append 10 tokens one by one, forcing compaction past capacity_hint=6
        for t in 0..10u32 {
            let val = t as f32;
            let k = Tensor::full(val, (1, 2, 1, 4), &device)?;
            let v = Tensor::full(val * 2.0, (1, 2, 1, 4), &device)?;
            let (k_view, v_view) =
                LayerKvCache::append_and_view(&mut slot, &k, &v, max_context, capacity_hint)?;
            let expected_len = (t as usize + 1).min(max_context);
            assert_eq!(k_view.dim(2)?, expected_len);
            assert_eq!(v_view.dim(2)?, expected_len);

            let k_vals = k_view.narrow(1, 0, 1)?.narrow(3, 0, 1)?.flatten_all()?.to_vec1::<f32>()?;
            let start_t = (t as usize + 1).saturating_sub(max_context);
            let expected: Vec<f32> = (start_t..=t as usize).map(|x| x as f32).collect();
            assert_eq!(k_vals, expected);
        }
        Ok(())
    }

    #[test]
    fn kv_cache_repeat_batch_interleaves_series() -> Result<()> {
        let device = Device::Cpu;
        let mut slot: Option<LayerKvCache> = None;
        let k = Tensor::from_vec(vec![1.0f32, 2.0], (2, 1, 1, 1), &device)?;
        let v = Tensor::from_vec(vec![10.0f32, 20.0], (2, 1, 1, 1), &device)?;
        LayerKvCache::append_and_view(&mut slot, &k, &v, 4, 4)?;
        let mut cache = slot.unwrap();
        cache.repeat_batch(3, 4)?;
        let (k_view, _) = cache.active_view(4)?;
        let vals = k_view.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(vals, vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
        Ok(())
    }

    #[cfg(feature = "flash-attn")]
    #[test]
    fn flash_attn_padded_head_dim_matches_f32_reference() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let d_model = 832;
        let n_heads = 16; // head_dim = 52 (requires padding 52 -> 56)
        let tensors = make_attn_tensors(d_model, n_heads, &device)?;

        let vb_f32 = VarBuilder::from_tensors(tensors.clone(), DType::F32, &device);
        let attn_f32 = Attention::load(d_model, n_heads, vb_f32)?;

        let seq_len = 32usize;
        let x_data: Vec<f32> = (0..seq_len * d_model)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.05)
            .collect();
        let x_f32 = Tensor::from_vec(x_data, (1, seq_len, d_model), &device)?;
        let ref_out = attn_f32.forward(&x_f32, &x_f32, true)?;

        for dtype in [DType::BF16, DType::F16] {
            let vb = VarBuilder::from_tensors(tensors.clone(), dtype, &device);
            let attn = Attention::load(d_model, n_heads, vb)?;
            let x = x_f32.to_dtype(dtype)?;
            let out = attn.forward(&x, &x, true)?.to_dtype(DType::F32)?;
            let diffs = (&ref_out - &out)?.abs()?.flatten_all()?.to_vec1::<f32>()?;
            assert!(diffs.iter().all(|v| v.is_finite()));
            let max_diff = diffs.into_iter().fold(0.0f32, f32::max);
            assert!(
                max_diff < 2e-2,
                "flash_attn {dtype:?} max_diff={max_diff} exceeded tolerance"
            );
        }
        Ok(())
    }
}
