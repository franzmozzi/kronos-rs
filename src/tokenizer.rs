use crate::layers::{CausalMaskCache, LayerKvCache, RopeCache, TransformerBlock};
use candle_core::{D, DType, Device, Error, Module, Result, Tensor};
use candle_nn::{Linear, VarBuilder, linear};
use serde::Deserialize;
use std::sync::Arc;

#[derive(Debug, Deserialize)]
pub struct TokenizerConfig {
    pub d_in: usize,
    pub d_model: usize,
    pub ff_dim: usize,
    pub n_enc_layers: usize,
    pub n_dec_layers: usize,
    pub n_heads: usize,
    pub s1_bits: usize,
    pub s2_bits: usize,
}

pub struct KronosTokenizer {
    pub embed: Linear,
    pub encoder: Vec<TransformerBlock>,
    pub quant_embed: Linear,
    pub post_quant_embed: Linear,
    pub decoder: Vec<TransformerBlock>,
    pub head: Linear,
    pub s1_bits: usize,
    pub s2_bits: usize,
    s1_basis: Tensor,
    s2_basis: Tensor,
    s1_lut: Tensor,
    s2_lut: Tensor,
}

impl KronosTokenizer {
    fn build_basis(n_bits: usize, device: &Device) -> Result<Tensor> {
        let powers: Vec<f32> = (0..n_bits).map(|i| (1u32 << i) as f32).collect();
        Tensor::from_vec(powers, (1, 1, n_bits), device)
    }

    fn build_bipolar_lut(n_bits: usize, scale: f64, device: &Device) -> Result<Tensor> {
        let vocab = 1usize << n_bits;
        let pos = scale as f32;
        let neg = -pos;
        let mut table = Vec::with_capacity(vocab * n_bits);
        for idx in 0..vocab {
            for i in 0..n_bits {
                table.push(if ((idx >> i) & 1) == 1 { pos } else { neg });
            }
        }
        Tensor::from_vec(table, (vocab, n_bits), device)
    }

    pub fn load(cfg: &TokenizerConfig, vb: VarBuilder) -> Result<Self> {
        let total_bits = cfg.s1_bits + cfg.s2_bits;
        let head_dim = cfg.d_model / cfg.n_heads;
        let device = vb.device();

        let inv_freq_prefix = if cfg.n_enc_layers > 1 {
            "encoder.0.self_attn"
        } else {
            "decoder.0.self_attn"
        };
        let rope = if cfg.n_enc_layers > 1 || cfg.n_dec_layers > 1 {
            let inv_freq = vb
                .pp(inv_freq_prefix)
                .to_dtype(DType::F32)
                .get(head_dim / 2, "rotary.inv_freq")?;
            Some(Arc::new(RopeCache::from_inv_freq(
                inv_freq,
                2048,
                vb.dtype(),
                device,
            )?))
        } else {
            None
        };
        let causal_mask = Arc::new(CausalMaskCache::new(512, vb.dtype(), device)?);

        let mut encoder = Vec::new();
        for i in 0..cfg.n_enc_layers.saturating_sub(1) {
            encoder.push(TransformerBlock::load_shared(
                cfg.d_model,
                cfg.n_heads,
                cfg.ff_dim,
                vb.pp(format!("encoder.{i}")),
                rope.clone(),
                Some(causal_mask.clone()),
            )?);
        }

        let mut decoder = Vec::new();
        for i in 0..cfg.n_dec_layers.saturating_sub(1) {
            decoder.push(TransformerBlock::load_shared(
                cfg.d_model,
                cfg.n_heads,
                cfg.ff_dim,
                vb.pp(format!("decoder.{i}")),
                rope.clone(),
                Some(causal_mask.clone()),
            )?);
        }

        let scale = 1.0 / (total_bits as f64).sqrt();
        let s1_basis = Self::build_basis(cfg.s1_bits, device)?;
        let s2_basis = Self::build_basis(cfg.s2_bits, device)?;
        let s1_lut = Self::build_bipolar_lut(cfg.s1_bits, scale, device)?;
        let s2_lut = Self::build_bipolar_lut(cfg.s2_bits, scale, device)?;

        Ok(Self {
            embed: linear(cfg.d_in, cfg.d_model, vb.pp("embed"))?,
            encoder,
            quant_embed: linear(cfg.d_model, total_bits, vb.pp("quant_embed"))?,
            post_quant_embed: linear(total_bits, cfg.d_model, vb.pp("post_quant_embed"))?,
            decoder,
            head: linear(cfg.d_model, cfg.d_in, vb.pp("head"))?,
            s1_bits: cfg.s1_bits,
            s2_bits: cfg.s2_bits,
            s1_basis,
            s2_basis,
            s1_lut,
            s2_lut,
        })
    }

    pub fn encode(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let mut h = self.embed.forward(x)?;
        for block in &self.encoder {
            h = block.forward(&h, true)?;
        }

        let z = self.quant_embed.forward(&h)?;
        let norm = z
            .sqr()?
            .sum_keepdim(D::Minus1)?
            .sqrt()?
            .clamp(1e-12f32, f32::MAX)?;
        let z_norm = z.broadcast_div(&norm)?;

        let bits = z_norm.gt(0f32)?.to_dtype(DType::F32)?;
        let s1_bits = bits.narrow(D::Minus1, 0, self.s1_bits)?;
        let s2_bits = bits.narrow(D::Minus1, self.s1_bits, self.s2_bits)?;

        let s1_ids = s1_bits
            .broadcast_mul(&self.s1_basis)?
            .sum(D::Minus1)?
            .to_dtype(DType::U32)?;
        let s2_ids = s2_bits
            .broadcast_mul(&self.s2_basis)?
            .sum(D::Minus1)?
            .to_dtype(DType::U32)?;
        Ok((s1_ids, s2_ids))
    }

    fn embed_tokens(&self, s1_ids: &Tensor, s2_ids: &Tensor) -> Result<Tensor> {
        let (b, t) = s1_ids.dims2()?;
        let s1_vec = self
            .s1_lut
            .index_select(&s1_ids.flatten_all()?, 0)?
            .reshape((b, t, self.s1_bits))?;
        let s2_vec = self
            .s2_lut
            .index_select(&s2_ids.flatten_all()?, 0)?
            .reshape((b, t, self.s2_bits))?;
        let z_q = Tensor::cat(&[&s1_vec, &s2_vec], D::Minus1)?;
        self.post_quant_embed.forward(&z_q)
    }

    pub fn decode(&self, s1_ids: &Tensor, s2_ids: &Tensor) -> Result<Tensor> {
        let mut h = self.embed_tokens(s1_ids, s2_ids)?;
        for block in &self.decoder {
            h = block.forward(&h, true)?;
        }

        self.head.forward(&h)
    }

    /// Decode `tail_s1`/`tail_s2` `(n_series * s_count, tail_len)` conditioned on an optional
    /// shared `prefix` `(n_series, prefix_len)` without recomputing the prefix for every sample.
    pub fn decode_tail_with_shared_prefix(
        &self,
        prefix: Option<(&Tensor, &Tensor)>,
        tail_s1: &Tensor,
        tail_s2: &Tensor,
        s_count: usize,
    ) -> Result<Tensor> {
        if s_count == 0 {
            return Err(Error::Msg("s_count must be >= 1".into()));
        }
        let (b_total, tail_len) = tail_s1.dims2()?;
        let (b2, t2) = tail_s2.dims2()?;
        if b2 != b_total || t2 != tail_len {
            return Err(Error::Msg(format!(
                "tail_s2 shape ({b2}, {t2}) does not match tail_s1 ({b_total}, {tail_len})"
            )));
        }

        let Some((prefix_s1, prefix_s2)) = prefix else {
            let mut h = self.embed_tokens(tail_s1, tail_s2)?;
            for block in &self.decoder {
                h = block.forward(&h, true)?;
            }
            return self.head.forward(&h);
        };

        let (n_series, prefix_len) = prefix_s1.dims2()?;
        let (pb2, pt2) = prefix_s2.dims2()?;
        if pb2 != n_series || pt2 != prefix_len {
            return Err(Error::Msg(format!(
                "prefix_s2 shape ({pb2}, {pt2}) does not match prefix_s1 ({n_series}, {prefix_len})"
            )));
        }
        if b_total != n_series * s_count {
            return Err(Error::Msg(format!(
                "tail batch ({b_total}) does not match n_series ({n_series}) * s_count ({s_count})"
            )));
        }

        if prefix_len == 0 {
            let mut h = self.embed_tokens(tail_s1, tail_s2)?;
            for block in &self.decoder {
                h = block.forward(&h, true)?;
            }
            return self.head.forward(&h);
        }

        if s_count == 1 {
            let s1 = Tensor::cat(&[prefix_s1, tail_s1], 1)?;
            let s2 = Tensor::cat(&[prefix_s2, tail_s2], 1)?;
            let mut h = self.embed_tokens(&s1, &s2)?;
            for block in &self.decoder {
                h = block.forward(&h, true)?;
            }
            let h_tail = h.narrow(1, prefix_len, tail_len)?.contiguous()?;
            return self.head.forward(&h_tail);
        }

        let total_len = prefix_len + tail_len;
        let mut caches: Vec<Option<LayerKvCache>> = (0..self.decoder.len()).map(|_| None).collect();

        let mut h_pre = self.embed_tokens(prefix_s1, prefix_s2)?;
        for (block, slot) in self.decoder.iter().zip(caches.iter_mut()) {
            h_pre = block.forward_cached(&h_pre, 0, total_len, total_len, slot)?;
        }
        drop(h_pre);

        for kv in caches.iter_mut().flatten() {
            kv.repeat_batch(s_count, total_len)?;
        }

        let mut h_tail = self.embed_tokens(tail_s1, tail_s2)?;
        for (block, slot) in self.decoder.iter().zip(caches.iter_mut()) {
            h_tail = block.forward_cached(&h_tail, prefix_len, total_len, total_len, slot)?;
        }

        self.head.forward(&h_tail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bipolar_lut_matches_bit_extraction() -> Result<()> {
        let device = Device::Cpu;
        let n_bits = 10usize;
        let scale = 1.0 / (20.0f64).sqrt();
        let lut = KronosTokenizer::build_bipolar_lut(n_bits, scale, &device)?;

        let ids: Vec<u32> = (0..(1u32 << n_bits)).collect();
        let ids_t = Tensor::from_vec(ids.clone(), (1, ids.len()), &device)?;
        let selected = lut
            .index_select(&ids_t.flatten_all()?, 0)?
            .reshape((1, ids.len(), n_bits))?
            .squeeze(0)?
            .to_vec2::<f32>()?;

        let pos = scale as f32;
        let neg = -pos;
        for (idx, row) in selected.iter().enumerate() {
            for (bit_i, &val) in row.iter().enumerate() {
                let expected = if ((idx >> bit_i) & 1) == 1 { pos } else { neg };
                assert_eq!(val, expected, "mismatch at idx={idx}, bit={bit_i}");
            }
        }
        Ok(())
    }
}
