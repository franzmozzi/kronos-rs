use crate::layers::{Attention, CausalMaskCache, LayerKvCache, RopeCache, TransformerBlock};
use candle_core::{D, DType, Device, Module, Result, Tensor};
use candle_nn::{Embedding, Linear, RmsNorm, VarBuilder, embedding, linear, rms_norm};
use serde::Deserialize;
use std::sync::Arc;

fn default_learn_te() -> bool {
    true
}

#[derive(Debug, Deserialize)]
pub struct KronosConfig {
    pub d_model: usize,
    pub ff_dim: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub s1_bits: usize,
    pub s2_bits: usize,
    #[serde(default = "default_learn_te")]
    pub learn_te: bool,
}

fn build_fixed_sinusoidal_table(
    vocab: usize,
    d_model: usize,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let mut w = vec![0.0f32; vocab * d_model];
    let log_scale = -(10000.0f64.ln()) / (d_model as f64);
    for pos in 0..vocab {
        for k in (0..d_model).step_by(2) {
            let div_term = ((k as f64) * log_scale).exp();
            let angle = (pos as f64) * div_term;
            w[pos * d_model + k] = angle.sin() as f32;
            if k + 1 < d_model {
                w[pos * d_model + k + 1] = angle.cos() as f32;
            }
        }
    }
    Tensor::from_vec(w, (vocab, d_model), device)?.to_dtype(dtype)
}

fn load_time_embed(
    vocab: usize,
    d_model: usize,
    learn_te: bool,
    vb: VarBuilder,
) -> Result<Embedding> {
    if learn_te {
        embedding(vocab, d_model, vb)
    } else if vb.pp("emb").contains_tensor("weight") {
        embedding(vocab, d_model, vb.pp("emb"))
    } else if vb.contains_tensor("weight") {
        embedding(vocab, d_model, vb)
    } else {
        Ok(Embedding::new(
            build_fixed_sinusoidal_table(vocab, d_model, vb.dtype(), vb.device())?,
            d_model,
        ))
    }
}

pub struct KvCache {
    pub layers: Vec<Option<LayerKvCache>>,
    pub dep_kv: Option<LayerKvCache>,
    pub pos_offset: usize,
    pub max_context: usize,
    pub capacity_hint: usize,
}

impl KvCache {
    pub fn new(n_layers: usize, max_context: usize) -> Self {
        Self::new_with_capacity(n_layers, max_context, max_context + 64)
    }

    pub fn new_with_capacity(n_layers: usize, max_context: usize, capacity_hint: usize) -> Self {
        Self {
            layers: (0..n_layers).map(|_| None).collect(),
            dep_kv: None,
            pos_offset: 0,
            max_context,
            capacity_hint,
        }
    }

    pub fn repeat_batch(&mut self, batch: usize) -> Result<()> {
        for kv in self.layers.iter_mut().flatten() {
            kv.repeat_batch(batch, self.capacity_hint)?;
        }
        if let Some(dep_kv) = &mut self.dep_kv {
            dep_kv.repeat_batch(batch, self.capacity_hint)?;
        }
        Ok(())
    }
}

pub struct HierarchicalEmbedding {
    pub emb_s1: Embedding,
    pub emb_s2: Embedding,
    pub fusion_proj: Linear,
    pub scale: f64,
}

impl HierarchicalEmbedding {
    pub fn forward(&self, s1_ids: &Tensor, s2_ids: &Tensor) -> Result<Tensor> {
        let e1 = (self.emb_s1.forward(s1_ids)? * self.scale)?;
        let e2 = (self.emb_s2.forward(s2_ids)? * self.scale)?;
        let fused = Tensor::cat(&[&e1, &e2], D::Minus1)?;
        self.fusion_proj.forward(&fused)
    }
}

pub struct TimeEmbedding {
    pub minute_embed: Embedding,
    pub hour_embed: Embedding,
    pub weekday_embed: Embedding,
    pub day_embed: Embedding,
    pub month_embed: Embedding,
}

impl TimeEmbedding {
    pub fn forward(&self, stamps: &Tensor) -> Result<Tensor> {
        let minute = stamps.narrow(D::Minus1, 0, 1)?.squeeze(D::Minus1)?;
        let hour = stamps.narrow(D::Minus1, 1, 1)?.squeeze(D::Minus1)?;
        let weekday = stamps.narrow(D::Minus1, 2, 1)?.squeeze(D::Minus1)?;
        let day = stamps.narrow(D::Minus1, 3, 1)?.squeeze(D::Minus1)?;
        let month = stamps.narrow(D::Minus1, 4, 1)?.squeeze(D::Minus1)?;

        let e = self.minute_embed.forward(&minute)?;
        let e = (e + self.hour_embed.forward(&hour)?)?;
        let e = (e + self.weekday_embed.forward(&weekday)?)?;
        let e = (e + self.day_embed.forward(&day)?)?;
        e + self.month_embed.forward(&month)?
    }
}

pub struct DependencyLayer {
    pub norm: RmsNorm,
    pub cross_attn: Attention,
}

impl DependencyLayer {
    #[allow(dead_code)]
    pub fn forward(&self, s1_emb: &Tensor, hidden: &Tensor) -> Result<Tensor> {
        let attn_out = self.cross_attn.forward(s1_emb, hidden, false)?;
        self.norm.forward(&hidden.broadcast_add(&attn_out)?)
    }
}

pub struct DualHead {
    pub proj_s1: Linear,
    pub proj_s2: Linear,
}

pub struct KronosModel {
    pub embedding: HierarchicalEmbedding,
    pub time_emb: TimeEmbedding,
    pub transformer: Vec<TransformerBlock>,
    pub norm: RmsNorm,
    pub dep_layer: DependencyLayer,
    pub head: DualHead,
}

impl KronosModel {
    pub fn load(cfg: &KronosConfig, vb: VarBuilder) -> Result<Self> {
        let s1_vocab = 1 << cfg.s1_bits;
        let s2_vocab = 1 << cfg.s2_bits;

        let vb_emb = vb.pp("embedding");
        let hier_emb = HierarchicalEmbedding {
            emb_s1: embedding(s1_vocab, cfg.d_model, vb_emb.pp("emb_s1"))?,
            emb_s2: embedding(s2_vocab, cfg.d_model, vb_emb.pp("emb_s2"))?,
            fusion_proj: linear(cfg.d_model * 2, cfg.d_model, vb_emb.pp("fusion_proj"))?,
            scale: (cfg.d_model as f64).sqrt(),
        };

        let vb_te = vb.pp("time_emb");
        let time_emb = TimeEmbedding {
            minute_embed: load_time_embed(60, cfg.d_model, cfg.learn_te, vb_te.pp("minute_embed"))?,
            hour_embed: load_time_embed(24, cfg.d_model, cfg.learn_te, vb_te.pp("hour_embed"))?,
            weekday_embed: load_time_embed(7, cfg.d_model, cfg.learn_te, vb_te.pp("weekday_embed"))?,
            day_embed: load_time_embed(32, cfg.d_model, cfg.learn_te, vb_te.pp("day_embed"))?,
            month_embed: load_time_embed(13, cfg.d_model, cfg.learn_te, vb_te.pp("month_embed"))?,
        };

        let head_dim = cfg.d_model / cfg.n_heads;
        let inv_freq = vb
            .pp("transformer.0.self_attn")
            .to_dtype(DType::F32)
            .get(head_dim / 2, "rotary.inv_freq")?;
        let rope = Arc::new(RopeCache::from_inv_freq(
            inv_freq,
            2048,
            vb.dtype(),
            vb.device(),
        )?);
        let causal_mask = Arc::new(CausalMaskCache::new(512, vb.dtype(), vb.device())?);

        let mut transformer = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            transformer.push(TransformerBlock::load_shared(
                cfg.d_model,
                cfg.n_heads,
                cfg.ff_dim,
                vb.pp(format!("transformer.{i}")),
                Some(rope.clone()),
                Some(causal_mask.clone()),
            )?);
        }

        let vb_dep = vb.pp("dep_layer");
        let dep_layer = DependencyLayer {
            norm: rms_norm(cfg.d_model, 1e-5, vb_dep.pp("norm"))?,
            cross_attn: Attention::load_cross(
                cfg.d_model,
                4,
                vb_dep.pp("cross_attn"),
                None,
                Some(causal_mask.clone()),
            )?,
        };

        let vb_head = vb.pp("head");
        let head = DualHead {
            proj_s1: linear(cfg.d_model, s1_vocab, vb_head.pp("proj_s1"))?,
            proj_s2: linear(cfg.d_model, s2_vocab, vb_head.pp("proj_s2"))?,
        };

        Ok(Self {
            embedding: hier_emb,
            time_emb,
            transformer,
            norm: rms_norm(cfg.d_model, 1e-5, vb.pp("norm"))?,
            dep_layer,
            head,
        })
    }

    pub fn new_cache(&self, max_context: usize) -> KvCache {
        KvCache::new(self.transformer.len(), max_context)
    }

    pub fn new_cache_with_capacity(&self, max_context: usize, capacity_hint: usize) -> KvCache {
        KvCache::new_with_capacity(self.transformer.len(), max_context, capacity_hint)
    }

    pub fn forward_backbone(
        &self,
        s1_ids: &Tensor,
        s2_ids: &Tensor,
        time_stamps: &Tensor,
    ) -> Result<Tensor> {
        let t_emb = self.time_emb.forward(time_stamps)?;
        self.forward_backbone_with_time_emb(s1_ids, s2_ids, &t_emb)
    }

    pub fn forward_backbone_with_time_emb(
        &self,
        s1_ids: &Tensor,
        s2_ids: &Tensor,
        t_emb: &Tensor,
    ) -> Result<Tensor> {
        let tok_emb = self.embedding.forward(s1_ids, s2_ids)?;
        let mut h = tok_emb.broadcast_add(t_emb)?;

        for block in &self.transformer {
            h = block.forward(&h, true)?;
        }

        self.norm.forward(&h)
    }

    pub fn forward_backbone_cached(
        &self,
        s1_ids: &Tensor,
        s2_ids: &Tensor,
        time_stamps: &Tensor,
        cache: &mut KvCache,
    ) -> Result<Tensor> {
        let t_emb = self.time_emb.forward(time_stamps)?;
        self.forward_backbone_cached_with_time_emb(s1_ids, s2_ids, &t_emb, cache)
    }

    pub fn forward_backbone_cached_with_time_emb(
        &self,
        s1_ids: &Tensor,
        s2_ids: &Tensor,
        t_emb: &Tensor,
        cache: &mut KvCache,
    ) -> Result<Tensor> {
        let t_new = s1_ids.dim(1)?;
        let pos = cache.pos_offset;

        let tok_emb = self.embedding.forward(s1_ids, s2_ids)?;
        let mut h = tok_emb.broadcast_add(t_emb)?;

        for (block, slot) in self.transformer.iter().zip(cache.layers.iter_mut()) {
            h = block.forward_cached(&h, pos, cache.max_context, cache.capacity_hint, slot)?;
        }

        let h = self.norm.forward(&h)?;
        cache.pos_offset += t_new;

        // Incrementally cache dependency-layer K/V projections
        let (dk_new, dv_new) = self.dep_layer.cross_attn.project_kv(&h)?;
        LayerKvCache::append_and_view(
            &mut cache.dep_kv,
            &dk_new,
            &dv_new,
            cache.max_context,
            cache.capacity_hint,
        )?;

        Ok(h)
    }

    pub fn decode_s1(&self, hidden: &Tensor) -> Result<Tensor> {
        self.head.proj_s1.forward(hidden)
    }

    #[allow(dead_code)]
    pub fn decode_s2(&self, hidden: &Tensor, s1_ids: &Tensor) -> Result<Tensor> {
        let s1_emb = self.embedding.emb_s1.forward(s1_ids)?;
        let dep_out = self.dep_layer.forward(&s1_emb, hidden)?;
        self.head.proj_s2.forward(&dep_out)
    }

    pub fn decode_s2_last(
        &self,
        hidden: &Tensor,
        h_last: &Tensor,
        s1_last: &Tensor,
    ) -> Result<Tensor> {
        let s1_emb = self.embedding.emb_s1.forward(s1_last)?;
        let attn_out = self.dep_layer.cross_attn.forward(&s1_emb, hidden, false)?;
        let dep_out = self.dep_layer.norm.forward(&h_last.broadcast_add(&attn_out)?)?;
        self.head.proj_s2.forward(&dep_out)?.squeeze(1)
    }

    pub fn decode_s2_cached(
        &self,
        h_last: &Tensor,
        s1_last: &Tensor,
        cache: &KvCache,
    ) -> Result<Tensor> {
        let dep_kv = cache
            .dep_kv
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("dep_kv cache not initialized".into()))?;
        let s1_emb = self.embedding.emb_s1.forward(s1_last)?;
        let attn_out =
            self.dep_layer
                .cross_attn
                .forward_cross_cached(&s1_emb, dep_kv, cache.max_context)?;
        let dep_out = self.dep_layer.norm.forward(&h_last.broadcast_add(&attn_out)?)?;
        self.head.proj_s2.forward(&dep_out)?.squeeze(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn load_time_embed_supports_fixed_embedding_weight_and_fallback() -> Result<()> {
        let device = Device::Cpu;
        let mut map = HashMap::new();
        let w = Tensor::full(3.5f32, (6, 8), &device)?;
        map.insert("minute_embed.emb.weight".to_string(), w);
        let vb = VarBuilder::from_tensors(map, DType::F32, &device);

        // Loads `emb.weight` when learn_te == false
        let loaded = load_time_embed(6, 8, false, vb.pp("minute_embed"))?;
        let vals = loaded.embeddings().to_vec2::<f32>()?;
        assert_eq!(vals[0], [3.5f32; 8]);

        // Falls back to analytical sinusoidal table when weight is absent
        let fallback = load_time_embed(6, 8, false, vb.pp("missing_embed"))?;
        let fb_vals = fallback.embeddings().to_vec2::<f32>()?;
        // pos = 0 -> [sin(0)=0, cos(0)=1, sin(0)=0, cos(0)=1, ...]
        assert_eq!(fb_vals[0], [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
        Ok(())
    }
}
