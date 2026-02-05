use candle_core::{D, Device, Tensor};
use candle_nn::{
    Init, Linear, Module, VarBuilder, linear,
    ops::{silu, softmax},
};

pub struct LoraConfig {
    pub rank: usize,
    pub alpha: f64,
}

#[derive(Clone)]
pub struct LoraLinear {
    pub old: candle_nn::Linear,
    pub a: Option<Linear>,
    pub b: Option<Linear>,
    pub scale: f64,
}

impl LoraLinear {
    pub fn new(dims: (usize, usize), vb: VarBuilder) -> candle_core::Result<LoraLinear> {
        return Ok(LoraLinear {
            old: linear::linear_no_bias(dims.0, dims.1, vb.clone())?,
            a: None,
            b: None,
            scale: 1.0,
        });
    }

    pub fn new_lora(
        dims: (usize, usize),
        cfg: &Option<LoraConfig>,
        vb: VarBuilder,
    ) -> candle_core::Result<LoraLinear> {
        if let Some(cfg) = cfg {
            let scale = cfg.alpha / cfg.rank as f64;
            let a = vb.pp("lora_a").get_with_hints(
                (cfg.rank, dims.0),
                "weight",
                Init::Randn {
                    mean: 0.0,
                    stdev: 1.0 / (cfg.rank as f64).sqrt(),
                },
            )?;
            let b =
                vb.pp("lora_b")
                    .get_with_hints((dims.1, cfg.rank), "weight", Init::Const(0.0))?;
            return Ok(LoraLinear {
                old: linear::linear_no_bias(dims.0, dims.1, vb.clone())?,
                a: Some(Linear::new(a, None)),
                b: Some(Linear::new(b, None)),
                scale,
            });
        } else {
            return LoraLinear::new(dims, vb);
        }
    }

    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        if let (Some(a), Some(b)) = (self.a.as_ref(), self.b.as_ref()) {
            let res = self.old.forward(x)?;
            let lora = a.forward(x)?;
            let lora = b.forward(&lora)?;
            let lora = lora * self.scale;
            return res + lora;
        } else {
            return self.old.forward(x);
        }
    }
}

pub struct Cache {
    pub kv: Vec<Option<(Tensor, Tensor)>>,
}

impl Cache {
    pub fn new(n_layers: usize) -> Self {
        Self {
            kv: vec![None; n_layers],
        }
    }
}

pub struct Model {
    token_embedding: candle_nn::Embedding,
    layers: Vec<Block>,
    norm: RMSNorm,
    output: Linear,
}

impl Model {
    pub fn new(cfg: &Config, vb: VarBuilder) -> candle_core::Result<Model> {
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(Block::new(cfg, vb.pp(&format!("model.layers.{}", i)))?);
        }
        return Ok(Model {
            token_embedding: candle_nn::embedding(
                cfg.vocab_size,
                cfg.dim,
                vb.pp("model.embed_tokens"),
            )?,
            layers,
            norm: RMSNorm::new(cfg.dim, vb.pp("model.norm"))?,
            output: candle_nn::linear_no_bias(
                cfg.dim,
                cfg.vocab_size,
                vb.pp("model.embed_tokens"),
            )?,
        });
    }

    pub fn forward(
        &self,
        x: &Tensor,
        pos: usize,
        cache: &mut Cache,
    ) -> candle_core::Result<Tensor> {
        let mut res = self.token_embedding.forward(x)?;

        for (i, layer) in self.layers.iter().enumerate() {
            res = layer.forward(&res, pos, &mut cache.kv[i])?
        }
        let normalized = self.norm.forward(&res)?;

        return self.output.forward(&normalized);
    }
}

#[derive(Clone)]
pub struct Block {
    attention: Attention,
    feed_forward: MLP,
    attention_norm: RMSNorm,
    ffn_norm: RMSNorm,
}

impl Block {
    pub fn new(cfg: &Config, vb: VarBuilder) -> candle_core::Result<Block> {
        return Ok(Block {
            attention: Attention::new(cfg, vb.pp("self_attn"))?,
            feed_forward: MLP::new(cfg, vb.pp("mlp"))?,
            attention_norm: RMSNorm::new(cfg.dim, vb.pp("input_layernorm"))?,
            ffn_norm: RMSNorm::new(cfg.dim, vb.pp("post_attention_layernorm"))?,
        });
    }

    pub fn forward(
        &self,
        x: &Tensor,
        pos: usize,
        cache: &mut Option<(Tensor, Tensor)>,
    ) -> candle_core::Result<Tensor> {
        let h = (x + self
            .attention
            .forward(&self.attention_norm.forward(x)?, pos, cache)?)?;

        let out = self.feed_forward.forward(&self.ffn_norm.forward(&h)?)? + h;
        return out;
    }
}

#[derive(Clone)]
pub struct MLP {
    gate_proj: LoraLinear,
    up_proj: LoraLinear,
    down_proj: LoraLinear,
}

impl MLP {
    pub fn new(cfg: &Config, vb: VarBuilder) -> candle_core::Result<MLP> {
        let dim = cfg.dim;
        return Ok(MLP {
            gate_proj: LoraLinear::new_lora(
                (dim, cfg.intermediate_size),
                &cfg.lora,
                vb.pp("gate_proj"),
            )?,
            up_proj: LoraLinear::new_lora(
                (dim, cfg.intermediate_size),
                &cfg.lora,
                vb.pp("up_proj"),
            )?,
            down_proj: LoraLinear::new_lora(
                (cfg.intermediate_size, dim),
                &cfg.lora,
                vb.pp("down_proj"),
            )?,
        });
    }

    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let gate = self.gate_proj.forward(x)?;
        let act = silu(&gate)?;
        let data = self.up_proj.forward(x)?;

        let merged = act.mul(&data)?;
        return self.down_proj.forward(&merged);
    }
}

#[derive(Clone)]
pub struct Attention {
    wq: LoraLinear, // create Query
    wk: LoraLinear, // create Key
    wv: LoraLinear, // create Value
    wo: LoraLinear, // combine heads back
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rope: RotaryEmbedding,
}

pub struct Config {
    pub dim: usize, // Hidden size
    pub device: Device,
    pub n_layers: usize,
    pub n_heads: usize,    // Number of Query heads
    pub n_kv_heads: usize, // Number of Key/Value heads (for GQA)
    pub vocab_size: usize, // How many tokens are in our tokenizer
    pub max_seq_len: usize,
    pub intermediate_size: usize,
    pub lora: Option<LoraConfig>,
}

impl Attention {
    pub fn new(cfg: &Config, vb: VarBuilder) -> candle_core::Result<Self> {
        let head_dim = cfg.dim / cfg.n_heads;

        let wq = LoraLinear::new_lora(
            (cfg.dim, cfg.n_heads * head_dim),
            &cfg.lora,
            vb.pp("q_proj"),
        )?;
        let wk = LoraLinear::new_lora(
            (cfg.dim, cfg.n_kv_heads * head_dim),
            &cfg.lora,
            vb.pp("k_proj"),
        )?;
        let wv = LoraLinear::new_lora(
            (cfg.dim, cfg.n_kv_heads * head_dim),
            &cfg.lora,
            vb.pp("v_proj"),
        )?;
        let wo = LoraLinear::new_lora((cfg.dim, cfg.dim), &cfg.lora, vb.pp("o_proj"))?;

        Ok(Self {
            wq,
            wk,
            wv,
            wo,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim,
            rope: RotaryEmbedding::new(head_dim, cfg.max_seq_len, &cfg.device)?,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        pos: usize,
        cache: &mut Option<(Tensor, Tensor)>,
    ) -> candle_core::Result<Tensor> {
        let q = self.wq.forward(x)?;
        let k = self.wk.forward(x)?;
        let v = self.wv.forward(x)?;

        let qr = self.reshape(q, self.n_heads)?;
        let kr = self.reshape(k, self.n_kv_heads)?;
        let vr = self.reshape(v, self.n_kv_heads)?;

        let qr = self.rope.apply(&qr, pos)?;
        let kr = self.rope.apply(&kr, pos)?;
        let vr = vr;

        // KV Cache Logic
        let (kr, vr) = match cache.take() {
            Some((prev_k, prev_v)) => {
                let k = Tensor::cat(&[prev_k, kr], 2)?;
                let v = Tensor::cat(&[prev_v, vr], 2)?;
                (k, v)
            }
            None => (kr, vr),
        };
        *cache = Some((kr.clone(), vr.clone()));

        let n_rep = self.n_heads / self.n_kv_heads;
        let kr = Attention::repeat_kv(kr, n_rep)?;
        let vr = Attention::repeat_kv(vr, n_rep)?;

        let kt = kr.transpose(2, 3)?;
        let mut scores = qr
            .matmul(&kt)?
            .affine(1.0 / (self.head_dim as f32).sqrt() as f64, 0.0)?;

        let q_len = qr.dim(2)?;
        let k_len = kr.dim(2)?;
        if q_len > 1 {
            let mask: Vec<f32> = (0..q_len)
                .flat_map(|i| {
                    (0..k_len).map(move |j| {
                        if j > pos + i {
                            f32::NEG_INFINITY
                        } else {
                            0.0f32
                        }
                    })
                })
                .collect();
            let mask = Tensor::new(mask.as_slice(), x.device())?.reshape((1, 1, q_len, k_len))?;
            scores = scores.broadcast_add(&mask)?;
        }

        let probs = softmax(&scores, scores.dims().len() - 1)?;
        let output = probs.matmul(&vr)?;

        let output = self.reshape_back(output)?;
        return self.wo.forward(&output);
    }

    fn repeat_kv(t: Tensor, n_rep: usize) -> candle_core::Result<Tensor> {
        if n_rep == 1 {
            return Ok(t);
        }
        let (b, n_kv_heads, s, head_dim) = t.dims4()?;
        // Stretch and reshape to [B, n_kv_heads * n_rep, S, head_dim]
        t.unsqueeze(2)?
            .expand((b, n_kv_heads, n_rep, s, head_dim))?
            .reshape((b, n_kv_heads * n_rep, s, head_dim))
    }

    fn reshape_back(&self, t: Tensor) -> candle_core::Result<Tensor> {
        let (batch, heads, seq, head_dim) = t.dims4()?;
        return t
            .permute((0, 2, 1, 3))?
            .reshape((batch, seq, heads * head_dim));
    }

    fn reshape(&self, t: Tensor, num_heads: usize) -> candle_core::Result<Tensor> {
        let (batch, seq, _dim) = t.dims3()?;
        return t
            .reshape((batch, seq, num_heads, self.head_dim))?
            .permute((0, 2, 1, 3));
    }
}

#[derive(Clone)]
pub struct RotaryEmbedding {
    cos: Tensor,
    sin: Tensor,
}

impl RotaryEmbedding {
    pub fn new(dim: usize, max_seq_len: usize, device: &Device) -> candle_core::Result<Self> {
        // 1. Create frequencies: [0, 2, 4, ..., dim-2]
        let inv_freq: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| 1.0 / (10000.0f32.powf(i as f32 / dim as f32)))
            .collect();
        let inv_freq = Tensor::new(inv_freq, device)?;

        // 2. Create position range: [0, 1, 2, ..., max_seq_len-1]
        let t =
            Tensor::arange(0u32, max_seq_len as u32, device)?.to_dtype(candle_core::DType::F32)?;

        // 3. Matrix Multipliy to get all angles: [max_seq_len, dim/2]
        let freqs = t
            .reshape((max_seq_len, 1))?
            .matmul(&inv_freq.reshape((1, dim / 2))?)?;

        // 4. Double them up (so each sin/cos has a pair) and compute
        let freqs = Tensor::cat(&[&freqs, &freqs], D::Minus1)?;
        Ok(Self {
            cos: freqs.cos()?,
            sin: freqs.sin()?,
        })
    }

    fn rotate_half(x: &Tensor) -> candle_core::Result<Tensor> {
        let last_dim = x.dim(D::Minus1)?;
        let x1 = x.narrow(D::Minus1, 0, last_dim / 2)?;
        let x2 = x.narrow(D::Minus1, last_dim / 2, last_dim / 2)?;
        Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)
    }

    pub fn apply(&self, x: &Tensor, pos: usize) -> candle_core::Result<Tensor> {
        let seq_len = x.dim(2)?; // [Batch, Seq, Heads, HeadDim]
        let cos = self.cos.narrow(0, pos, seq_len)?.to_dtype(x.dtype())?; // Match the current sentence length
        let sin = self.sin.narrow(0, pos, seq_len)?.to_dtype(x.dtype())?;

        // Formula: x * cos + rotate_half(x) * sin
        x.broadcast_mul(&cos)? + RotaryEmbedding::rotate_half(x)?.broadcast_mul(&sin)?
    }
}

#[derive(Clone)]
pub struct RMSNorm {
    weight: Tensor,
    eps: f32,
}

pub struct RMSNormProps {
    eps: f32,
}

impl Default for RMSNormProps {
    fn default() -> Self {
        return RMSNormProps { eps: 1e-5f32 };
    }
}

impl RMSNorm {
    pub fn new(dim: usize, vb: VarBuilder) -> candle_core::Result<RMSNorm> {
        return RMSNorm::from(dim, vb, RMSNormProps::default());
    }

    pub fn from(dim: usize, vb: VarBuilder, props: RMSNormProps) -> candle_core::Result<RMSNorm> {
        return Ok(RMSNorm {
            weight: vb.get(dim, "weight")?,
            eps: props.eps,
        });
    }

    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let sqr = x.sqr()?;
        let mean = sqr.mean_keepdim(x.dims().len() - 1)?;
        let mean = mean.affine(1.0, self.eps as f64)?;
        let rms = mean.sqrt()?;
        let normalized = x.broadcast_div(&rms)?;

        return normalized.broadcast_mul(&self.weight);
    }
}
