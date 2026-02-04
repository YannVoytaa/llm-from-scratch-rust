use std::ops::Div;

use candle_core::{D, Device, Tensor};
use candle_nn::{
    Linear, Module, VarBuilder,
    ops::{silu, softmax},
};

pub struct Block {
    attention: Attention,
    feed_forward: MLP,
    attention_norm: RMSNorm,
    ffn_norm: RMSNorm,
}

impl Block {
    pub fn new(cfg: &Config) -> candle_core::Result<Block> {
        return Ok(Block {
            attention: Attention::new(cfg)?,
            feed_forward: MLP::new(cfg.dim)?,
            attention_norm: RMSNorm::new(cfg.dim)?,
            ffn_norm: RMSNorm::new(cfg.dim)?,
        });
    }

    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let h = (x + self.attention.forward(&self.attention_norm.forward(x)?)?)?;

        let out = self.feed_forward.forward(&self.ffn_norm.forward(&h)?)? + h;
        return out;
    }
}

pub struct MLP {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl MLP {
    pub fn new(dim: usize) -> candle_core::Result<MLP> {
        let vb = VarBuilder::zeros(candle_core::DType::F32, &Device::Cpu);
        return Ok(MLP {
            gate_proj: candle_nn::linear(dim, 4 * dim, vb.clone())?,
            up_proj: candle_nn::linear(dim, 4 * dim, vb.clone())?,
            down_proj: candle_nn::linear(4 * dim, dim, vb.clone())?,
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

pub struct Attention {
    wq: Linear, // create Query
    wk: Linear, // create Key
    wv: Linear, // create Value
    wo: Linear, // combine heads back
    n_heads: usize,
    head_dim: usize,
    rope: RotaryEmbedding,
}

pub struct Config {
    pub dim: usize, // Hidden size
    pub n_layers: usize,
    pub n_heads: usize,    // Number of Query heads
    pub n_kv_heads: usize, // Number of Key/Value heads (for GQA)
    pub vocab_size: usize, // How many tokens are in our tokenizer
    pub max_seq_len: usize,
}

impl Attention {
    pub fn new(cfg: &Config) -> candle_core::Result<Self> {
        let head_dim = cfg.dim / cfg.n_heads;

        let vb = VarBuilder::zeros(candle_core::DType::F32, &candle_core::Device::Cpu);
        let wq = candle_nn::linear(cfg.dim, cfg.dim, vb.clone())?;
        let wk = candle_nn::linear(cfg.dim, cfg.dim, vb.clone())?;
        let wv = candle_nn::linear(cfg.dim, cfg.dim, vb.clone())?;
        let wo = candle_nn::linear(cfg.dim, cfg.dim, vb)?;

        Ok(Self {
            wq,
            wk,
            wv,
            wo,
            n_heads: cfg.n_heads,
            head_dim,
            rope: RotaryEmbedding::new(head_dim, cfg.max_seq_len, &Device::Cpu)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let q = self.wq.forward(x)?;
        let k = self.wk.forward(x)?;
        let v = self.wv.forward(x)?;

        let qr = self.reshape(q)?;
        let kr = self.reshape(k)?;
        let vr = self.reshape(v)?;

        let kt = self.rope.apply(&kr)?.transpose(2, 3)?;
        let scores = self.rope.apply(&qr)?.matmul(&kt)?;
        let scores = scores.div((self.head_dim as f64).sqrt())?;

        let probs = softmax(&scores, scores.dims().len() - 1)?;
        let output = probs.matmul(&vr)?;

        let output = self.reshape_back(output)?;
        return self.wo.forward(&output);
    }

    fn reshape_back(&self, t: Tensor) -> candle_core::Result<Tensor> {
        let (batch, heads, seq, head_dim) = t.dims4()?;
        return t
            .permute((0, 2, 1, 3))?
            .reshape((batch, seq, heads * head_dim));
    }

    fn reshape(&self, t: Tensor) -> candle_core::Result<Tensor> {
        let (batch, seq, _dim) = t.dims3()?;
        return t
            .reshape((batch, seq, self.n_heads, self.head_dim))?
            .permute((0, 2, 1, 3));
    }
}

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

    pub fn apply(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let seq_len = x.dim(2)?; // [Batch, Seq, Heads, HeadDim]
        let cos = self.cos.narrow(0, 0, seq_len)?.to_dtype(x.dtype())?; // Match the current sentence length
        let sin = self.sin.narrow(0, 0, seq_len)?.to_dtype(x.dtype())?;

        // Formula: x * cos + rotate_half(x) * sin
        x.broadcast_mul(&cos)? + RotaryEmbedding::rotate_half(x)?.broadcast_mul(&sin)?
    }
}

pub struct RMSNorm {
    weight: Tensor,
    eps: f64,
}

pub struct RMSNormProps {
    eps: f64,
    device: candle_core::Device,
}

impl Default for RMSNormProps {
    fn default() -> Self {
        return RMSNormProps {
            eps: 1e-5,
            device: candle_core::Device::Cpu,
        };
    }
}

impl RMSNorm {
    pub fn new(dim: usize) -> candle_core::Result<RMSNorm> {
        return RMSNorm::from(dim, RMSNormProps::default());
    }

    pub fn from(dim: usize, props: RMSNormProps) -> candle_core::Result<RMSNorm> {
        return Ok(RMSNorm {
            weight: Tensor::ones(dim, candle_core::DType::F32, &props.device)?,
            eps: props.eps,
        });
    }

    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let sqr = x.sqr()?;
        let mean = sqr.mean_keepdim(x.dims().len() - 1)?;
        let mean = (mean + self.eps)?;
        let rms = mean.sqrt()?;
        let normalized = x.broadcast_div(&rms)?;

        return normalized.broadcast_mul(&self.weight);
    }
}
