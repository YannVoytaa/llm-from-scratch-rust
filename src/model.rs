use std::ops::Div;

use candle_core::Tensor;
use candle_nn::{Linear, Module, VarBuilder, ops::softmax};

pub struct Attention {
    wq: Linear, // create Query
    wk: Linear, // create Key
    wv: Linear, // create Value
    wo: Linear, // combine heads back
    n_heads: usize,
    head_dim: usize,
}

pub struct Config {
    pub dim: usize, // Hidden size
    pub n_layers: usize,
    pub n_heads: usize,    // Number of Query heads
    pub n_kv_heads: usize, // Number of Key/Value heads (for GQA)
    pub vocab_size: usize, // How many tokens are in our tokenizer
}

impl Attention {
    pub fn new(cfg: &Config) -> candle_core::Result<Self> {
        let head_dim = cfg.dim / cfg.n_heads;

        let vb = VarBuilder::zeros(candle_core::DType::F64, &candle_core::Device::Cpu);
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
        })
    }

    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let q = self.wq.forward(x)?;
        let k = self.wk.forward(x)?;
        let v = self.wv.forward(x)?;

        let qr = self.reshape(q)?;
        let kr = self.reshape(k)?;
        let vr = self.reshape(v)?;

        let kt = kr.transpose(2, 3)?;
        let scores = qr.matmul(&kt)?;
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
            weight: Tensor::ones(dim, candle_core::DType::F64, &props.device)?,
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
