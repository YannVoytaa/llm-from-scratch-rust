use candle_core::Tensor;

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
