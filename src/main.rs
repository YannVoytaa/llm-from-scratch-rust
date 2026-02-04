mod model;
use candle_core::{Device, Tensor};

use crate::model::MLP;

fn main() -> anyhow::Result<()> {
    let dim = 128;
    let mlp = MLP::new(dim)?;

    // Input: [Batch: 1, Seq: 10, Dim: 128]
    let x = Tensor::ones((1, 10, dim), candle_core::DType::F32, &Device::Cpu)?;

    let y = mlp.forward(&x)?;
    println!("MLP Input shape: {:?}", x.shape());
    println!("MLP Output shape: {:?}", y.shape());

    Ok(())
}
