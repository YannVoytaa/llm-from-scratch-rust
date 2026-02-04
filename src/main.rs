mod model;
use candle_core::{Device, Tensor};

use crate::model::{Attention, Config};

fn main() -> anyhow::Result<()> {
    let cfg = Config {
        dim: 128, // Small for testing
        n_layers: 1,
        n_heads: 4,
        n_kv_heads: 4,
        vocab_size: 32000,
        max_seq_len: 2048,
    };

    let attn = Attention::new(&cfg)?;

    // Create a dummy input: [Batch: 1, Seq: 10, Dim: 128]
    let x = Tensor::ones((1, 10, 128), candle_core::DType::F64, &Device::Cpu)?;

    let y = attn.forward(&x)?;
    println!("Input shape: {:?}", x.shape());
    println!("Output shape: {:?}", y.shape());

    Ok(())
}
