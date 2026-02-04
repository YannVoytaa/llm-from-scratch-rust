mod model;
use candle_core::{Device, Tensor};

use crate::model::{Config, Model};

fn main() -> anyhow::Result<()> {
    let cfg = Config {
        dim: 128,
        n_layers: 4,
        n_heads: 4,
        n_kv_heads: 4,
        vocab_size: 32000,
        max_seq_len: 2048,
    };

    let model = Model::new(&cfg)?;

    let tokens = Tensor::new(&[[1u32, 5, 10, 15, 20]], &Device::Cpu)?;

    let logits = model.forward(&tokens)?;

    println!("Input shape:  {:?}", tokens.shape());
    println!("Output shape: {:?}", logits.shape());
    // Expect: [1, 5, 32000] (1 batch, 5 tokens, scores for 32k words)

    Ok(())
}
