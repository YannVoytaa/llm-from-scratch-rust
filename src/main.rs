mod model;
mod training;
use std::time::Instant;

use candle_core::{DType, Device, Tensor};
use candle_nn::{Optimizer, VarBuilder};

use crate::model::{Config, Model};

fn main() -> anyhow::Result<()> {
    let start = Instant::now();
    let cfg = Config {
        dim: 576,
        n_layers: 30,
        n_heads: 9,
        n_kv_heads: 3,
        vocab_size: 49152,
        max_seq_len: 2048,
        intermediate_size: 1536,
    };

    // 1. Setup Trainable Weights (VarMap)
    let mut varmap = candle_nn::VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);

    // 2. Initialize Model (This populates varmap with variables)
    let model = Model::new(&cfg, vb)?;

    // 3. Load actual weight values into those variables
    varmap.load("model.safetensors")?;
    println!("Initializing model (trainable): {:?}", start.elapsed());

    // 4. Load Tokenizer
    let tokenizer =
        tokenizers::Tokenizer::from_file("tokenizer.json").map_err(anyhow::Error::msg)?;

    println!("Initializing tokenizer: {:?}", start.elapsed());
    // 5. THE TRAINING LOOP (Fine-tuning test)
    println!("Starting training test...");

    // We'll try to "overfit" the model on this specific sentence
    let train_prompt = "The rust programming language is known for its memory safety.";
    let encoding = tokenizer
        .encode(train_prompt, true)
        .map_err(anyhow::Error::msg)?;
    let ids = encoding.get_ids();

    // Preparation: Input = tokens 0..N-1, Targets = tokens 1..N
    let input_ids = &ids[0..ids.len() - 1];
    let target_ids = &ids[1..ids.len()];

    let input_tensor = Tensor::new(input_ids, &Device::Cpu)?.unsqueeze(0)?;
    let target_tensor = Tensor::new(target_ids, &Device::Cpu)?.unsqueeze(0)?;

    // Setup Optimizer
    let params = candle_nn::ParamsAdamW {
        lr: 1e-4,
        ..Default::default()
    };
    let mut opt = candle_nn::AdamW::new(varmap.all_vars(), params)?;

    for epoch in 1..=5 {
        // Clear cache for each training step!
        let mut train_cache = crate::model::Cache::new(cfg.n_layers);

        let logits = model.forward(&input_tensor, 0, &mut train_cache)?;
        let loss = crate::training::cross_entropy(&logits, &target_tensor)?;

        // Backprop
        opt.backward_step(&loss)?;

        println!("Epoch {}: Loss = {:?}", epoch, loss.to_vec0::<f32>()?);
    }

    println!("Training test complete. Weights updated!");

    Ok(())
}
