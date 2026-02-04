mod model;
use std::time::Instant;

use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;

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

    // 1. Point to the real file
    let safetensors_path = "model.safetensors"; // load from https://huggingface.co/HuggingFaceTB/SmolLM-135M/resolve/main/model.safetensors?download=true
    // 3. Initialize Model
    let weights = unsafe {
        VarBuilder::from_mmaped_safetensors(&[safetensors_path], DType::F32, &Device::Cpu)?
    };
    let model = Model::new(&cfg, weights)?;

    println!("Initializing model: {:?}", start.elapsed());

    // 4. Load Tokenizer
    let tokenizer =
        tokenizers::Tokenizer::from_file("tokenizer.json").map_err(anyhow::Error::msg)?;

    println!("Initializing tokenizer: {:?}", start.elapsed());
    // 5. THE GENERATION LOOP
    println!("Starting generation...");
    let prompt = "Once upon a time";
    let encoding = tokenizer.encode(prompt, true).map_err(anyhow::Error::msg)?;
    let mut current_tokens = encoding.get_ids().to_vec();

    // Initialize empty cache
    let mut cache = crate::model::Cache::new(cfg.n_layers);
    let mut pos = 0;

    for _i in 0..40 {
        let input = {
            let input_ids = if pos == 0 {
                current_tokens.as_slice() // Feed the whole prompt first
            } else {
                &current_tokens[current_tokens.len() - 1..] // Then just the last token
            };
            Tensor::new(input_ids, &Device::Cpu)?.unsqueeze(0)?
        };

        let logits = model.forward(&input, pos, &mut cache)?;

        let last_logit = logits.i((0, logits.dim(1)? - 1, ..))?;
        let next_token = last_logit.argmax(0)?.to_scalar::<u32>()?;

        // Update pos BEFORE pushing the new token
        pos += input.dim(1)?;
        current_tokens.push(next_token);

        // Decode the new token immediately
        let text = tokenizer
            .decode(&[next_token], true)
            .map_err(anyhow::Error::msg)?;
        print!("{}", text);
        std::io::Write::flush(&mut std::io::stdout())?;
    }
    println!("\n\nfinished generating: {:?}", start.elapsed());

    Ok(())
}
