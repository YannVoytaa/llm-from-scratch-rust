mod model;
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;

use crate::model::{Config, Model};

fn main() -> anyhow::Result<()> {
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

    // 4. Load Tokenizer
    let tokenizer =
        tokenizers::Tokenizer::from_file("tokenizer.json").map_err(anyhow::Error::msg)?;

    // 5. THE GENERATION LOOP
    println!("Starting generation...");
    let prompt = "Once upon a time";
    let encoding = tokenizer.encode(prompt, true).map_err(anyhow::Error::msg)?;
    let mut current_tokens = encoding.get_ids().to_vec();

    for _i in 0..20 {
        let seq_len = current_tokens.len();
        let input = Tensor::new(current_tokens.as_slice(), &Device::Cpu)?.reshape((1, seq_len))?;
        let logits = model.forward(&input)?;

        let last_logit = logits.i((0, seq_len - 1, ..))?;
        let next_token = last_logit.argmax(0)?.to_scalar::<u32>()?;

        current_tokens.push(next_token);

        // Decode the new token immediately
        let text = tokenizer
            .decode(&[next_token], true)
            .map_err(anyhow::Error::msg)?;
        print!("{}", text); // outputs: ", there was a curious little girl named Lily. She loved exploring her backyard and playing with her friends"
        std::io::Write::flush(&mut std::io::stdout())?;
    }

    println!("\n\nFull sequence: {:?}", current_tokens);

    Ok(())
}
