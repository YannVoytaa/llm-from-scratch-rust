mod model;
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;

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

    // 3. Initialize Model (Using zeros for now to test the loop)
    let vb = VarBuilder::zeros(DType::F32, &Device::Cpu);
    let model = Model::new(&cfg, vb)?;

    // 4. THE GENERATION LOOP (The "Autoregressive" part)
    println!("Starting generation...");
    let mut current_tokens = vec![1u32, 5, 10]; // Our starting prompt

    for _i in 0..10 {
        let seq_len = current_tokens.len();
        let input = Tensor::new(current_tokens.as_slice(), &Device::Cpu)?.reshape((1, seq_len))?;
        let logits = model.forward(&input)?;

        // Get the scores for the VERY LAST token produced: [Batch, Seq, Vocab]
        let last_logit = logits.i((0, seq_len - 1, ..))?;

        // Pick the word with the highest score (Greedy Search)
        let next_token = last_logit.argmax(0)?.to_scalar::<u32>()?;

        println!("Predicted next token ID: {}", next_token);
        current_tokens.push(next_token);
    }

    println!("Full sequence: {:?}", current_tokens);

    Ok(())
}
