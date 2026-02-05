mod model;
mod tools;
mod training;
use std::io::BufRead;

use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Optimizer, VarBuilder};

use crate::model::{Config, LoraConfig, Model};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("infer");

    let cfg = Config {
        dim: 576,
        n_layers: 30,
        n_heads: 9,
        n_kv_heads: 3,
        vocab_size: 49152,
        max_seq_len: 2048,
        intermediate_size: 1536,
        lora: Some(LoraConfig {
            rank: 8,
            alpha: 16.0,
        }),
    };

    // 1. Setup Trainable Weights (VarMap)
    // Note: Use F32 because BF16 matmul is not supported on most CPUs in Candle.
    let mut varmap = candle_nn::VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);

    // 2. Initialize Model
    let model = Model::new(&cfg, vb)?;

    // 3. Load weights (Prefer trained if exists, else base)
    let trained_path = "model_trained.safetensors";
    let base_path = "model.safetensors";

    if std::path::Path::new(trained_path).exists() {
        println!("Loading TRAINED weights from {}...", trained_path);
        varmap.load(trained_path)?;
    } else {
        println!("Loading BASE weights (with auto-casting)...");
        // We load and cast manually to handle BF16 -> F32 conversion for CPU
        let weights = candle_core::safetensors::load(base_path, &Device::Cpu)?;
        let mut data = varmap.data().lock().unwrap();
        for (name, var) in data.iter_mut() {
            if let Some(tensor) = weights.get(name) {
                let tensor = tensor.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
                var.set(&tensor)?;
            }
        }
    }
    println!("Weights loaded successfully.");

    // 4. Load Tokenizer
    let tokenizer =
        tokenizers::Tokenizer::from_file("tokenizer.json").map_err(anyhow::Error::msg)?;

    match mode {
        "train" => train_mode(&model, &varmap, &tokenizer, &cfg)?,
        "infer" => {
            let prompt = args
                .get(2)
                .map(|s| s.as_str())
                .unwrap_or("Once upon a time,");
            infer_mode(&model, &tokenizer, &cfg, prompt)?;
        }
        _ => println!("Unknown mode: {}. Use 'train' or 'infer \"prompt\"'", mode),
    }

    Ok(())
}

#[derive(serde::Deserialize)]
struct TrainingExample {
    text: String,
}

fn train_mode(
    model: &Model,
    varmap: &candle_nn::VarMap,
    tokenizer: &tokenizers::Tokenizer,
    cfg: &Config,
) -> anyhow::Result<()> {
    println!("Starting targeted stop-token training...");

    // Examples that end with <|im_end|> (ID 2)
    let file = std::fs::File::open("data.jsonl")?;
    let reader = std::io::BufReader::new(file);
    let mut train_dataset = Vec::new();
    for line in reader.lines() {
        let example: TrainingExample = serde_json::from_str(&line?)?;
        train_dataset.push(example.text);
    }

    let params = candle_nn::ParamsAdamW {
        lr: 1e-5,
        ..Default::default()
    };
    let trainable_params: Vec<_> = varmap
        .data()
        .lock()
        .unwrap()
        .iter()
        .filter(|(name, _)| name.contains("lora_")) // Only LoRA!
        .map(|(_, var)| var.clone())
        .collect();
    println!("Trainable params: {}", trainable_params.len());
    let mut opt = candle_nn::AdamW::new(trainable_params, params)?;

    for epoch in 1..=10 {
        let mut total_loss = 0.0;
        for text in &train_dataset {
            let encoding = tokenizer
                .encode(text.as_str(), true)
                .map_err(anyhow::Error::msg)?;
            let ids = encoding.get_ids();
            if ids.len() < 2 {
                continue;
            }

            let input_ids = &ids[0..ids.len() - 1];
            let target_ids = &ids[1..ids.len()];

            let input_tensor = Tensor::new(input_ids, &Device::Cpu)?.unsqueeze(0)?;
            let target_tensor = Tensor::new(target_ids, &Device::Cpu)?.unsqueeze(0)?;

            let mut train_cache = crate::model::Cache::new(cfg.n_layers);
            let logits = model.forward(&input_tensor, 0, &mut train_cache)?;
            let loss = crate::training::cross_entropy(&logits, &target_tensor)?;

            opt.backward_step(&loss)?;
            total_loss += loss.to_vec0::<f32>()?;
        }
        println!(
            "Epoch {}: Avg Loss = {:.4}",
            epoch,
            total_loss / train_dataset.len() as f32
        );
    }

    varmap.save("model_trained.safetensors")?;
    println!("Weights saved to model_trained.safetensors");
    Ok(())
}

fn infer_mode(
    model: &Model,
    tokenizer: &tokenizers::Tokenizer,
    cfg: &Config,
    prompt: &str,
) -> anyhow::Result<()> {
    let registry = tools::ToolRegistry::new();
    let system_prompt = registry.get_system_prompt();

    let full_prompt = format!(
        "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
        system_prompt, prompt
    );
    println!("Starting inference with full prompt:\n{}", full_prompt);
    let encoded = tokenizer
        .encode(full_prompt, true)
        .map_err(anyhow::Error::msg)?;
    let mut current_tokens = encoded.get_ids().to_vec();

    let mut cache = crate::model::Cache::new(cfg.n_layers);
    let mut pos = 0;

    println!("Response:\n\n");
    let mut raw_response = String::new();

    for _i in 0..500 {
        let input = {
            let input_ids = if pos == 0 {
                current_tokens.as_slice()
            } else {
                &current_tokens[current_tokens.len() - 1..]
            };
            Tensor::new(input_ids, &Device::Cpu)?.unsqueeze(0)?
        };

        let logits = model.forward(&input, pos, &mut cache)?;
        let last_logit = logits.i((0, logits.dim(1)? - 1, ..))?;

        // Temperature Sampling
        let temp = 0.1f64;
        let next_token = if temp <= 0.0 {
            last_logit.argmax(0)?.to_scalar::<u32>()?
        } else {
            let prs = candle_nn::ops::softmax(&(&last_logit / temp)?, 0)?;
            let prs = prs.to_vec1::<f32>()?;
            let mut rng = rand::thread_rng();
            let dist = rand::distributions::WeightedIndex::new(&prs).map_err(anyhow::Error::msg)?;
            use rand::prelude::Distribution;
            dist.sample(&mut rng) as u32
        };

        pos += input.dim(1)?;
        current_tokens.push(next_token);

        let text = tokenizer
            .decode(&[next_token], true)
            .map_err(anyhow::Error::msg)?;
        print!("{}", text);
        std::io::Write::flush(&mut std::io::stdout())?;
        raw_response.push_str(&text);

        // Tool Calling Logic
        if raw_response.contains("</call>") {
            let call_start = raw_response.find("<call").unwrap();
            let call_end = raw_response.find("</call>").unwrap() + 7;
            let call_tag = &raw_response[call_start..call_end];

            println!("\n[DETECTED CALL: {}]", call_tag);

            let result = if !call_tag.starts_with("<call:") {
                // Malformed tag (e.g. <call>self.math()</call>)
                format!(
                    "\n<result>Error: Invalid Syntax. Expected format: <call:tool_id>{{JSON}}</call>. Available tools: {}</result>\n",
                    registry
                        .tools
                        .iter()
                        .map(|t| t.name())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            } else if let Some(id_end) = call_tag[6..].find('>') {
                let tool_id = &call_tag[6..6 + id_end];
                if let Some(json_start) = call_tag.find('{') {
                    if let Some(json_end) = call_tag.rfind('}') {
                        let json_str = &call_tag[json_start..=json_end];
                        match registry.execute(tool_id, json_str) {
                            Ok(res) => format!("\n<result>{}</result>\n", res),
                            Err(e) => format!(
                                "\n<result>Error executing '{}': {}. Ensure your JSON matches the schema.</result>\n",
                                tool_id, e
                            ),
                        }
                    } else {
                        format!(
                            "\n<result>Error: Missing JSON arguments in <call:{}> tag.</result>\n",
                            tool_id
                        )
                    }
                } else {
                    format!(
                        "\n<result>Error: No JSON arguments found for tool '{}'.</result>\n",
                        tool_id
                    )
                }
            } else {
                "\n<result>Error: Malformed <call> tag.</result>\n".to_string()
            };

            print!("{}", result);
            raw_response.clear(); // Reset buffer for next thought

            // Tokenize result and feed back
            let res_tokens = tokenizer.encode(result, true).map_err(anyhow::Error::msg)?;
            for token in res_tokens.get_ids() {
                let input = Tensor::new(&[*token], &Device::Cpu)?.unsqueeze(0)?;
                model.forward(&input, pos, &mut cache)?;
                pos += 1;
                current_tokens.push(*token);
            }
            continue;
        }

        // Buffer the text to handle split tokens (e.g. < | im | _ | end | >)
        let start_check = std::cmp::max(0, current_tokens.len() as i32 - 10) as usize;
        let suffix_tokens = &current_tokens[start_check..];
        let suffix_text = tokenizer
            .decode(suffix_tokens, true)
            .map_err(anyhow::Error::msg)?;

        if next_token == 0 || next_token == 2 || suffix_text.contains("<|im_end|>") {
            println!("\n[STOPPED]");
            break;
        }
    }
    println!("");
    Ok(())
}
