use tokenizers::Tokenizer;

fn main() -> anyhow::Result<()> {
    let tokenizer = Tokenizer::from_file("tokenizer.json").map_err(anyhow::Error::msg)?;
    let encoding = tokenizer
        .encode("Hello, I am building an SLM!", true)
        .map_err(anyhow::Error::msg)?;
    println!("Tokens: {:?}", encoding.get_tokens()); // Tokens: ["Hello", ",", "ĠI", "Ġam", "Ġbuilding", "Ġan", "ĠSL", "M", "!"]
    println!("IDs: {:?}", encoding.get_ids()); // IDs: [19556, 28, 339, 744, 2194, 354, 21594, 61, 17]

    let decoded = tokenizer
        .decode(encoding.get_ids(), true)
        .map_err(anyhow::Error::msg)?;
    println!("Decoded: {}", decoded); // Decoded: Hello, I am building an SLM!

    Ok(())
}
