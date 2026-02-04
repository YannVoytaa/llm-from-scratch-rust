use candle_core::{D, Tensor};
use candle_nn::ops::log_softmax;

/// Calculates the Cross Entropy loss
/// logits: [Batch, Seq, Vocab]
/// targets: [Batch, Seq] (Token IDs)
pub fn cross_entropy(logits: &Tensor, targets: &Tensor) -> candle_core::Result<Tensor> {
    let (b, s, v) = logits.dims3()?;
    let targets = targets.reshape((b * s,))?;
    let logits = logits.reshape((b * s, v))?;

    // Log Softmax
    let log_probs = log_softmax(&logits, D::Minus1)?;

    // NLL Loss: pick the log_prob of the target token
    let loss = candle_nn::loss::nll(&log_probs, &targets)?;
    Ok(loss)
}
