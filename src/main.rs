mod model;
use candle_core::{Device, Tensor};

use crate::model::RMSNorm;

fn main() -> anyhow::Result<()> {
    let norm = RMSNorm::new(3)?;
    let x = Tensor::new(&[10.0, 20.0, 30.0], &Device::Cpu)?;
    let y = norm.forward(&x)?;

    // Square: 10^2 + 20^2 + 30^2 = 1400
    // Mean: 1400 / 3 ~ 466.67
    // Root (RMS): \sqrt{466.67} ~ 21.60
    // Final Vector: [10/21.6, 20/21.6, 30/21.6] ~ [0.463, 0.926, 1.389]

    println!("{:?}", y.to_vec1::<f64>()?); // [0.4629100449265253, 0.9258200898530506, 1.388730134779576]

    Ok(())
}
