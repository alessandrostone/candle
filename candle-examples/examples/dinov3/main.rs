//! DINOv3: Scaling Up Visual Foundation Models
//! https://github.com/facebookresearch/dinov3

#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

use clap::Parser;

use candle::{DType, IndexOp, D};
use candle_nn::{Module, VarBuilder};
use candle_transformers::models::dinov3;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: Option<String>,

    #[arg(long)]
    image: String,

    /// Model variant: small, small-plus, base, large, huge-plus, giant-7b
    #[arg(long, default_value = "base")]
    variant: String,

    /// Run on CPU rather than on GPU.
    #[arg(long)]
    cpu: bool,
}

pub fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    // Check for model file first before loading image
    let model_file = match args.model {
        None => {
            eprintln!("\n⚠️  DINOv3 models require manual download from HuggingFace.");
            eprintln!("\nDINOv3 models are gated and require you to:");
            eprintln!("  1. Accept the license at: https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m");
            eprintln!("  2. Login with: huggingface-cli login");
            eprintln!("  3. Download manually using Python:");
            eprintln!();
            eprintln!("     from huggingface_hub import hf_hub_download");
            eprintln!("     path = hf_hub_download('facebook/dinov3-vitb16-pretrain-lvd1689m',");
            eprintln!("                            'model.safetensors')");
            eprintln!();
            eprintln!("Available model variants:");
            eprintln!("  - facebook/dinov3-vits16-pretrain-lvd1689m  (small,  21M params)");
            eprintln!("  - facebook/dinov3-vitb16-pretrain-lvd1689m  (base,   86M params)");
            eprintln!("  - facebook/dinov3-vitl16-pretrain-lvd1689m  (large, 300M params)");
            eprintln!("  - facebook/dinov3-vitg16-pretrain-lvd1689m  (giant,  1B  params)");
            eprintln!();
            eprintln!("Then run:");
            eprintln!("  cargo run --example dinov3 --release -- \\");
            eprintln!("      --model <path/to/model.safetensors> \\");
            eprintln!("      --variant {} \\", args.variant);
            eprintln!("      --image {}", args.image);
            eprintln!();
            anyhow::bail!("Model file required. Please download from HuggingFace first.");
        }
        Some(model) => PathBuf::from(model),
    };

    let device = candle_examples::device(args.cpu)?;

    let image = candle_examples::imagenet::load_image224(args.image)?.to_device(&device)?;
    println!("loaded image {image:?}");

    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[model_file], DType::F32, &device)? };

    let model = match args.variant.as_str() {
        "small" => dinov3::vit_small(vb)?,
        "small-plus" => dinov3::vit_small_plus(vb)?,
        "base" => dinov3::vit_base(vb)?,
        "large" => dinov3::vit_large(vb)?,
        "giant" => dinov3::vit_giant(vb)?,
        "huge-plus" => dinov3::vit_huge_plus(vb)?,
        "giant-7b" => dinov3::vit_giant_7b(vb)?,
        _ => anyhow::bail!("invalid variant: {}", args.variant),
    };

    println!("DINOv3 {} model built", args.variant);

    let output = model.forward(&image.unsqueeze(0)?)?;

    // Check if this is a classification model (has head) or feature extraction model
    let output_dim = output.dim(D::Minus1)?;

    if output_dim == 1000 {
        // Classification model - output is logits
        println!("\nClassification model detected (output dim: {})", output_dim);
        let prs = candle_nn::ops::softmax(&output, D::Minus1)?
            .i(0)?
            .to_vec1::<f32>()?;
        let mut prs = prs.iter().enumerate().collect::<Vec<_>>();
        prs.sort_by(|(_, p1), (_, p2)| p2.total_cmp(p1));

        println!("\nTop 5 predictions:");
        for &(category_idx, pr) in prs.iter().take(5) {
            println!(
                "{:24}: {:.2}%",
                candle_examples::imagenet::CLASSES[category_idx],
                100. * pr
            );
        }
    } else {
        // Feature extraction model - output is CLS token features
        println!("\nFeature extraction model detected (output dim: {})", output_dim);
        println!("CLS token feature shape: {:?}", output.shape());

        // Compute L2 norm of features
        let features = output.i(0)?.to_vec1::<f32>()?;
        let l2_norm: f32 = features.iter().map(|x| x * x).sum::<f32>().sqrt();

        println!("Feature L2 norm: {:.4}", l2_norm);
        println!("Feature vector (first 10 dims): {:?}", &features[..10.min(features.len())]);
        println!("\nℹ️  This is a pre-training model without a classification head.");
        println!("   Use these features for downstream tasks like:");
        println!("   - Image retrieval (cosine similarity)");
        println!("   - Clustering");
        println!("   - Fine-tuning on custom datasets");
    }
    Ok(())
}
