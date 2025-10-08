//! POINTS-Reader: Vision-Language Model for Document Text Extraction
//! https://github.com/TencentYoutuResearch/POINTS
//!
//! This example demonstrates how to use POINTS-Reader to extract text from document images.

#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

use clap::Parser;

use candle::{DType, Module};
use candle_nn::VarBuilder;
use candle_transformers::models::points_reader;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    /// Path to the POINTS-Reader model weights (SafeTensors format)
    #[arg(long)]
    model: Option<PathBuf>,

    /// Path to the document image to process
    #[arg(long)]
    image: PathBuf,

    /// Extraction mode: general, table, formula, heading, ocr
    #[arg(long, default_value = "general")]
    mode: String,

    /// Run on CPU rather than on GPU
    #[arg(long)]
    cpu: bool,

    /// Output format: markdown, json
    #[arg(long, default_value = "markdown")]
    output_format: String,
}

fn get_prompt(mode: &str) -> &'static str {
    match mode {
        "table" => points_reader::DocumentPrompts::table_prompt(),
        "formula" => points_reader::DocumentPrompts::formula_prompt(),
        "heading" => points_reader::DocumentPrompts::heading_prompt(),
        "ocr" => points_reader::DocumentPrompts::ocr_prompt(),
        _ => points_reader::DocumentPrompts::extraction_prompt(),
    }
}

pub fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    // Check for model file
    let model_file = match args.model {
        None => {
            eprintln!("\n⚠️  POINTS-Reader model requires manual setup.\n");
            eprintln!("POINTS-Reader is a large vision-language model that needs:");
            eprintln!("  1. NaViT vision encoder weights (~2.4GB)");
            eprintln!("  2. Qwen2.5-3B language model weights (~12GB)");
            eprintln!("  3. Vision-language fusion adapter weights\n");
            eprintln!("Model download options:");
            eprintln!("  - Official: https://github.com/TencentYoutuResearch/POINTS");
            eprintln!("  - HuggingFace: https://huggingface.co/Tencent/POINTS-Reader\n");
            eprintln!("After downloading, convert to SafeTensors using:");
            eprintln!("  python scripts/convert_points_weights.py \\\n");
            eprintln!("      --input <pytorch_checkpoint> \\\n");
            eprintln!("      --output points_reader.safetensors\n");
            eprintln!("Then run:");
            eprintln!("  cargo run --example points_reader --release -- \\");
            eprintln!("      --model points_reader.safetensors \\");
            eprintln!("      --image document.png \\");
            eprintln!("      --mode general\n");
            anyhow::bail!("Model file required. Please download and convert weights first.");
        }
        Some(model) => model,
    };

    let device = candle_examples::device(args.cpu)?;

    println!("Loading image: {:?}", args.image);
    let image = candle_examples::imagenet::load_image224(args.image)?
        .to_device(&device)?;
    println!("Image loaded: {:?}", image.shape());

    println!("Loading POINTS-Reader model...");
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&[model_file], DType::F32, &device)?
    };

    let model = points_reader::points_reader(vb)?;
    println!("✓ POINTS-Reader model loaded");

    // Get vision features
    println!("\nExtracting visual features...");
    let vision_features = model.get_vision_prefix(&image.unsqueeze(0)?)?;
    println!("✓ Vision features extracted: {:?}", vision_features.shape());

    // Display prompt being used
    let prompt = get_prompt(&args.mode);
    println!("\nExtraction mode: {}", args.mode);
    println!("Prompt: {}\n", prompt);

    println!("╔════════════════════════════════════════════════════════════╗");
    println!("║                  TEXT GENERATION REQUIRED                  ║");
    println!("╠════════════════════════════════════════════════════════════╣");
    println!("║ Vision features have been extracted successfully.         ║");
    println!("║                                                            ║");
    println!("║ To complete text extraction, you need to:                 ║");
    println!("║                                                            ║");
    println!("║ 1. Load a tokenizer (Qwen2.5 tokenizer.json)              ║");
    println!("║ 2. Encode the prompt to token IDs                         ║");
    println!("║ 3. Implement autoregressive text generation:              ║");
    println!("║    - Use vision features as prefix                        ║");
    println!("║    - Call language model iteratively                      ║");
    println!("║    - Sample/beam search for next tokens                   ║");
    println!("║    - Stop at EOS token or max length                      ║");
    println!("║ 4. Decode generated tokens to text                        ║");
    println!("║                                                            ║");
    println!("║ See the README for a complete Python reference            ║");
    println!("║ implementation of the generation loop.                    ║");
    println!("╚════════════════════════════════════════════════════════════╝");

    println!("\nVision encoder output shape: {:?}", vision_features.shape());
    println!("Ready for language model generation!");

    // Show some statistics about the visual features
    let features_flat = vision_features.flatten_all()?;
    let features_vec = features_flat.to_vec1::<f32>()?;
    let mean: f32 = features_vec.iter().sum::<f32>() / features_vec.len() as f32;
    let variance: f32 = features_vec
        .iter()
        .map(|x| (x - mean).powi(2))
        .sum::<f32>()
        / features_vec.len() as f32;

    println!("\n📊 Vision Features Statistics:");
    println!("  - Number of tokens: {}", vision_features.dim(1)?);
    println!("  - Hidden dimension: {}", vision_features.dim(2)?);
    println!("  - Mean activation: {:.4}", mean);
    println!("  - Std deviation: {:.4}", variance.sqrt());

    Ok(())
}
