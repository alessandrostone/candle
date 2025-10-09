//! POINTS-Reader: Vision-Language Model for Document Text Extraction
//! https://github.com/TencentYoutuResearch/POINTS
//!
//! This example demonstrates how to use POINTS-Reader to extract text from document images.

#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

use clap::Parser;
use tokenizers::Tokenizer;

use candle::DType;
use candle_nn::VarBuilder;
use candle_transformers::models::points_reader;
use candle_transformers::models::qwen2_vl_processor::{Qwen2VLImageProcessor, Qwen2VLImageProcessorConfig};
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    /// Path to the POINTS-Reader model weights (SafeTensors format)
    /// Can be specified multiple times for sharded models
    #[arg(long)]
    model: Vec<PathBuf>,

    /// Path to the document image to process
    #[arg(long)]
    image: PathBuf,

    /// Path to tokenizer.json file (Qwen2.5 tokenizer)
    #[arg(long)]
    tokenizer: Option<PathBuf>,

    /// Extraction mode: general, table, formula, heading, ocr
    #[arg(long, default_value = "general")]
    mode: String,

    /// Maximum number of new tokens to generate
    #[arg(long, default_value = "512")]
    max_new_tokens: usize,

    /// Run on CPU rather than on GPU
    #[arg(long)]
    cpu: bool,

    /// Output format: markdown, json
    #[arg(long, default_value = "markdown")]
    output_format: String,

    /// Use greedy decoding instead of sampling
    #[arg(long)]
    greedy: bool,

    /// Use old direct convolution path (without preprocessor)
    #[arg(long)]
    use_direct_conv: bool,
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

    // Check for model files
    let model_files = if args.model.is_empty() {
        eprintln!("\n⚠️  POINTS-Reader model requires manual setup.\n");
        eprintln!("POINTS-Reader is a large vision-language model that needs:");
        eprintln!("  1. NaViT vision encoder weights (~2.4GB)");
        eprintln!("  2. Qwen2.5-3B language model weights (~12GB)");
        eprintln!("  3. Vision-language fusion adapter weights\n");
        eprintln!("Download using huggingface-cli:");
        eprintln!("  huggingface-cli download tencent/POINTS-Reader \\");
        eprintln!("      --local-dir ./tencent-points-reader \\");
        eprintln!("      --local-dir-use-symlinks False\n");
        eprintln!("Then run:");
        eprintln!("  cargo run --example points_reader --release -- \\");
        eprintln!("      --model tencent-points-reader/model-00001-of-00002.safetensors \\");
        eprintln!("      --model tencent-points-reader/model-00002-of-00002.safetensors \\");
        eprintln!("      --image document.png \\");
        eprintln!("      --mode general\n");
        anyhow::bail!("Model files required. Please download weights first.");
    } else {
        args.model
    };

    let device = candle_examples::device(args.cpu)?;
    println!("Using device: {:?}", device);

    // Use F16 on Metal/CUDA for faster inference, F32 on CPU
    let dtype = if device.is_cpu() { DType::F32 } else { DType::F16 };
    println!("Using dtype: {:?}", dtype);

    println!("Loading image: {:?}", args.image);

    // Load raw image without normalization (processor will handle it)
    // POINTS-Reader expects images at dynamic resolutions (multiples of 28)
    // Using 448x448 which is 16*28, a good balance for OCR tasks
    // IMPORTANT: Load as F32 first to avoid F16 quantization errors during preprocessing
    let raw_image = candle_examples::load_image_and_resize(&args.image, 448, 448)?;

    println!("Raw image loaded: {:?} (values in [0-255] range)", raw_image.shape());

    // Create Qwen2VL image processor with default config
    println!("\nInitializing Qwen2VL image processor...");
    let processor_config = Qwen2VLImageProcessorConfig::default();
    let processor = Qwen2VLImageProcessor::new(processor_config);

    // Process image: rescale, normalize, extract patches (in F32 for precision)
    println!("Processing image with Qwen2VL processor...");
    let (pixel_values, grid_thw) = processor.process(&raw_image)?;

    // Convert to target dtype and device AFTER preprocessing
    let pixel_values = pixel_values.to_device(&device)?.to_dtype(dtype)?;

    println!("✓ Image processed:");
    println!("   Patches: {:?}", pixel_values.shape());
    println!("   Grid (t,h,w): {:?}", grid_thw);

    println!("Loading POINTS-Reader model from {} file(s)...", model_files.len());

    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&model_files, dtype, &device)?
    };

    // Debug: Check if key tensors exist and have correct shapes
    println!("  Checking weight tensors...");
    if let Ok(emb) = vb.get((151936, 2048), "llm.model.embed_tokens.weight") {
        println!("  ✓ LLM embeddings: {:?}", emb.shape());
    } else {
        println!("  ⚠ LLM embeddings not found or wrong shape!");
    }

    if let Ok(proj_ln) = vb.get(1280, "vision_projector.ln_q.weight") {
        println!("  ✓ Vision projector LN: {:?}", proj_ln.shape());
    } else {
        println!("  ⚠ Vision projector LN not found!");
    }

    let mut model = points_reader::points_reader(vb)?;
    println!("✓ POINTS-Reader model loaded");

    // Build prompt with Qwen2-VL chat template
    // Format: <|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>PROMPT<|im_end|><|im_start|>assistant\n
    let base_prompt = match args.mode.as_str() {
        "table" => "Extract the table.",
        "formula" => "Extract formulas.",
        "heading" => "Extract headings.",
        _ => "Extract text.",  // Very simple prompt to avoid echoing
    };

    println!("\nExtraction mode: {}", args.mode);
    println!("Base prompt: {}\n", base_prompt);

    // Check if tokenizer is provided
    if args.tokenizer.is_none() {
        println!("╔════════════════════════════════════════════════════════════╗");
        println!("║                 TOKENIZER REQUIRED                         ║");
        println!("╠════════════════════════════════════════════════════════════╣");
        println!("║ To perform text generation, provide the tokenizer:        ║");
        println!("║                                                            ║");
        println!("║   --tokenizer candle-examples/examples/points_reader/\\    ║");
        println!("║               tencent-points-reader/tokenizer.json        ║");
        println!("║                                                            ║");
        println!("╚════════════════════════════════════════════════════════════╝");
        return Ok(());
    }

    // Load tokenizer
    println!("\nLoading tokenizer...");
    let tokenizer_path = args.tokenizer.unwrap();
    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow::anyhow!("Failed to load tokenizer from {:?}: {}", tokenizer_path, e))?;
    println!("✓ Tokenizer loaded");

    // Format prompt with Qwen2-VL chat template
    // Use the official POINTS-Reader prompt for best results
    let ocr_prompt = if args.mode == "ocr" || args.mode == "general" {
        "Please extract all the text from the image with the following requirements:\n\
1. Return tables in HTML format.\n\
2. Return all other text in Markdown format."
    } else {
        base_prompt
    };

    let formatted_prompt = format!(
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{}<|im_end|>\n<|im_start|>assistant\n",
        ocr_prompt
    );

    println!("\nEncoding prompt with chat template...");
    let encoding = tokenizer
        .encode(formatted_prompt, false)
        .map_err(|e| anyhow::anyhow!("Failed to encode prompt: {}", e))?;
    let prompt_tokens: Vec<u32> = encoding.get_ids().to_vec();
    println!("✓ Prompt encoded: {} tokens", prompt_tokens.len());
    println!("   Chat format: <|im_start|>user + <|vision_*|> + text + <|im_end|> + <|im_start|>assistant");

    // Configure generation with exact HuggingFace recommended settings
    let gen_config = if args.greedy {
        points_reader::GenerationConfig {
            max_new_tokens: args.max_new_tokens,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            do_sample: false,
        }
    } else {
        points_reader::GenerationConfig {
            max_new_tokens: args.max_new_tokens,
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            repetition_penalty: 1.05,
            do_sample: true,
        }
    };

    println!("\n🤖 Generating text (max {} tokens)...", args.max_new_tokens);
    println!("   Configuration: temp={}, top_p={}, top_k={}, rep_penalty={}",
             gen_config.temperature, gen_config.top_p, gen_config.top_k, gen_config.repetition_penalty);

    let generated_tokens = if args.use_direct_conv {
        println!("   (Using DIRECT CONVOLUTION path - old implementation)");
        // Load image with normalization for direct conv path
        let image_for_conv = candle_examples::imagenet::load_image_with_std_mean(
            &args.image,
            448,
            &[0.48145466, 0.4578275, 0.40821073],
            &[0.26862954, 0.26130258, 0.27577711],
        )?
        .to_device(&device)?
        .to_dtype(dtype)?;
        model.generate_with_config(&image_for_conv.unsqueeze(0)?, &prompt_tokens, &gen_config)?
    } else {
        println!("   (Using PREPROCESSOR path - new implementation with Qwen2VLImageProcessor)");
        model.generate_with_config_preprocessed(&pixel_values, grid_thw, &prompt_tokens, &gen_config)?
    };
    println!("✓ Generated {} tokens total", generated_tokens.len());

    // Decode output (only the newly generated tokens, skip the prompt)
    println!("\nDecoding output...");
    let new_tokens = &generated_tokens[prompt_tokens.len()..];
    println!("✓ Decoding {} new tokens (skipping {} prompt tokens)", new_tokens.len(), prompt_tokens.len());
    println!("   Generated token IDs: {:?}", new_tokens);

    let generated_text = tokenizer
        .decode(new_tokens, true)
        .map_err(|e| anyhow::anyhow!("Failed to decode tokens: {}", e))?;

    // Display results
    println!("\n╔════════════════════════════════════════════════════════════╗");
    println!("║                    EXTRACTED TEXT                          ║");
    println!("╚════════════════════════════════════════════════════════════╝\n");
    println!("{}", generated_text);
    println!("\n════════════════════════════════════════════════════════════");

    Ok(())
}
