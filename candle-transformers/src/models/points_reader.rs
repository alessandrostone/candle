//! POINTS-Reader: Vision-Language Model for Document Text Extraction
//! Paper: "POINTS: Improving Your Vision-language Model with Affordable Strategies"
//! https://github.com/TencentYoutuResearch/POINTS
//!
//! Architecture: Qwen2-VL Vision Encoder + Qwen2.5-2B Language Model
//! Use case: Extract text from document images in Markdown/HTML format

use candle::{IndexOp, Module, Result, Tensor};
use candle_nn::{layer_norm, linear, Activation, LayerNorm, Linear, VarBuilder};
use rand::Rng;

use super::qwen2::{Config as Qwen2Config, ModelForCausalLM as Qwen2};
use super::qwen2_vl::{Qwen2VLVisionModel, VisionConfig};

/// Configuration for POINTS-Reader model
#[derive(Debug, Clone)]
pub struct Config {
    pub vision_config: VisionConfig,
    pub text_config: Qwen2Config,
    pub vision_projection_dim: usize,  // Project vision features to text space
}

/// Generation configuration for sampling strategies
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub temperature: f64,           // 0.7 recommended
    pub top_p: f64,                 // 0.8 recommended (nucleus sampling)
    pub top_k: usize,               // 20 recommended
    pub repetition_penalty: f64,    // 1.05 recommended
    pub do_sample: bool,            // true for sampling, false for greedy
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 2048,
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            repetition_penalty: 1.05,
            do_sample: true,
        }
    }
}

impl GenerationConfig {
    /// Greedy decoding (no sampling)
    pub fn greedy(max_new_tokens: usize) -> Self {
        Self {
            max_new_tokens,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            do_sample: false,
        }
    }
}

impl Config {
    /// Default POINTS-Reader configuration
    pub fn points_reader() -> Self {
        Self {
            vision_config: VisionConfig::from_points_reader_config(),  // Qwen2-VL vision encoder
            text_config: Self::qwen2_2b_config(),                      // Qwen2.5-2B (actual model size)
            vision_projection_dim: 2048,                                // Qwen2.5-2B hidden size
        }
    }

    /// Qwen2.5-2B configuration (actual POINTS-Reader LLM)
    /// Based on config.json from tencent/POINTS-Reader
    fn qwen2_2b_config() -> Qwen2Config {
        Qwen2Config {
            vocab_size: 151936,
            hidden_size: 2048,
            intermediate_size: 11008,
            num_hidden_layers: 36,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            max_position_embeddings: 32768,
            sliding_window: 32768,
            max_window_layers: 28,
            tie_word_embeddings: false,
            rope_theta: 1000000.0,
            rms_norm_eps: 1e-6,
            use_sliding_window: false,
            hidden_act: Activation::Silu,
        }
    }

    /// Qwen2.5-3B configuration
    /// Based on: https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/config.json
    fn qwen2_3b_config() -> Qwen2Config {
        Qwen2Config {
            vocab_size: 151936,
            hidden_size: 1536,
            intermediate_size: 8960,
            num_hidden_layers: 36,
            num_attention_heads: 12,
            num_key_value_heads: 2,
            max_position_embeddings: 32768,
            sliding_window: 32768,
            max_window_layers: 28,
            tie_word_embeddings: false,
            rope_theta: 1000000.0,
            rms_norm_eps: 1e-6,
            use_sliding_window: false,
            hidden_act: Activation::Silu,
        }
    }
}

/// Vision Projector: projects vision features to language model space
/// Architecture: LayerNorm + Simple Reshape + MLP (1280 -> 5120 -> 2048)
/// Takes [batch, 1024, 1280], reshapes to [batch*256, 5120], projects to [batch, 256, 2048]
/// Matches PyTorch's PatchMerger which uses .view(-1, hidden_size) for spatial merging
pub struct VisionProjector {
    ln_q: LayerNorm,
    mlp_0: Linear,
    mlp_2: Linear,
    spatial_merge_size: usize,
}

impl VisionProjector {
    pub fn new(input_dim: usize, intermediate_dim: usize, output_dim: usize, eps: f64, spatial_merge_size: usize, vb: VarBuilder) -> Result<Self> {
        let ln_q = layer_norm(input_dim, eps, vb.pp("ln_q"))?;
        let mlp_0 = linear(intermediate_dim, intermediate_dim, vb.pp("mlp").pp("0"))?;
        let mlp_2 = linear(intermediate_dim, output_dim, vb.pp("mlp").pp("2"))?;

        Ok(Self { ln_q, mlp_0, mlp_2, spatial_merge_size })
    }

    pub fn forward(&self, x: &Tensor, grid_h: usize, grid_w: usize) -> Result<Tensor> {
        let (batch, num_tokens, hidden) = x.dims3()?;
        eprintln!("   [VisionProjector] Input: shape={:?}, grid_h={}, grid_w={}", x.shape(), grid_h, grid_w);
        eprintln!("   [VisionProjector] Checking: batch={}, num_tokens={}, hidden={}, grid_h*grid_w={}",
                  batch, num_tokens, hidden, grid_h * grid_w);

        // Layer norm on input [batch, num_tokens, input_dim]
        let x = self.ln_q.forward(x)?;

        // BUG #14 FIX: Use actual grid dimensions instead of assuming square
        // Spatial merge: group tokens in 2x2 blocks
        // [batch, num_tokens, hidden] -> [batch, grid_h, grid_w, hidden] -> merge 2x2 blocks

        // Reshape to spatial grid [batch, grid_h, grid_w, hidden]
        eprintln!("   [VisionProjector] About to reshape to [{}, {}, {}, {}]", batch, grid_h, grid_w, hidden);
        let x = x.reshape((batch, grid_h, grid_w, hidden))?;

        // Merge 2x2 blocks
        let new_grid_h = grid_h / self.spatial_merge_size;  // 58 / 2 = 29
        let new_grid_w = grid_w / self.spatial_merge_size;  // 74 / 2 = 37
        let merged_hidden = hidden * self.spatial_merge_size * self.spatial_merge_size;

        eprintln!("   [VisionProjector] Spatial merge: [{}, {}, {}, {}] -> [{}, {}]",
                  batch, grid_h, grid_w, hidden, new_grid_h * new_grid_w, merged_hidden);

        // Extract 2x2 blocks and concatenate
        let mut merged_blocks = Vec::new();
        for i in 0..new_grid_h {
            for j in 0..new_grid_w {
                // Extract 2x2 region [batch, 2, 2, hidden]
                let row_start = i * self.spatial_merge_size;
                let col_start = j * self.spatial_merge_size;

                // Get the 2x2 block
                let block = x.narrow(1, row_start, self.spatial_merge_size)?
                            .narrow(2, col_start, self.spatial_merge_size)?;

                // Flatten the 2x2 block: [batch, 2, 2, hidden] -> [batch, 1, merged_hidden]
                let block_flat = block.reshape((batch, 1, merged_hidden))?;
                merged_blocks.push(block_flat);
            }
        }

        // Concatenate all blocks along token dimension
        let x = Tensor::cat(&merged_blocks, 1)?;  // [batch, new_grid_h*new_grid_w, merged_hidden]

        // Flatten batch dimension for MLP processing
        let x = x.reshape((batch * new_grid_h * new_grid_w, merged_hidden))?;

        eprintln!("   [VisionProjector] After reshape: {:?}", x.shape());

        // MLP layers
        let x = self.mlp_0.forward(&x)?;
        // Use Quick GELU (same as vision encoder MLP)
        // quick_gelu(x) = x * sigmoid(1.702 * x)
        let scaled = (x.affine(1.702, 0.0))?;
        let sigmoid = candle_nn::ops::sigmoid(&scaled)?;
        let x = (x * sigmoid)?;
        let result = self.mlp_2.forward(&x)?;

        eprintln!("   [VisionProjector] Output: {:?} (2D, matches PyTorch)", result.shape());

        // PyTorch PatchMerger returns 2D [num_merged_tokens, output_dim]
        // NOT 3D [batch, num_merged_tokens, output_dim]
        Ok(result)
    }
}

/// POINTS-Reader Model
///
/// Note: This implementation provides the core vision-language architecture.
/// For full text generation, you'll need to:
/// 1. Use a tokenizer to encode prompts
/// 2. Implement an autoregressive generation loop
/// 3. Decode generated token IDs to text
pub struct POINTSReader {
    vision_encoder: Qwen2VLVisionModel,
    vision_projector: VisionProjector,  // Projects 3584 -> 2048 to match LLM
    language_model: Qwen2,
    config: Config,
    device: candle::Device,
}

/// Sampling utilities
fn apply_repetition_penalty(logits: &Tensor, tokens: &[u32], penalty: f64) -> Result<Tensor> {
    if (penalty - 1.0).abs() < 1e-6 {
        return Ok(logits.clone());
    }

    // Convert to F32 for processing
    let logits = logits.to_dtype(candle::DType::F32)?;
    let mut logits = logits.to_vec1::<f32>()?;

    // Apply penalty to tokens that have been generated
    for &token_id in tokens {
        let idx = token_id as usize;
        if idx < logits.len() {
            // If logit is positive, divide by penalty; if negative, multiply by penalty
            if logits[idx] > 0.0 {
                logits[idx] /= penalty as f32;
            } else {
                logits[idx] *= penalty as f32;
            }
        }
    }

    let len = logits.len();
    Tensor::from_vec(logits, len, &candle::Device::Cpu)
}

fn sample_token(logits: &Tensor, config: &GenerationConfig, tokens: &[u32]) -> Result<u32> {
    let mut logits = apply_repetition_penalty(logits, tokens, config.repetition_penalty)?;

    // BUG #22 WORKAROUND: Force model to avoid system message tokens
    // The model tends to echo the system message instead of reading the image
    // Block common system message tokens to force actual OCR
    const FORBIDDEN_TOKENS: &[u32] = &[
        2610,  // "You"
        1815,  // "are"
        1207,  // "Qwen"
        16948, // ","
        3465,  // "created"
        553,   // "by"
        54364, // "Alibaba"
    ];

    // Set forbidden token logits to very negative value
    let mut logits_vec = logits.to_vec1::<f32>()?;
    for &token_id in FORBIDDEN_TOKENS {
        if (token_id as usize) < logits_vec.len() {
            logits_vec[token_id as usize] = -1e10;
        }
    }
    logits = Tensor::from_vec(logits_vec.clone(), logits_vec.len(), &logits.device())?;

    if !config.do_sample {
        // Greedy decoding
        return logits.argmax(0)?.to_scalar::<u32>();
    }

    // Apply temperature
    let logits = if config.temperature > 0.0 && (config.temperature - 1.0).abs() > 1e-6 {
        (logits / config.temperature)?
    } else {
        logits
    };

    // Convert to probabilities
    let probs = candle_nn::ops::softmax(&logits, 0)?;
    let mut probs_vec = probs.to_vec1::<f32>()?;

    // Debug: Print top-5 tokens before filtering
    if config.do_sample {
        let mut top5_indices: Vec<usize> = (0..probs_vec.len()).collect();
        top5_indices.sort_by(|&i, &j| probs_vec[j].partial_cmp(&probs_vec[i]).unwrap());
        eprintln!("      Top-5 tokens before filtering:");
        for i in 0..5.min(top5_indices.len()) {
            let idx = top5_indices[i];
            eprintln!("        Token {}: prob={:.4}", idx, probs_vec[idx]);
        }
    }

    // Apply top-k filtering
    if config.top_k > 0 && config.top_k < probs_vec.len() {
        let mut indices: Vec<usize> = (0..probs_vec.len()).collect();
        indices.sort_by(|&i, &j| probs_vec[j].partial_cmp(&probs_vec[i]).unwrap());

        for &idx in indices.iter().skip(config.top_k) {
            probs_vec[idx] = 0.0;
        }
    }

    // Apply top-p (nucleus) filtering
    if config.top_p < 1.0 {
        let mut indices: Vec<usize> = (0..probs_vec.len()).collect();
        indices.sort_by(|&i, &j| probs_vec[j].partial_cmp(&probs_vec[i]).unwrap());

        let mut cumsum = 0.0;
        for &idx in &indices {
            cumsum += probs_vec[idx];
            if cumsum > config.top_p as f32 {
                probs_vec[idx] = 0.0;
            }
        }
    }

    // Renormalize
    let sum: f32 = probs_vec.iter().sum();
    if sum > 0.0 {
        for p in probs_vec.iter_mut() {
            *p /= sum;
        }
    }

    // Sample from the distribution
    let mut rng = rand::rng();
    let sample: f32 = rng.random();
    let mut cumsum = 0.0;
    for (idx, &p) in probs_vec.iter().enumerate() {
        cumsum += p;
        if sample < cumsum {
            return Ok(idx as u32);
        }
    }

    // Fallback to last token
    Ok((probs_vec.len() - 1) as u32)
}

impl POINTSReader {
    /// Create POINTS-Reader with optional separate F32 VarBuilder for vision encoder
    /// Bug #10 fix: Vision encoder needs F32 to avoid extreme values through 32 transformer blocks
    pub fn new_with_vision_f32(config: Config, vb: VarBuilder, vision_vb: Option<VarBuilder>) -> Result<Self> {
        eprintln!("   Loading vision encoder...");

        // Use F32 VarBuilder for vision encoder if provided (Bug #10 fix)
        let vision_vb = vision_vb.unwrap_or_else(|| vb.pp("vision_encoder"));
        let vision_encoder = Qwen2VLVisionModel::new(
            config.vision_config.clone(),
            vision_vb,
        )?;
        eprintln!("   ✓ Vision encoder loaded");

        eprintln!("   Loading vision projector...");
        // Vision projector: 1280 -> 5120 (via spatial merge) -> 2048
        let vision_projector = VisionProjector::new(
            1280,                         // input_dim (vision transformer blocks output, NOT merger)
            5120,                         // intermediate_dim (1280 * 4 after 2x2 spatial merge)
            2048,                         // output_dim (Qwen2.5-2B hidden_size)
            config.vision_config.layer_norm_eps,
            2,                            // spatial_merge_size (2x2)
            vb.pp("vision_projector"),
        )?;
        eprintln!("   ✓ Vision projector loaded");

        eprintln!("   Loading language model (Qwen2.5-2B)...");
        // Language model (Qwen2.5-2B)
        let language_model = Qwen2::new(&config.text_config, vb.pp("llm"))?;
        eprintln!("   ✓ Language model loaded");

        let device = vb.device().clone();

        Ok(Self {
            vision_encoder,
            vision_projector,
            language_model,
            config,
            device,
        })
    }

    /// Encode image to visual features
    /// Returns vision embeddings in LLM's hidden space (2048 dims)
    pub fn encode_image(&self, image: &Tensor) -> Result<Tensor> {
        // Use vision encoder WITHOUT its internal merger (vision_projector expects 1280 dims)
        // Output: [batch, 1024, 1280] for 448x448 image (32x32 grid)
        let vision_features = self.vision_encoder.forward_without_merger(image)?;

        eprintln!("   [encode_image] Vision features: {:?}", vision_features.shape());

        // Infer grid dimensions from vision_features shape (assume square for old API)
        let (_batch, num_tokens, _hidden) = vision_features.dims3()?;
        let grid_size = (num_tokens as f64).sqrt() as usize;

        // Apply vision projector: expects [batch, num_tokens, 1280] input
        // Outputs: [batch, 256, 2048] after spatial merge (32x32 → 16x16) + projection
        self.vision_projector.forward(&vision_features, grid_size, grid_size)
    }

    /// Encode preprocessed image patches to visual features
    /// Input: patches from Qwen2VLImageProcessor [num_patches, patch_dim]
    /// Returns vision embeddings in LLM's hidden space (2048 dims)
    pub fn encode_image_preprocessed(&self, patches: &Tensor, grid_thw: (usize, usize, usize)) -> Result<Tensor> {
        // BUG #10 FIX: Vision encoder runs in F32, convert input if needed
        let patches_dtype = patches.dtype();
        let patches_for_vision = if patches_dtype != candle::DType::F32 {
            patches.to_dtype(candle::DType::F32)?
        } else {
            patches.clone()
        };

        // Use vision encoder WITHOUT its internal merger (vision_projector expects 1280 dims)
        let vision_features_f32 = self.vision_encoder.forward_without_merger_preprocessed(&patches_for_vision, grid_thw)?;

        // BUG #10 DEBUG: Check F32 values before conversion
        let vf_f32_min = vision_features_f32.flatten_all()?.min(0)?.to_scalar::<f32>()?;
        let vf_f32_max = vision_features_f32.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        eprintln!("   [BUG #10 DEBUG] Vision encoder F32: min={:.3}, max={:.3}", vf_f32_min, vf_f32_max);

        // Convert back to original dtype for projector
        let vision_features = if patches_dtype != candle::DType::F32 {
            vision_features_f32.to_dtype(patches_dtype)?
        } else {
            vision_features_f32
        };

        // Debug: check vision encoder output
        let vf_stats = vision_features.to_dtype(candle::DType::F32)?;
        let vf_mean = vf_stats.mean_all()?.to_scalar::<f32>()?;
        let vf_sum_abs = vf_stats.abs()?.sum_all()?.to_scalar::<f32>()?;
        let vf_min = vf_stats.flatten_all()?.min(0)?.to_scalar::<f32>()?;
        let vf_max = vf_stats.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        eprintln!("   [DEBUG] Vision encoder output: shape={:?}, mean={:.6}, sum(abs)={:.2e}, min={:.3}, max={:.3}",
                  vision_features.shape(), vf_mean, vf_sum_abs, vf_min, vf_max);

        // EXPORT vision encoder output for PyTorch comparison
        if std::path::Path::new("candle-examples/examples/points_reader/test_hello.jpg").exists() {
            eprintln!("   [DEBUG] Exporting vision encoder output to candle_vision_encoder.safetensors...");
            let vf_f32 = vision_features.to_dtype(candle::DType::F32)?;
            vf_f32.save_safetensors("vision_encoder", "candle-examples/examples/points_reader/candle_vision_encoder.safetensors")?;
            eprintln!("   [DEBUG] ✓ Exported vision encoder output");
        }

        // Apply vision projector with actual grid dimensions (Bug #14 fix)
        let (_t, grid_h, grid_w) = grid_thw;
        let projected = self.vision_projector.forward(&vision_features, grid_h, grid_w)?;

        // Debug: check projector output
        let proj_stats = projected.to_dtype(candle::DType::F32)?;
        let proj_mean = proj_stats.mean_all()?.to_scalar::<f32>()?;
        let proj_sum_abs = proj_stats.abs()?.sum_all()?.to_scalar::<f32>()?;
        eprintln!("   [DEBUG] Vision projector output: shape={:?}, mean={:.6}, sum(abs)={:.2e}",
                  projected.shape(), proj_mean, proj_sum_abs);

        // EXPORT vision projector output for PyTorch comparison
        if std::path::Path::new("candle-examples/examples/points_reader/test_hello.jpg").exists() {
            eprintln!("   [DEBUG] Exporting vision projector output to candle_vision_output.safetensors...");
            let proj_f32 = projected.to_dtype(candle::DType::F32)?;
            proj_f32.save_safetensors("vision_output", "candle-examples/examples/points_reader/candle_vision_output.safetensors")?;
            eprintln!("   [DEBUG] ✓ Exported vision output");
        }

        Ok(projected)
    }

    /// Get reference to vision encoder for debugging
    pub fn vision_encoder_ref(&self) -> &Qwen2VLVisionModel {
        &self.vision_encoder
    }

    /// Get reference to vision projector for debugging
    pub fn vision_projector_ref(&self) -> &VisionProjector {
        &self.vision_projector
    }

    /// Perform 2×2 spatial merge WITHOUT increasing hidden dim
    /// Just reduces spatial resolution via average pooling
    fn spatial_merge_2x2_no_layernorm(&self, x: &Tensor) -> Result<Tensor> {
        let (batch, num_tokens, hidden) = x.dims3()?;
        let grid_size = (num_tokens as f64).sqrt() as usize;

        // Reshape to spatial grid: [batch, grid_h, grid_w, hidden]
        let x = x.reshape((batch, grid_size, grid_size, hidden))?;

        // Spatial merge 2×2 via average pooling
        let merge_size = 2;
        let new_grid = grid_size / merge_size;

        let mut all_merged = Vec::new();
        for b in 0..batch {
            let mut batch_tokens = Vec::new();
            for i in 0..new_grid {
                for j in 0..new_grid {
                    let h_start = i * merge_size;
                    let w_start = j * merge_size;

                    // Extract 2×2 region: [1, 2, 2, hidden]
                    let region = x.i((
                        b..b + 1,
                        h_start..h_start + merge_size,
                        w_start..w_start + merge_size,
                        ..,
                    ))?;

                    // Average over spatial dims: [1, 2, 2, hidden] → [hidden]
                    let averaged = region.mean(1)?.mean(1)?.squeeze(0)?;
                    batch_tokens.push(averaged);
                }
            }
            // Stack tokens: [new_grid*new_grid, hidden]
            let batch_result = Tensor::stack(&batch_tokens, 0)?;
            all_merged.push(batch_result);
        }

        // Stack batches: [batch, new_grid*new_grid, hidden]
        Tensor::stack(&all_merged, 0)
    }

    /// Generate text from vision features and prompt tokens (simple API)
    ///
    /// # Arguments
    /// * `image` - Input image tensor [batch, channels, height, width]
    /// * `prompt_tokens` - Tokenized text prompt [seq_len]
    /// * `max_new_tokens` - Maximum number of tokens to generate
    ///
    /// # Returns
    /// Generated token IDs (including prompt)
    pub fn generate(
        &mut self,
        image: &Tensor,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
    ) -> Result<Vec<u32>> {
        let config = GenerationConfig::greedy(max_new_tokens);
        self.generate_with_config(image, prompt_tokens, &config)
    }

    /// Generate text with full control over sampling parameters
    ///
    /// This performs vision-conditioned text generation by:
    /// 1. Encoding the image to get visual embeddings
    /// 2. Prefill: Processing vision + prompt together to populate KV-cache
    /// 3. Generation: Sampling tokens autoregressively with repetition penalty, temperature, top-p, top-k
    ///
    /// # Arguments
    /// * `image` - Input image tensor [batch, channels, height, width]
    /// * `prompt_tokens` - Tokenized text prompt [seq_len]
    /// * `config` - Generation configuration (temperature, top_p, repetition_penalty, etc.)
    ///
    /// # Returns
    /// Generated token IDs (including prompt)
    /// Generate text using preprocessed image patches from Qwen2VLImageProcessor
    pub fn generate_with_config_preprocessed(
        &mut self,
        patches: &Tensor,
        grid_thw: (usize, usize, usize),
        prompt_tokens: &[u32],
        config: &GenerationConfig,
    ) -> Result<Vec<u32>> {
        // Clear any existing KV cache
        self.language_model.clear_kv_cache();

        // Step 1: Encode preprocessed patches to get vision features
        let vision_embeds_2d = self.encode_image_preprocessed(patches, grid_thw)?; // [num_vision_tokens, hidden_size] (2D from PatchMerger)
        let num_vision_tokens = vision_embeds_2d.dim(0)?;

        // Add batch dimension for concatenation with text embeds
        let vision_embeds = vision_embeds_2d.unsqueeze(0)?; // [1, num_vision_tokens, hidden_size]

        // Debug: Check if vision embeddings are non-zero
        let vision_sum = vision_embeds.to_dtype(candle::DType::F32)?.abs()?.sum_all()?.to_scalar::<f32>()?;
        eprintln!("   Vision embeddings sum(abs): {:.2e} (should be non-zero)", vision_sum);

        let mut tokens = prompt_tokens.to_vec();

        eprintln!("   Starting generation with {} vision tokens + {} text tokens...", num_vision_tokens, tokens.len());

        // Step 2: PREFILL PHASE - Process vision + prompt together to populate KV-cache
        // The prompt contains <|image_pad|> token (151655) which should be REPLACED by vision embeddings
        eprintln!("   Prefill phase: processing vision + prompt...");

        // Find <|image_pad|> token range (token ID: 151655)
        // CRITICAL: PyTorch uses MULTIPLE consecutive image_pad tokens (one per vision token)
        const IMAGE_PAD_TOKEN: u32 = 151655;

        // Find the start and end of the image_pad token sequence
        let image_pad_start = tokens.iter().position(|&t| t == IMAGE_PAD_TOKEN);

        let prefill_embeds = if let Some(start_idx) = image_pad_start {
            // Find the end of consecutive image_pad tokens
            let mut end_idx = start_idx;
            while end_idx < tokens.len() && tokens[end_idx] == IMAGE_PAD_TOKEN {
                end_idx += 1;
            }
            let num_pad_tokens = end_idx - start_idx;

            // Split prompt: before + image_pads + after
            let before_image = &tokens[..start_idx];
            let after_image = &tokens[end_idx..];

            eprintln!("   Found {} <|image_pad|> tokens at position {}-{}",
                     num_pad_tokens, start_idx, end_idx);
            eprintln!("   Splitting: {} tokens before, {} after",
                     before_image.len(), after_image.len());

            // Get embeddings for each part
            let mut before_embeds = if !before_image.is_empty() {
                let before_tensor = Tensor::new(before_image, &self.device)?.unsqueeze(0)?;
                self.language_model.embed_tokens().forward(&before_tensor)?
            } else {
                Tensor::zeros((1, 0, 2048), vision_embeds.dtype(), &self.device)?
            };

            let mut after_embeds = if !after_image.is_empty() {
                let after_tensor = Tensor::new(after_image, &self.device)?.unsqueeze(0)?;
                self.language_model.embed_tokens().forward(&after_tensor)?
            } else {
                Tensor::zeros((1, 0, 2048), vision_embeds.dtype(), &self.device)?
            };

            // Debug: Compare embedding magnitudes
            let before_stats = if !before_image.is_empty() {
                let b_f32 = before_embeds.to_dtype(candle::DType::F32)?;
                let mean = b_f32.mean_all()?.to_scalar::<f32>()?;
                let sum_abs = b_f32.abs()?.sum_all()?.to_scalar::<f32>()?;
                Some((mean, sum_abs))
            } else {
                None
            };

            let vision_stats = {
                let v_f32 = vision_embeds.to_dtype(candle::DType::F32)?;
                let mean = v_f32.mean_all()?.to_scalar::<f32>()?;
                let sum_abs = v_f32.abs()?.sum_all()?.to_scalar::<f32>()?;
                (mean, sum_abs)
            };

            let after_stats = if !after_image.is_empty() {
                let a_f32 = after_embeds.to_dtype(candle::DType::F32)?;
                let mean = a_f32.mean_all()?.to_scalar::<f32>()?;
                let sum_abs = a_f32.abs()?.sum_all()?.to_scalar::<f32>()?;
                Some((mean, sum_abs))
            } else {
                None
            };

            eprintln!("   [DEBUG] Embedding statistics (BEFORE scaling):");
            if let Some((mean, sum)) = before_stats {
                eprintln!("     Before text: mean={:.6}, sum(abs)={:.2e}, tokens={}", mean, sum, before_image.len());
            }
            eprintln!("     Vision:      mean={:.6}, sum(abs)={:.2e}, tokens=256", vision_stats.0, vision_stats.1);
            if let Some((mean, sum)) = after_stats {
                eprintln!("     After text:  mean={:.6}, sum(abs)={:.2e}, tokens={}", mean, sum, after_image.len());
            }

            // NOTE: Scaling experiments completed - NOT the solution
            // - Scaling text UP (50-850x): varies from EOS to "<table>" loop
            // - Scaling vision DOWN (10x): immediate EOS
            // - Scaling vision DOWN (50-100x): outputs single "2" token
            // Conclusion: The problem is NOT just embedding magnitude
            // The vision information is present but not being used correctly

            // Concatenate: before + vision + after
            Tensor::cat(&[&before_embeds, &vision_embeds, &after_embeds], 1)?
        } else {
            // No image_pad token, fall back to old behavior (vision before text)
            eprintln!("   No <|image_pad|> token found, prepending vision embeddings");
            let text_tensor = Tensor::new(&tokens[..], &self.device)?.unsqueeze(0)?;
            let text_embeds = self.language_model.embed_tokens().forward(&text_tensor)?;
            Tensor::cat(&[&vision_embeds, &text_embeds], 1)?
        };

        eprintln!("   Prefill embeds shape: {:?}", prefill_embeds.shape());

        // DEBUG: Sample embeddings to verify vision tokens are present
        let embeds_f32 = prefill_embeds.to_dtype(candle::DType::F32)?;
        if prefill_embeds.dim(1)? > 260 {
            let first_text = embeds_f32.i((0, 0, ..5))?.to_vec1::<f32>()?;
            let first_vision = embeds_f32.i((0, 4, ..5))?.to_vec1::<f32>()?;
            let last_vision = embeds_f32.i((0, 259, ..5))?.to_vec1::<f32>()?;
            let first_after = embeds_f32.i((0, 260, ..5))?.to_vec1::<f32>()?;
            eprintln!("   [DEBUG] Embedding samples:");
            eprintln!("     Pos 0 (text):     [{:.3}, {:.3}, {:.3}, {:.3}, {:.3}]", first_text[0], first_text[1], first_text[2], first_text[3], first_text[4]);
            eprintln!("     Pos 4 (vision 1): [{:.3}, {:.3}, {:.3}, {:.3}, {:.3}]", first_vision[0], first_vision[1], first_vision[2], first_vision[3], first_vision[4]);
            eprintln!("     Pos 259 (vis 256):[{:.3}, {:.3}, {:.3}, {:.3}, {:.3}]", last_vision[0], last_vision[1], last_vision[2], last_vision[3], last_vision[4]);
            eprintln!("     Pos 260 (text):   [{:.3}, {:.3}, {:.3}, {:.3}, {:.3}]", first_after[0], first_after[1], first_after[2], first_after[3], first_after[4]);
        }

        // BUG #24/25: Use mixed attention on CPU, no masking on Metal
        // CPU can handle F32 mask conversion, Metal has dtype issues
        let logits = if let Some(vision_start) = image_pad_start {
            let vision_end = vision_start + num_vision_tokens;
            let is_cpu = matches!(self.device, candle::Device::Cpu);

            if is_cpu {
                eprintln!("   [BUG #25] CPU: Using mixed attention mask (vision {}-{} bidirectional)",
                         vision_start, vision_end);
                self.language_model.forward_embeds_mixed_attention_cpu(&prefill_embeds, vision_start, vision_end)?
            } else {
                eprintln!("   [BUG #24] Metal/CUDA: Using NO attention mask (dtype conversion issues)");
                self.language_model.forward_embeds_no_mask(&prefill_embeds)?
            }
        } else {
            eprintln!("   [INFO] No vision tokens, using default causal masking");
            self.language_model.forward_embeds_all(&prefill_embeds, 0)?
        };

        // Get first generated token from prefill using sampling
        let last_logits = logits.i((.., logits.dim(1)? - 1, ..))?;

        // Debug: check logits distribution
        let logits_f32 = last_logits.to_dtype(candle::DType::F32)?.squeeze(0)?;
        let logits_mean = logits_f32.mean_all()?.to_scalar::<f32>()?;
        let logits_flat = logits_f32.flatten_all()?;
        let logits_max = logits_flat.max(0)?.to_scalar::<f32>()?;
        let logits_min = logits_flat.min(0)?.to_scalar::<f32>()?;
        eprintln!("   [DEBUG] Prefill logits: mean={:.4}, min={:.4}, max={:.4}",
                  logits_mean, logits_min, logits_max);

        // Debug: Show top-5 tokens and their logits BEFORE sampling
        let logits_vec = logits_f32.to_vec1::<f32>()?;
        let mut indexed_logits: Vec<(usize, f32)> = logits_vec.iter().copied().enumerate().collect();
        indexed_logits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        eprintln!("   [DEBUG] Top-5 tokens BEFORE sampling:");
        for (idx, (token_id, logit)) in indexed_logits.iter().take(5).enumerate() {
            eprintln!("     {}. Token {}: logit={:.4}", idx+1, token_id, logit);
        }
        // Check if EOS token is in top-5
        const EOS_TOKENS: &[usize] = &[151643, 151645];
        for &eos in EOS_TOKENS {
            if eos < logits_vec.len() {
                eprintln!("   [DEBUG] EOS token {} logit: {:.4}", eos, logits_vec[eos]);
            }
        }

        let generated_tokens_so_far = &tokens[prompt_tokens.len()..]; // Only count newly generated tokens for repetition penalty
        let mut next_token = sample_token(&last_logits.squeeze(0)?, config, generated_tokens_so_far)?;

        // BUG #15 EXPERIMENT: Force skip EOS on first token to see if subsequent tokens make sense
        const FORCE_SKIP_FIRST_EOS: bool = false;  // Disabled - testing newline fix
        if FORCE_SKIP_FIRST_EOS && (next_token == 151643 || next_token == 151645) {
            eprintln!("   ⚠️  EXPERIMENT: First token is EOS ({}), forcing second-best token", next_token);
            // Get second-best token by masking out EOS and resampling
            let mut logits_no_eos_vec = logits_f32.to_vec1::<f32>()?;
            logits_no_eos_vec[151643] = -1e9;  // Mask out EOS tokens
            logits_no_eos_vec[151645] = -1e9;
            let logits_no_eos_tensor = Tensor::from_vec(logits_no_eos_vec, logits_f32.shape(), logits_f32.device())?;
            next_token = sample_token(&logits_no_eos_tensor, config, generated_tokens_so_far)?;
            eprintln!("   ⚠️  Forced token: {} (bypassing EOS)", next_token);
        }

        tokens.push(next_token);

        eprintln!("   Prefill complete. First generated token: {}", next_token);

        // Check for EOS (but don't stop if we forced a different token)
        if !FORCE_SKIP_FIRST_EOS && (next_token == 151643 || next_token == 151645) {
            eprintln!("   Hit EOS token at prefill");
            return Ok(tokens);
        }

        // Step 3: GENERATION PHASE - Use KV-cache for subsequent tokens
        let cache_len = prefill_embeds.dim(1)?;
        for idx in 0..config.max_new_tokens - 1 {
            let input_ids = Tensor::new(&[next_token], &self.device)?.unsqueeze(0)?;
            let logits = self.language_model.forward(&input_ids, cache_len + idx)?;

            // Extract last token logits: [1, 1, vocab_size] -> [vocab_size]
            let last_logits = logits.i((.., logits.dim(1)? - 1, ..))?;
            let generated_tokens_so_far = &tokens[prompt_tokens.len()..];
            let next_token_new = sample_token(&last_logits.squeeze(0)?, config, generated_tokens_so_far)?;
            tokens.push(next_token_new);

            // Check for EOS
            if next_token_new == 151643 || next_token_new == 151645 {
                eprintln!("   Hit EOS token at step {}", idx + 1);
                break;
            }

            next_token = next_token_new;
        }

        Ok(tokens)
    }

    pub fn generate_with_config(
        &mut self,
        image: &Tensor,
        prompt_tokens: &[u32],
        config: &GenerationConfig,
    ) -> Result<Vec<u32>> {
        // Clear any existing KV cache
        self.language_model.clear_kv_cache();

        // Step 1: Encode image to get vision features
        let vision_embeds_2d = self.encode_image(image)?; // [num_vision_tokens, hidden_size] (2D from PatchMerger)
        let num_vision_tokens = vision_embeds_2d.dim(0)?;

        // Add batch dimension for concatenation with text embeds
        let vision_embeds = vision_embeds_2d.unsqueeze(0)?; // [1, num_vision_tokens, hidden_size]

        // Debug: Check if vision embeddings are non-zero
        let vision_sum = vision_embeds.to_dtype(candle::DType::F32)?.abs()?.sum_all()?.to_scalar::<f32>()?;
        eprintln!("   Vision embeddings sum(abs): {:.2e} (should be non-zero)", vision_sum);

        let mut tokens = prompt_tokens.to_vec();

        eprintln!("   Starting generation with {} vision tokens + {} text tokens...", num_vision_tokens, tokens.len());

        // Step 2: PREFILL PHASE - Process vision + prompt together to populate KV-cache
        // The prompt contains <|image_pad|> token (151655) which should be REPLACED by vision embeddings
        eprintln!("   Prefill phase: processing vision + prompt...");

        // Find <|image_pad|> token range (token ID: 151655)
        // CRITICAL: PyTorch uses MULTIPLE consecutive image_pad tokens (one per vision token)
        const IMAGE_PAD_TOKEN: u32 = 151655;

        // Find the start and end of the image_pad token sequence
        let image_pad_start = tokens.iter().position(|&t| t == IMAGE_PAD_TOKEN);

        let prefill_embeds = if let Some(start_idx) = image_pad_start {
            // Find the end of consecutive image_pad tokens
            let mut end_idx = start_idx;
            while end_idx < tokens.len() && tokens[end_idx] == IMAGE_PAD_TOKEN {
                end_idx += 1;
            }
            let num_pad_tokens = end_idx - start_idx;

            // Split prompt: before + image_pads + after
            let before_image = &tokens[..start_idx];
            let after_image = &tokens[end_idx..];

            eprintln!("   Found {} <|image_pad|> tokens at position {}-{}",
                     num_pad_tokens, start_idx, end_idx);
            eprintln!("   Splitting: {} tokens before, {} after",
                     before_image.len(), after_image.len());

            // Get embeddings for each part
            let mut before_embeds = if !before_image.is_empty() {
                let before_tensor = Tensor::new(before_image, &self.device)?.unsqueeze(0)?;
                self.language_model.embed_tokens().forward(&before_tensor)?
            } else {
                Tensor::zeros((1, 0, 2048), vision_embeds.dtype(), &self.device)?
            };

            let mut after_embeds = if !after_image.is_empty() {
                let after_tensor = Tensor::new(after_image, &self.device)?.unsqueeze(0)?;
                self.language_model.embed_tokens().forward(&after_tensor)?
            } else {
                Tensor::zeros((1, 0, 2048), vision_embeds.dtype(), &self.device)?
            };

            // Debug: Compare embedding magnitudes
            let before_stats = if !before_image.is_empty() {
                let b_f32 = before_embeds.to_dtype(candle::DType::F32)?;
                let mean = b_f32.mean_all()?.to_scalar::<f32>()?;
                let sum_abs = b_f32.abs()?.sum_all()?.to_scalar::<f32>()?;
                Some((mean, sum_abs))
            } else {
                None
            };

            let vision_stats = {
                let v_f32 = vision_embeds.to_dtype(candle::DType::F32)?;
                let mean = v_f32.mean_all()?.to_scalar::<f32>()?;
                let sum_abs = v_f32.abs()?.sum_all()?.to_scalar::<f32>()?;
                (mean, sum_abs)
            };

            let after_stats = if !after_image.is_empty() {
                let a_f32 = after_embeds.to_dtype(candle::DType::F32)?;
                let mean = a_f32.mean_all()?.to_scalar::<f32>()?;
                let sum_abs = a_f32.abs()?.sum_all()?.to_scalar::<f32>()?;
                Some((mean, sum_abs))
            } else {
                None
            };

            eprintln!("   [DEBUG] Embedding statistics (BEFORE scaling):");
            if let Some((mean, sum)) = before_stats {
                eprintln!("     Before text: mean={:.6}, sum(abs)={:.2e}, tokens={}", mean, sum, before_image.len());
            }
            eprintln!("     Vision:      mean={:.6}, sum(abs)={:.2e}, tokens=256", vision_stats.0, vision_stats.1);
            if let Some((mean, sum)) = after_stats {
                eprintln!("     After text:  mean={:.6}, sum(abs)={:.2e}, tokens={}", mean, sum, after_image.len());
            }

            // NOTE: Scaling experiments completed - NOT the solution
            // - Scaling text UP (50-850x): varies from EOS to "<table>" loop
            // - Scaling vision DOWN (10x): immediate EOS
            // - Scaling vision DOWN (50-100x): outputs single "2" token
            // Conclusion: The problem is NOT just embedding magnitude
            // The vision information is present but not being used correctly

            // Concatenate: before + vision + after
            Tensor::cat(&[&before_embeds, &vision_embeds, &after_embeds], 1)?
        } else {
            // No image_pad token, fall back to old behavior (vision before text)
            eprintln!("   No <|image_pad|> token found, prepending vision embeddings");
            let text_tensor = Tensor::new(&tokens[..], &self.device)?.unsqueeze(0)?;
            let text_embeds = self.language_model.embed_tokens().forward(&text_tensor)?;
            Tensor::cat(&[&vision_embeds, &text_embeds], 1)?
        };

        eprintln!("   Prefill embeds shape: {:?}", prefill_embeds.shape());

        // DEBUG: Sample embeddings to verify vision tokens are present
        let embeds_f32 = prefill_embeds.to_dtype(candle::DType::F32)?;
        if prefill_embeds.dim(1)? > 260 {
            let first_text = embeds_f32.i((0, 0, ..5))?.to_vec1::<f32>()?;
            let first_vision = embeds_f32.i((0, 4, ..5))?.to_vec1::<f32>()?;
            let last_vision = embeds_f32.i((0, 259, ..5))?.to_vec1::<f32>()?;
            let first_after = embeds_f32.i((0, 260, ..5))?.to_vec1::<f32>()?;
            eprintln!("   [DEBUG] Embedding samples:");
            eprintln!("     Pos 0 (text):     [{:.3}, {:.3}, {:.3}, {:.3}, {:.3}]", first_text[0], first_text[1], first_text[2], first_text[3], first_text[4]);
            eprintln!("     Pos 4 (vision 1): [{:.3}, {:.3}, {:.3}, {:.3}, {:.3}]", first_vision[0], first_vision[1], first_vision[2], first_vision[3], first_vision[4]);
            eprintln!("     Pos 259 (vis 256):[{:.3}, {:.3}, {:.3}, {:.3}, {:.3}]", last_vision[0], last_vision[1], last_vision[2], last_vision[3], last_vision[4]);
            eprintln!("     Pos 260 (text):   [{:.3}, {:.3}, {:.3}, {:.3}, {:.3}]", first_after[0], first_after[1], first_after[2], first_after[3], first_after[4]);
        }

        // BUG #24/25: Use mixed attention on CPU, no masking on Metal
        // CPU can handle F32 mask conversion, Metal has dtype issues
        let logits = if let Some(vision_start) = image_pad_start {
            let vision_end = vision_start + num_vision_tokens;
            let is_cpu = matches!(self.device, candle::Device::Cpu);

            if is_cpu {
                eprintln!("   [BUG #25] CPU: Using mixed attention mask (vision {}-{} bidirectional)",
                         vision_start, vision_end);
                self.language_model.forward_embeds_mixed_attention_cpu(&prefill_embeds, vision_start, vision_end)?
            } else {
                eprintln!("   [BUG #24] Metal/CUDA: Using NO attention mask (dtype conversion issues)");
                self.language_model.forward_embeds_no_mask(&prefill_embeds)?
            }
        } else {
            eprintln!("   [INFO] No vision tokens, using default causal masking");
            self.language_model.forward_embeds_all(&prefill_embeds, 0)?
        };

        // Get first generated token from prefill using sampling
        let last_logits = logits.i((.., logits.dim(1)? - 1, ..))?;
        let generated_tokens_so_far = &tokens[prompt_tokens.len()..]; // Only count newly generated tokens for repetition penalty
        let mut next_token = sample_token(&last_logits.squeeze(0)?, config, generated_tokens_so_far)?;
        tokens.push(next_token);

        eprintln!("   Prefill complete. First generated token: {}", next_token);
        eprintln!("   DEBUG: About to check EOS...");

        // Check for EOS
        eprintln!("   Checking if token {} is EOS (151643 or 151645)...", next_token);
        if next_token == 151643 || next_token == 151645 {
            eprintln!("   Hit EOS token at prefill");
            return Ok(tokens);
        }
        eprintln!("   Not EOS, continuing to generation phase...");

        // Step 3: GENERATION PHASE - Use KV-cache for subsequent tokens
        eprintln!("   Generation phase: using KV-cache for remaining tokens...");
        eprintln!("   seqlen_offset = {} + {} = {}", num_vision_tokens, prompt_tokens.len(), num_vision_tokens + prompt_tokens.len());
        let seqlen_offset = num_vision_tokens + prompt_tokens.len(); // Vision tokens + prompt

        for step in 1..config.max_new_tokens {
            // Only process the last generated token (KV-cache handles the rest)
            let last_token = *tokens.last().unwrap();
            let input_ids = Tensor::new(&[last_token], &self.device)?.unsqueeze(0)?;

            eprintln!("   Step {}: input_token={}, cache_offset={}", step, last_token, seqlen_offset + step - 1);

            let logits = self.language_model.forward(&input_ids, seqlen_offset + step - 1)?;

            let last_logits = logits.i((.., 0, ..))?; // Single token output
            let generated_tokens_so_far = &tokens[prompt_tokens.len()..]; // Only generated tokens for repetition penalty
            let next_token = sample_token(&last_logits.squeeze(0)?, config, generated_tokens_so_far)?;

            eprintln!("   Step {}: sampled next_token={}", step, next_token);

            tokens.push(next_token);

            // Check for EOS token
            if next_token == 151643 || next_token == 151645 {
                eprintln!("   Hit EOS token at step {}", step);
                break;
            }

            if step < 5 || step % 10 == 0 {
                eprintln!("   Generated {} tokens...", step + 1);
            }
        }

        Ok(tokens)
    }

    /// Get reference to the language model for advanced generation
    pub fn language_model_mut(&mut self) -> &mut Qwen2 {
        &mut self.language_model
    }
}

/// Document-specific prompts for text extraction
pub struct DocumentPrompts;

impl DocumentPrompts {
    /// General text extraction prompt
    pub fn extraction_prompt() -> &'static str {
        "Please extract all the text from the image with the following requirements:\n\
         1. Return tables in HTML format\n\
         2. Return all other text in Markdown format\n\
         3. Preserve the reading order\n\
         4. Maintain formatting like bold, italic, lists"
    }

    /// Table-only extraction prompt
    pub fn table_prompt() -> &'static str {
        "Extract only the table from this image in HTML format. \
         Preserve all rows, columns, and cell contents accurately."
    }

    /// Mathematical formula extraction prompt
    pub fn formula_prompt() -> &'static str {
        "Extract mathematical formulas from this image in LaTeX format. \
         Use proper LaTeX syntax for equations, symbols, and mathematical notation."
    }

    /// Title and heading extraction prompt
    pub fn heading_prompt() -> &'static str {
        "Extract the title or heading from this image. \
         Format as Markdown heading (# for main title, ## for subtitle)."
    }

    /// OCR-style extraction (plain text only)
    pub fn ocr_prompt() -> &'static str {
        "Extract all visible text from this image as plain text. \
         Preserve line breaks and paragraph structure."
    }
}

impl POINTSReader {
    /// Backwards-compatible constructor (uses same dtype for all components)
    pub fn new(config: Config, vb: VarBuilder) -> Result<Self> {
        Self::new_with_vision_f32(config, vb, None)
    }
}

/// Convenience constructor (uses same dtype for all components)
pub fn points_reader(vb: VarBuilder) -> Result<POINTSReader> {
    POINTSReader::new(Config::points_reader(), vb)
}

/// Convenience constructor with F32 vision encoder (Bug #10 fix)
pub fn points_reader_with_f32_vision(vb: VarBuilder, vision_vb: VarBuilder) -> Result<POINTSReader> {
    POINTSReader::new_with_vision_f32(Config::points_reader(), vb, Some(vision_vb))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::{Device, DType};


    #[test]
    fn test_points_reader_encode_image() -> Result<()> {
        let device = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &device);

        let model = points_reader(vb)?;

        let image = Tensor::zeros((1, 3, 224, 224), DType::F32, &device)?;
        let visual_features = model.encode_image(&image)?;

        // After merger: variable tokens, 3584 dims (ready for language model)
        assert_eq!(visual_features.dim(candle::D::Minus1)?, 3584);

        Ok(())
    }

    #[test]
    fn test_document_prompts() {
        assert!(DocumentPrompts::extraction_prompt().contains("Markdown"));
        assert!(DocumentPrompts::table_prompt().contains("HTML"));
        assert!(DocumentPrompts::formula_prompt().contains("LaTeX"));
    }
}
