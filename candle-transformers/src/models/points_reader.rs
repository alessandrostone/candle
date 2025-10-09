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
/// Architecture: LayerNorm + Spatial Merge + MLP (1280 -> 5120 -> 2048)
/// Takes [batch, 256, 1280], does 2x2 spatial merge to [batch, 64, 5120], projects to [batch, 64, 2048]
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

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        eprintln!("   [VisionProjector] Input: {:?}", x.shape());

        // Layer norm on input [batch, num_tokens, input_dim]
        let x = self.ln_q.forward(x)?;

        // Spatial merge (similar to Qwen2VL Merger)
        let (batch, num_tokens, hidden) = x.dims3()?;
        let grid_size = (num_tokens as f64).sqrt() as usize;

        eprintln!("   [VisionProjector] Grid: {}x{}={} tokens, merge_size={}", grid_size, grid_size, num_tokens, self.spatial_merge_size);

        // Reshape to [batch, grid_h, grid_w, hidden]
        let x = x.reshape((batch, grid_size, grid_size, hidden))?;

        // Spatial merge 2x2
        let new_grid = grid_size / self.spatial_merge_size;
        let merged_hidden = hidden * self.spatial_merge_size * self.spatial_merge_size;

        let mut all_merged = Vec::new();
        for b in 0..batch {
            let mut batch_patches = Vec::new();
            for i in 0..new_grid {
                for j in 0..new_grid {
                    let h_start = i * self.spatial_merge_size;
                    let w_start = j * self.spatial_merge_size;

                    let region = x.i((
                        b..b + 1,
                        h_start..h_start + self.spatial_merge_size,
                        w_start..w_start + self.spatial_merge_size,
                        ..,
                    ))?;

                    let flattened = region.flatten_all()?.reshape((1, merged_hidden))?;
                    batch_patches.push(flattened);
                }
            }
            let batch_result = Tensor::cat(&batch_patches, 0)?;
            all_merged.push(batch_result);
        }

        let x = Tensor::stack(&all_merged, 0)?;

        eprintln!("   [VisionProjector] After spatial merge: {:?}", x.shape());

        // MLP layers
        let x = self.mlp_0.forward(&x)?;
        let x = x.gelu_erf()?;
        let result = self.mlp_2.forward(&x)?;

        eprintln!("   [VisionProjector] Output: {:?}", result.shape());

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
    let logits = apply_repetition_penalty(logits, tokens, config.repetition_penalty)?;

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
    pub fn new(config: Config, vb: VarBuilder) -> Result<Self> {
        // Vision encoder (Qwen2-VL)
        let vision_encoder = Qwen2VLVisionModel::new(
            config.vision_config.clone(),
            vb.pp("vision_encoder"),
        )?;

        // Vision projector: 1280 -> 5120 (via spatial merge) -> 2048
        let vision_projector = VisionProjector::new(
            1280,                         // input_dim (vision transformer blocks output, NOT merger)
            5120,                         // intermediate_dim (1280 * 4 after 2x2 spatial merge)
            2048,                         // output_dim (Qwen2.5-2B hidden_size)
            config.vision_config.layer_norm_eps,
            2,                            // spatial_merge_size (2x2)
            vb.pp("vision_projector"),
        )?;

        // Language model (Qwen2.5-2B)
        let language_model = Qwen2::new(&config.text_config, vb.pp("llm"))?;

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

        // Apply vision projector: expects [batch, num_tokens, 1280] input
        // Outputs: [batch, 256, 2048] after spatial merge (32x32 → 16x16) + projection
        self.vision_projector.forward(&vision_features)
    }

    /// Encode preprocessed image patches to visual features
    /// Input: patches from Qwen2VLImageProcessor [num_patches, patch_dim]
    /// Returns vision embeddings in LLM's hidden space (2048 dims)
    pub fn encode_image_preprocessed(&self, patches: &Tensor, grid_thw: (usize, usize, usize)) -> Result<Tensor> {
        // Use vision encoder WITHOUT its internal merger (vision_projector expects 1280 dims)
        let vision_features = self.vision_encoder.forward_without_merger_preprocessed(patches, grid_thw)?;

        // Apply vision projector
        self.vision_projector.forward(&vision_features)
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
        let vision_embeds = self.encode_image_preprocessed(patches, grid_thw)?; // [1, num_vision_tokens, hidden_size]
        let num_vision_tokens = vision_embeds.dim(1)?;

        // Debug: Check if vision embeddings are non-zero
        let vision_sum = vision_embeds.to_dtype(candle::DType::F32)?.abs()?.sum_all()?.to_scalar::<f32>()?;
        eprintln!("   Vision embeddings sum(abs): {:.2e} (should be non-zero)", vision_sum);

        let mut tokens = prompt_tokens.to_vec();

        eprintln!("   Starting generation with {} vision tokens + {} text tokens...", num_vision_tokens, tokens.len());

        // Step 2: PREFILL PHASE - Process vision + prompt together to populate KV-cache
        // The prompt contains <|image_pad|> token (151655) which should be REPLACED by vision embeddings
        eprintln!("   Prefill phase: processing vision + prompt...");

        // Find <|image_pad|> token position (token ID: 151655)
        const IMAGE_PAD_TOKEN: u32 = 151655;
        let image_pad_pos = tokens.iter().position(|&t| t == IMAGE_PAD_TOKEN);

        let prefill_embeds = if let Some(pad_idx) = image_pad_pos {
            // Split prompt at image_pad position
            let before_image = &tokens[..pad_idx];
            let after_image = &tokens[pad_idx + 1..];

            eprintln!("   Found <|image_pad|> at position {}, splitting: {} tokens before, {} after",
                     pad_idx, before_image.len(), after_image.len());

            // Get embeddings for each part
            let before_embeds = if !before_image.is_empty() {
                let before_tensor = Tensor::new(before_image, &self.device)?.unsqueeze(0)?;
                self.language_model.embed_tokens().forward(&before_tensor)?
            } else {
                Tensor::zeros((1, 0, 2048), vision_embeds.dtype(), &self.device)?
            };

            let after_embeds = if !after_image.is_empty() {
                let after_tensor = Tensor::new(after_image, &self.device)?.unsqueeze(0)?;
                self.language_model.embed_tokens().forward(&after_tensor)?
            } else {
                Tensor::zeros((1, 0, 2048), vision_embeds.dtype(), &self.device)?
            };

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
        let logits = self.language_model.forward_embeds_all(&prefill_embeds, 0)?;

        // Get first generated token from prefill using sampling
        let last_logits = logits.i((.., logits.dim(1)? - 1, ..))?;
        let generated_tokens_so_far = &tokens[prompt_tokens.len()..]; // Only count newly generated tokens for repetition penalty
        let mut next_token = sample_token(&last_logits.squeeze(0)?, config, generated_tokens_so_far)?;
        tokens.push(next_token);

        eprintln!("   Prefill complete. First generated token: {}", next_token);

        // Check for EOS
        if next_token == 151643 || next_token == 151645 {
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
        let vision_embeds = self.encode_image(image)?; // [1, num_vision_tokens, hidden_size]
        let num_vision_tokens = vision_embeds.dim(1)?;

        // Debug: Check if vision embeddings are non-zero
        let vision_sum = vision_embeds.to_dtype(candle::DType::F32)?.abs()?.sum_all()?.to_scalar::<f32>()?;
        eprintln!("   Vision embeddings sum(abs): {:.2e} (should be non-zero)", vision_sum);

        let mut tokens = prompt_tokens.to_vec();

        eprintln!("   Starting generation with {} vision tokens + {} text tokens...", num_vision_tokens, tokens.len());

        // Step 2: PREFILL PHASE - Process vision + prompt together to populate KV-cache
        // The prompt contains <|image_pad|> token (151655) which should be REPLACED by vision embeddings
        eprintln!("   Prefill phase: processing vision + prompt...");

        // Find <|image_pad|> token position (token ID: 151655)
        const IMAGE_PAD_TOKEN: u32 = 151655;
        let image_pad_pos = tokens.iter().position(|&t| t == IMAGE_PAD_TOKEN);

        let prefill_embeds = if let Some(pad_idx) = image_pad_pos {
            // Split prompt at image_pad position
            let before_image = &tokens[..pad_idx];
            let after_image = &tokens[pad_idx + 1..];

            eprintln!("   Found <|image_pad|> at position {}, splitting: {} tokens before, {} after",
                     pad_idx, before_image.len(), after_image.len());

            // Get embeddings for each part
            let before_embeds = if !before_image.is_empty() {
                let before_tensor = Tensor::new(before_image, &self.device)?.unsqueeze(0)?;
                self.language_model.embed_tokens().forward(&before_tensor)?
            } else {
                Tensor::zeros((1, 0, 2048), vision_embeds.dtype(), &self.device)?
            };

            let after_embeds = if !after_image.is_empty() {
                let after_tensor = Tensor::new(after_image, &self.device)?.unsqueeze(0)?;
                self.language_model.embed_tokens().forward(&after_tensor)?
            } else {
                Tensor::zeros((1, 0, 2048), vision_embeds.dtype(), &self.device)?
            };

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
        let logits = self.language_model.forward_embeds_all(&prefill_embeds, 0)?;

        // Get first generated token from prefill using sampling
        let last_logits = logits.i((.., logits.dim(1)? - 1, ..))?;
        let generated_tokens_so_far = &tokens[prompt_tokens.len()..]; // Only count newly generated tokens for repetition penalty
        let mut next_token = sample_token(&last_logits.squeeze(0)?, config, generated_tokens_so_far)?;
        tokens.push(next_token);

        eprintln!("   Prefill complete. First generated token: {}", next_token);

        // Check for EOS
        if next_token == 151643 || next_token == 151645 {
            eprintln!("   Hit EOS token at prefill");
            return Ok(tokens);
        }

        // Step 3: GENERATION PHASE - Use KV-cache for subsequent tokens
        eprintln!("   Generation phase: using KV-cache for remaining tokens...");
        let seqlen_offset = num_vision_tokens + prompt_tokens.len(); // Vision tokens + prompt

        for step in 1..config.max_new_tokens {
            // Only process the last generated token (KV-cache handles the rest)
            let input_ids = Tensor::new(&[*tokens.last().unwrap()], &self.device)?.unsqueeze(0)?;
            let logits = self.language_model.forward(&input_ids, seqlen_offset + step - 1)?;

            let last_logits = logits.i((.., 0, ..))?; // Single token output
            let generated_tokens_so_far = &tokens[prompt_tokens.len()..]; // Only generated tokens for repetition penalty
            let next_token = sample_token(&last_logits.squeeze(0)?, config, generated_tokens_so_far)?;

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

/// Convenience constructor
pub fn points_reader(vb: VarBuilder) -> Result<POINTSReader> {
    POINTSReader::new(Config::points_reader(), vb)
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
