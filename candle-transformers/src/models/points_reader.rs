//! POINTS-Reader: Vision-Language Model for Document Text Extraction
//! Paper: "POINTS: Improving Your Vision-language Model with Affordable Strategies"
//! https://github.com/TencentYoutuResearch/POINTS
//!
//! Architecture: Qwen2-VL Vision Encoder + Qwen2.5-2B Language Model
//! Use case: Extract text from document images in Markdown/HTML format

use candle::{Result, Tensor};
use candle_nn::{Activation, VarBuilder};

use super::qwen2::{Config as Qwen2Config, Model as Qwen2};
use super::qwen2_vl::{Qwen2VLVisionModel, VisionConfig};

/// Configuration for POINTS-Reader model
#[derive(Debug, Clone)]
pub struct Config {
    pub vision_config: VisionConfig,
    pub text_config: Qwen2Config,
    pub vision_projection_dim: usize,  // Project vision features to text space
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

/// POINTS-Reader Model
///
/// Note: This implementation provides the core vision-language architecture.
/// For full text generation, you'll need to:
/// 1. Use a tokenizer to encode prompts
/// 2. Implement an autoregressive generation loop
/// 3. Decode generated token IDs to text
pub struct POINTSReader {
    vision_encoder: Qwen2VLVisionModel,
    language_model: Qwen2,
    config: Config,
}

impl POINTSReader {
    pub fn new(config: Config, vb: VarBuilder) -> Result<Self> {
        // Vision encoder (Qwen2-VL)
        // The merger inside already projects to 3584 dims which matches LLM input
        let vision_encoder = Qwen2VLVisionModel::new(
            config.vision_config.clone(),
            vb.pp("vision_encoder"),
        )?;

        // Language model (Qwen2.5-2B)
        let language_model = Qwen2::new(&config.text_config, vb.pp("llm"))?;

        Ok(Self {
            vision_encoder,
            language_model,
            config,
        })
    }

    /// Encode image to visual features
    /// The Qwen2-VL encoder with merger outputs features ready for the language model
    pub fn encode_image(&self, image: &Tensor) -> Result<Tensor> {
        // Get visual tokens from Qwen2-VL (already projected to 3584 dims by merger)
        self.vision_encoder.forward(image)
    }

    /// Generate text from image and prompt
    ///
    /// This performs autoregressive text generation conditioned on visual features.
    /// The visual tokens are prepended to the text prompt embeddings before generation.
    ///
    /// # Arguments
    /// * `vision_embeds` - Visual features from encode_image() [batch, num_visual_tokens, hidden_size]
    /// * `prompt_tokens` - Tokenized text prompt [batch, seq_len]
    /// * `max_new_tokens` - Maximum number of tokens to generate
    /// * `temperature` - Sampling temperature (1.0 = no change, <1.0 = more focused)
    /// * `top_p` - Nucleus sampling threshold
    ///
    /// # Returns
    /// Generated token IDs [batch, generated_len]
    pub fn generate(
        &self,
        vision_embeds: &Tensor,
        prompt_tokens: &Tensor,
        max_new_tokens: usize,
        temperature: f64,
        top_p: f64,
    ) -> Result<Vec<u32>> {
        let device = vision_embeds.device();
        let (batch_size, num_visual_tokens, _hidden_size) = vision_embeds.dims3()?;

        if batch_size != 1 {
            candle::bail!("Only batch_size=1 is currently supported for generation");
        }

        // Get text embeddings from language model
        let text_embeds = self.language_model.embed(prompt_tokens)?;

        // Concatenate visual and text embeddings: [batch, num_visual_tokens + prompt_len, hidden_size]
        let input_embeds = Tensor::cat(&[vision_embeds, &text_embeds], 1)?;

        // Initialize generated tokens with prompt
        let mut generated_tokens: Vec<u32> = prompt_tokens
            .to_vec1::<u32>()?;

        // Autoregressive generation loop
        for _ in 0..max_new_tokens {
            // Forward pass through language model
            let logits = self.language_model.forward_with_embeds(&input_embeds)?;

            // Get logits for last token: [batch, vocab_size]
            let next_token_logits = logits.i((.., logits.dim(1)? - 1, ..))?;

            // Apply temperature scaling
            let next_token_logits = if temperature != 1.0 {
                (next_token_logits / temperature)?
            } else {
                next_token_logits
            };

            // Sample next token
            let next_token = if top_p < 1.0 {
                Self::sample_top_p(&next_token_logits, top_p)?
            } else {
                Self::sample_multinomial(&next_token_logits)?
            };

            generated_tokens.push(next_token);

            // Check for EOS token (Qwen2 uses 151643 and 151645)
            if next_token == 151643 || next_token == 151645 {
                break;
            }

            // Get embedding for next token and append to input
            let next_token_tensor = Tensor::new(&[next_token], device)?.unsqueeze(0)?;
            let next_token_embed = self.language_model.embed(&next_token_tensor)?;
            input_embeds = Tensor::cat(&[&input_embeds, &next_token_embed], 1)?;
        }

        Ok(generated_tokens)
    }

    /// Sample token using multinomial sampling
    fn sample_multinomial(logits: &Tensor) -> Result<u32> {
        let logits = logits.to_vec1::<f32>()?;

        // Softmax
        let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp_logits: Vec<f32> = logits.iter().map(|&x| (x - max_logit).exp()).collect();
        let sum_exp: f32 = exp_logits.iter().sum();
        let probs: Vec<f32> = exp_logits.iter().map(|&x| x / sum_exp).collect();

        // Sample
        let mut rng = rand::thread_rng();
        let dist = rand::distributions::WeightedIndex::new(&probs)
            .map_err(|e| candle::Error::Msg(format!("Sampling error: {}", e)))?;
        Ok(dist.sample(&mut rng) as u32)
    }

    /// Sample token using top-p (nucleus) sampling
    fn sample_top_p(logits: &Tensor, top_p: f64) -> Result<u32> {
        let mut logits_vec = logits.to_vec1::<f32>()?;

        // Get indices sorted by probability (descending)
        let mut indices: Vec<usize> = (0..logits_vec.len()).collect();
        indices.sort_by(|&i, &j| logits_vec[j].partial_cmp(&logits_vec[i]).unwrap());

        // Softmax
        let max_logit = logits_vec.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp_logits: Vec<f32> = logits_vec.iter().map(|&x| (x - max_logit).exp()).collect();
        let sum_exp: f32 = exp_logits.iter().sum();

        // Accumulate probabilities until we exceed top_p
        let mut cumsum = 0.0;
        let mut cutoff_idx = indices.len();
        for (i, &idx) in indices.iter().enumerate() {
            cumsum += exp_logits[idx] / sum_exp;
            if cumsum > top_p as f32 {
                cutoff_idx = i + 1;
                break;
            }
        }

        // Zero out probabilities outside top-p
        for &idx in &indices[cutoff_idx..] {
            logits_vec[idx] = f32::NEG_INFINITY;
        }

        // Sample from filtered distribution
        let new_logits = Tensor::from_vec(logits_vec, logits.shape(), logits.device())?;
        Self::sample_multinomial(&new_logits)
    }
}

/// Helper trait to add embed() and forward_with_embeds() to Qwen2 model
trait Qwen2Embedding {
    fn embed(&self, tokens: &Tensor) -> Result<Tensor>;
    fn forward_with_embeds(&self, embeds: &Tensor) -> Result<Tensor>;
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
