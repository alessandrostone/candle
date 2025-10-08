//! POINTS-Reader: Vision-Language Model for Document Text Extraction
//! Paper: "POINTS: Improving Your Vision-language Model with Affordable Strategies"
//! https://github.com/TencentYoutuResearch/POINTS
//!
//! Architecture: NaViT (600M params) + Qwen2.5-3B-Instruct
//! Use case: Extract text from document images in Markdown/HTML format

use candle::{Module, Result, Tensor};
use candle_nn::{linear, Activation, Linear, VarBuilder};

use super::navit::{self, NaViT};
use super::qwen2::{Config as Qwen2Config, Model as Qwen2};

/// Configuration for POINTS-Reader model
#[derive(Debug, Clone)]
pub struct Config {
    pub vision_config: navit::Config,
    pub text_config: Qwen2Config,
    pub vision_projection_dim: usize,  // Project vision features to text space
}

impl Config {
    /// Default POINTS-Reader configuration
    pub fn points_reader() -> Self {
        Self {
            vision_config: navit::Config::navit_huge(),  // 600M params, 1280 hidden
            text_config: Self::qwen2_3b_config(),         // 3B params
            vision_projection_dim: 1536,                  // Qwen2.5-3B hidden size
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

/// Vision-Language Fusion Module
/// Projects visual tokens into the language model's embedding space
pub struct VisionLanguageFusion {
    /// Linear projection from vision encoder to language model space
    vision_proj: Linear,
    /// Optional MLP adapter for better alignment
    adapter: Option<MLPAdapter>,
}

impl VisionLanguageFusion {
    pub fn new(
        vision_hidden_size: usize,
        text_hidden_size: usize,
        use_adapter: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let vision_proj = linear(vision_hidden_size, text_hidden_size, vb.pp("vision_proj"))?;

        let adapter = if use_adapter {
            Some(MLPAdapter::new(text_hidden_size, vb.pp("adapter"))?)
        } else {
            None
        };

        Ok(Self {
            vision_proj,
            adapter,
        })
    }

    /// Fuse visual tokens with text embeddings
    pub fn forward(&self, visual_tokens: &Tensor, text_embeds: &Tensor) -> Result<Tensor> {
        // Project visual tokens to text space
        let visual_embeds = self.vision_proj.forward(visual_tokens)?;

        // Apply optional adapter
        let visual_embeds = match &self.adapter {
            Some(adapter) => adapter.forward(&visual_embeds)?,
            None => visual_embeds,
        };

        // Concatenate: [visual_tokens, text_tokens]
        Tensor::cat(&[&visual_embeds, text_embeds], 1)
    }
}

/// MLP adapter for vision-language alignment
pub struct MLPAdapter {
    fc1: Linear,
    fc2: Linear,
}

impl MLPAdapter {
    pub fn new(hidden_size: usize, vb: VarBuilder) -> Result<Self> {
        let intermediate_size = hidden_size * 4;
        let fc1 = linear(hidden_size, intermediate_size, vb.pp("fc1"))?;
        let fc2 = linear(intermediate_size, hidden_size, vb.pp("fc2"))?;

        Ok(Self { fc1, fc2 })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.fc1.forward(x)?;
        let x = x.gelu_erf()?;
        self.fc2.forward(&x)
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
    vision_encoder: NaViT,
    fusion: VisionLanguageFusion,
    language_model: Qwen2,
    config: Config,
}

impl POINTSReader {
    pub fn new(config: Config, vb: VarBuilder) -> Result<Self> {
        // Vision encoder
        let vision_encoder = NaViT::new(
            config.vision_config.clone(),
            vb.pp("vision_encoder"),
        )?;

        // Vision-language fusion
        let fusion = VisionLanguageFusion::new(
            config.vision_config.hidden_size,
            config.text_config.hidden_size,
            true,  // Use adapter for better alignment
            vb.pp("fusion"),
        )?;

        // Language model
        let language_model = Qwen2::new(&config.text_config, vb.pp("language_model"))?;

        Ok(Self {
            vision_encoder,
            fusion,
            language_model,
            config,
        })
    }

    /// Encode image to visual features
    pub fn encode_image(&self, image: &Tensor) -> Result<Tensor> {
        // Get all visual tokens (not just CLS)
        self.vision_encoder.forward_all_tokens(image)
    }

    /// Get vision features as "prefix tokens" for the language model
    ///
    /// This extracts visual features and prepares them for use as a prefix
    /// to text generation. The visual tokens act as conditioning context.
    pub fn get_vision_prefix(&self, image: &Tensor) -> Result<Tensor> {
        // Encode image
        let visual_tokens = self.encode_image(image)?;

        // Project to text space (but don't fuse with text yet)
        let visual_embeds = self.fusion.vision_proj.forward(&visual_tokens)?;

        // Apply adapter if available
        match &self.fusion.adapter {
            Some(adapter) => adapter.forward(&visual_embeds),
            None => Ok(visual_embeds),
        }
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
    fn test_vision_language_fusion() -> Result<()> {
        let device = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &device);

        let fusion = VisionLanguageFusion::new(1280, 1536, true, vb.pp("fusion"))?;

        // Visual tokens: (batch=2, 197 tokens, 1280 dims)
        let visual_tokens = Tensor::zeros((2, 197, 1280), DType::F32, &device)?;

        // Text embeddings: (batch=2, 50 tokens, 1536 dims)
        let text_embeds = Tensor::zeros((2, 50, 1536), DType::F32, &device)?;

        let fused = fusion.forward(&visual_tokens, &text_embeds)?;

        // Should concatenate: 197 + 50 = 247 tokens
        assert_eq!(fused.dims(), &[2, 247, 1536]);

        Ok(())
    }

    #[test]
    fn test_mlp_adapter() -> Result<()> {
        let device = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &device);

        let adapter = MLPAdapter::new(1536, vb.pp("adapter"))?;

        let input = Tensor::zeros((2, 100, 1536), DType::F32, &device)?;
        let output = adapter.forward(&input)?;

        assert_eq!(output.dims(), &[2, 100, 1536]);

        Ok(())
    }

    #[test]
    fn test_points_reader_encode_image() -> Result<()> {
        let device = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &device);

        let model = points_reader(vb)?;

        let image = Tensor::zeros((1, 3, 224, 224), DType::F32, &device)?;
        let visual_tokens = model.encode_image(&image)?;

        // NaViT huge: 1280 hidden size, 14x14 + CLS = 197 tokens
        assert_eq!(visual_tokens.dims(), &[1, 197, 1280]);

        Ok(())
    }

    #[test]
    fn test_points_reader_vision_prefix() -> Result<()> {
        let device = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &device);

        let model = points_reader(vb)?;

        let image = Tensor::zeros((1, 3, 224, 224), DType::F32, &device)?;
        let vision_prefix = model.get_vision_prefix(&image)?;

        // After projection: 197 tokens, 1536 dims (Qwen2.5-3B hidden size)
        assert_eq!(vision_prefix.dims(), &[1, 197, 1536]);

        Ok(())
    }

    #[test]
    fn test_document_prompts() {
        assert!(DocumentPrompts::extraction_prompt().contains("Markdown"));
        assert!(DocumentPrompts::table_prompt().contains("HTML"));
        assert!(DocumentPrompts::formula_prompt().contains("LaTeX"));
    }
}
