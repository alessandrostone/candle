//! NaViT: Native Resolution Vision Transformer
//! Paper: "Patch n' Pack: NaViT, a Vision Transformer for any Aspect Ratio and Resolution"
//! https://arxiv.org/abs/2307.06304
//!
//! Key innovation: Variable resolution without resizing using factorized position embeddings

use candle::{IndexOp, Module, Result, Tensor, D};
use candle_nn::{layer_norm, linear, ops::softmax, Embedding, LayerNorm, Linear, VarBuilder};

/// Configuration for NaViT model
#[derive(Debug, Clone)]
pub struct Config {
    pub image_size: usize,
    pub patch_size: usize,
    pub num_channels: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub hidden_dropout_prob: f64,
    pub attention_probs_dropout_prob: f64,
    pub layer_norm_eps: f64,
    pub qkv_bias: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            image_size: 224,
            patch_size: 16,
            num_channels: 3,
            hidden_size: 768,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            intermediate_size: 3072,
            hidden_dropout_prob: 0.0,
            attention_probs_dropout_prob: 0.0,
            layer_norm_eps: 1e-6,
            qkv_bias: true,
        }
    }
}

impl Config {
    /// NaViT Base configuration (~86M params)
    pub fn navit_base() -> Self {
        Self {
            hidden_size: 768,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            intermediate_size: 3072,
            ..Default::default()
        }
    }

    /// NaViT Large configuration (~300M params)
    pub fn navit_large() -> Self {
        Self {
            hidden_size: 1024,
            num_hidden_layers: 24,
            num_attention_heads: 16,
            intermediate_size: 4096,
            ..Default::default()
        }
    }

    /// NaViT Huge configuration (~600M params, used in POINTS-Reader)
    pub fn navit_huge() -> Self {
        Self {
            hidden_size: 1280,
            num_hidden_layers: 32,
            num_attention_heads: 16,
            intermediate_size: 5120,
            ..Default::default()
        }
    }
}

/// Factorized 2D position embeddings for variable resolution
/// Instead of one embedding per position, this uses separate x and y embeddings
pub struct FactorizedPositionEmbedding {
    pos_embed_x: Embedding,
    pos_embed_y: Embedding,
    hidden_size: usize,
}

impl FactorizedPositionEmbedding {
    pub fn new(max_patches_x: usize, max_patches_y: usize, hidden_size: usize, vb: VarBuilder) -> Result<Self> {
        // Each dimension gets half the embedding size
        let embed_dim = hidden_size / 2;

        let pos_embed_x = Embedding::new(
            vb.get((max_patches_x, embed_dim), "pos_embed_x")?,
            embed_dim,
        );

        let pos_embed_y = Embedding::new(
            vb.get((max_patches_y, embed_dim), "pos_embed_y")?,
            embed_dim,
        );

        Ok(Self {
            pos_embed_x,
            pos_embed_y,
            hidden_size,
        })
    }

    /// Get position embeddings for given height and width (in patches)
    pub fn forward(&self, num_patches_h: usize, num_patches_w: usize, device: &candle::Device) -> Result<Tensor> {
        // Create position indices
        let pos_x = Tensor::arange(0u32, num_patches_w as u32, device)?;
        let pos_y = Tensor::arange(0u32, num_patches_h as u32, device)?;

        // Get embeddings for each dimension
        let embed_x = self.pos_embed_x.forward(&pos_x)?; // (w, hidden_size/2)
        let embed_y = self.pos_embed_y.forward(&pos_y)?; // (h, hidden_size/2)

        // Expand to 2D grid
        // embed_x: (1, w, hidden_size/2) -> (h, w, hidden_size/2)
        let embed_x = embed_x
            .unsqueeze(0)?
            .broadcast_as((num_patches_h, num_patches_w, self.hidden_size / 2))?;

        // embed_y: (h, 1, hidden_size/2) -> (h, w, hidden_size/2)
        let embed_y = embed_y
            .unsqueeze(1)?
            .broadcast_as((num_patches_h, num_patches_w, self.hidden_size / 2))?;

        // Concatenate x and y embeddings: (h, w, hidden_size)
        let pos_embed = Tensor::cat(&[&embed_x, &embed_y], 2)?;

        // Flatten spatial dimensions: (h * w, hidden_size)
        pos_embed.reshape((num_patches_h * num_patches_w, self.hidden_size))
    }
}

/// Patch embedding layer with support for variable resolutions
pub struct PatchEmbed {
    proj: candle_nn::Conv2d,
    patch_size: usize,
}

impl PatchEmbed {
    pub fn new(
        image_size: usize,
        patch_size: usize,
        num_channels: usize,
        hidden_size: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let config = candle_nn::Conv2dConfig {
            stride: patch_size,
            ..Default::default()
        };

        let proj = candle_nn::conv2d(num_channels, hidden_size, patch_size, config, vb.pp("proj"))?;

        Ok(Self { proj, patch_size })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // x: (batch_size, channels, height, width)
        let x = self.proj.forward(x)?; // (batch, hidden_size, h_patches, w_patches)

        let (b, c, h, w) = x.dims4()?;

        // Flatten spatial dimensions and transpose
        x.reshape((b, c, h * w))?.transpose(1, 2) // (batch, num_patches, hidden_size)
    }
}

/// Multi-head self-attention
pub struct Attention {
    qkv: Linear,
    proj: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl Attention {
    pub fn new(hidden_size: usize, num_heads: usize, qkv_bias: bool, vb: VarBuilder) -> Result<Self> {
        let head_dim = hidden_size / num_heads;
        let scale = 1.0 / (head_dim as f64).sqrt();

        let qkv = if qkv_bias {
            linear(hidden_size, hidden_size * 3, vb.pp("qkv"))?
        } else {
            linear(hidden_size, hidden_size * 3, vb.pp("qkv"))?
        };

        let proj = linear(hidden_size, hidden_size, vb.pp("proj"))?;

        Ok(Self {
            qkv,
            proj,
            num_heads,
            head_dim,
            scale,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (batch_size, seq_len, hidden_size) = x.dims3()?;

        // QKV projection
        let qkv = self.qkv.forward(x)?; // (batch, seq_len, 3 * hidden_size)

        let qkv = qkv.reshape((batch_size, seq_len, 3, self.num_heads, self.head_dim))?;
        let qkv = qkv.permute((2, 0, 3, 1, 4))?; // (3, batch, num_heads, seq_len, head_dim)

        let q = qkv.i(0)?.contiguous()?;
        let k = qkv.i(1)?.contiguous()?;
        let v = qkv.i(2)?.contiguous()?;

        // Attention scores
        let attn = q.matmul(&k.transpose(D::Minus2, D::Minus1)?)?; // (batch, num_heads, seq_len, seq_len)
        let attn = (attn * self.scale)?;
        let attn = softmax(&attn, D::Minus1)?;

        // Apply attention to values
        let x = attn.matmul(&v)?; // (batch, num_heads, seq_len, head_dim)
        let x = x.transpose(1, 2)?; // (batch, seq_len, num_heads, head_dim)
        let x = x.reshape((batch_size, seq_len, self.num_heads * self.head_dim))?;

        // Output projection
        self.proj.forward(&x)
    }
}

/// MLP (Feed-forward network)
pub struct MLP {
    fc1: Linear,
    fc2: Linear,
}

impl MLP {
    pub fn new(hidden_size: usize, intermediate_size: usize, vb: VarBuilder) -> Result<Self> {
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

/// Transformer block
pub struct Block {
    norm1: LayerNorm,
    attn: Attention,
    norm2: LayerNorm,
    mlp: MLP,
}

impl Block {
    pub fn new(config: &Config, vb: VarBuilder) -> Result<Self> {
        let norm1 = layer_norm(config.hidden_size, config.layer_norm_eps, vb.pp("norm1"))?;
        let attn = Attention::new(
            config.hidden_size,
            config.num_attention_heads,
            config.qkv_bias,
            vb.pp("attn"),
        )?;
        let norm2 = layer_norm(config.hidden_size, config.layer_norm_eps, vb.pp("norm2"))?;
        let mlp = MLP::new(
            config.hidden_size,
            config.intermediate_size,
            vb.pp("mlp"),
        )?;

        Ok(Self {
            norm1,
            attn,
            norm2,
            mlp,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Pre-norm architecture (like ViT)
        let residual = x;
        let x = self.norm1.forward(x)?;
        let x = self.attn.forward(&x)?;
        let x = (x + residual)?;

        let residual = &x;
        let x = self.norm2.forward(&x)?;
        let x = self.mlp.forward(&x)?;
        x + residual
    }
}

/// NaViT Model
pub struct NaViT {
    patch_embed: PatchEmbed,
    cls_token: Tensor,
    pos_embed: FactorizedPositionEmbedding,
    blocks: Vec<Block>,
    norm: LayerNorm,
    config: Config,
}

impl NaViT {
    pub fn new(config: Config, vb: VarBuilder) -> Result<Self> {
        let patch_embed = PatchEmbed::new(
            config.image_size,
            config.patch_size,
            config.num_channels,
            config.hidden_size,
            vb.pp("patch_embed"),
        )?;

        let cls_token = vb.get((1, 1, config.hidden_size), "cls_token")?;

        // Max patches in each dimension (for variable resolution up to 2x image_size)
        let max_patches = (config.image_size * 2) / config.patch_size;
        let pos_embed = FactorizedPositionEmbedding::new(
            max_patches,
            max_patches,
            config.hidden_size,
            vb.pp("pos_embed"),
        )?;

        let mut blocks = Vec::with_capacity(config.num_hidden_layers);
        let vb_blocks = vb.pp("blocks");
        for i in 0..config.num_hidden_layers {
            blocks.push(Block::new(&config, vb_blocks.pp(i))?);
        }

        let norm = layer_norm(config.hidden_size, config.layer_norm_eps, vb.pp("norm"))?;

        Ok(Self {
            patch_embed,
            cls_token,
            pos_embed,
            blocks,
            norm,
            config,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (batch_size, _channels, height, width) = x.dims4()?;

        // Patch embedding
        let x = self.patch_embed.forward(x)?; // (batch, num_patches, hidden_size)
        let num_patches = x.dim(1)?;

        // Calculate patches per dimension
        let num_patches_h = height / self.config.patch_size;
        let num_patches_w = width / self.config.patch_size;

        // Add position embeddings
        let pos_embed = self.pos_embed.forward(num_patches_h, num_patches_w, x.device())?;
        let pos_embed = pos_embed.unsqueeze(0)?.broadcast_as((batch_size, num_patches, self.config.hidden_size))?;
        let x = x.add(&pos_embed)?;

        // Prepend CLS token
        let cls_token = self.cls_token.broadcast_as((batch_size, 1, self.config.hidden_size))?;
        let x = Tensor::cat(&[&cls_token, &x], 1)?;

        // Transformer blocks
        let mut x = x;
        for block in &self.blocks {
            x = block.forward(&x)?;
        }

        // Final layer norm
        let x = self.norm.forward(&x)?;

        // Return CLS token
        x.i((.., 0, ..))
    }

    /// Forward pass returning all tokens (for vision-language fusion)
    pub fn forward_all_tokens(&self, x: &Tensor) -> Result<Tensor> {
        let (batch_size, _channels, height, width) = x.dims4()?;

        // Patch embedding
        let x = self.patch_embed.forward(x)?;
        let num_patches = x.dim(1)?;

        // Calculate patches per dimension
        let num_patches_h = height / self.config.patch_size;
        let num_patches_w = width / self.config.patch_size;

        // Add position embeddings
        let pos_embed = self.pos_embed.forward(num_patches_h, num_patches_w, x.device())?;
        let pos_embed = pos_embed.unsqueeze(0)?.broadcast_as((batch_size, num_patches, self.config.hidden_size))?;
        let x = x.add(&pos_embed)?;

        // Prepend CLS token
        let cls_token = self.cls_token.broadcast_as((batch_size, 1, self.config.hidden_size))?;
        let x = Tensor::cat(&[&cls_token, &x], 1)?;

        // Transformer blocks
        let mut x = x;
        for block in &self.blocks {
            x = block.forward(&x)?;
        }

        // Final layer norm
        self.norm.forward(&x)
    }
}

// Convenience constructors
pub fn navit_base(vb: VarBuilder) -> Result<NaViT> {
    NaViT::new(Config::navit_base(), vb)
}

pub fn navit_large(vb: VarBuilder) -> Result<NaViT> {
    NaViT::new(Config::navit_large(), vb)
}

pub fn navit_huge(vb: VarBuilder) -> Result<NaViT> {
    NaViT::new(Config::navit_huge(), vb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::{Device, DType};

    #[test]
    fn test_factorized_position_embedding() -> Result<()> {
        let device = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &device);

        let pos_embed = FactorizedPositionEmbedding::new(28, 28, 768, vb.pp("pos_embed"))?;

        // Test different resolutions
        let embed1 = pos_embed.forward(14, 14, &device)?;
        assert_eq!(embed1.dims(), &[14 * 14, 768]);

        let embed2 = pos_embed.forward(28, 14, &device)?;
        assert_eq!(embed2.dims(), &[28 * 14, 768]);

        Ok(())
    }

    #[test]
    fn test_navit_variable_resolution() -> Result<()> {
        let device = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &device);

        let model = navit_base(vb)?;

        // Test different input sizes
        let sizes = vec![(224, 224), (448, 224), (224, 448), (448, 448)];

        for (h, w) in sizes {
            let input = Tensor::zeros((1, 3, h, w), DType::F32, &device)?;
            let output = model.forward(&input)?;
            assert_eq!(output.dims(), &[1, 768]);
        }

        Ok(())
    }

    #[test]
    fn test_navit_forward_all_tokens() -> Result<()> {
        let device = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &device);

        let model = navit_base(vb)?;

        let input = Tensor::zeros((2, 3, 224, 224), DType::F32, &device)?;
        let output = model.forward_all_tokens(&input)?;

        // CLS token + 14x14 patches = 197 tokens
        assert_eq!(output.dims(), &[2, 197, 768]);

        Ok(())
    }
}
