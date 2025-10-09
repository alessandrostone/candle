//! Qwen2-VL Vision Encoder
//! Based on: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py
//!
//! Key features:
//! - 3D convolution for patch embedding (temporal + spatial)
//! - Vision-specific rotary position embeddings
//! - Supports variable resolution images

use candle::{IndexOp, Module, Result, Tensor, D};
use candle_nn::{layer_norm, linear, ops::softmax, LayerNorm, Linear, VarBuilder};

/// Configuration for Qwen2-VL vision encoder
#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub depth: usize,                    // Number of transformer layers
    pub embed_dim: usize,                // Embedding dimension (output of patch embed)
    pub hidden_size: usize,              // Hidden dimension in transformers
    pub num_heads: usize,                // Number of attention heads
    pub in_channels: usize,              // Input channels (usually 3 for RGB)
    pub patch_size: usize,               // Spatial patch size (e.g., 14)
    pub temporal_patch_size: usize,      // Temporal patch size (e.g., 2)
    pub spatial_merge_size: usize,       // Spatial merge size
    pub mlp_ratio: usize,                // MLP hidden size ratio
    pub layer_norm_eps: f64,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            depth: 32,
            embed_dim: 1280,
            hidden_size: 3584,
            num_heads: 16,
            in_channels: 3,
            patch_size: 14,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            mlp_ratio: 4,
            layer_norm_eps: 1e-6,
        }
    }
}

impl VisionConfig {
    /// Create config from POINTS-Reader JSON (actual architecture from weights)
    pub fn from_points_reader_config() -> Self {
        Self {
            depth: 32,
            embed_dim: 1280,
            hidden_size: 1280,              // Blocks use 1280, NOT 3584
            num_heads: 16,                  // 3840 / (3 * 80) = 16 heads
            in_channels: 3,
            patch_size: 14,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            mlp_ratio: 4,                   // 5120 / 1280 = 4
            layer_norm_eps: 1e-6,
        }
    }
}

/// Vision Rotary Position Embedding
/// Generates rotary embeddings for 3D vision inputs (temporal, height, width)
pub struct VisionRotaryEmbedding {
    inv_freq: Tensor,
    dim: usize,
}

impl VisionRotaryEmbedding {
    pub fn new(dim: usize, theta: f64, device: &candle::Device) -> Result<Self> {
        // inv_freq = 1.0 / (theta ** (arange(0, dim, 2) / dim))
        let inv_freq: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| 1.0 / theta.powf(i as f64 / dim as f64) as f32)
            .collect();

        let inv_freq = Tensor::from_vec(inv_freq, (dim / 2,), device)?;

        Ok(Self { inv_freq, dim })
    }

    /// Generate rotary embeddings for a sequence of given length
    pub fn forward(&self, seqlen: usize) -> Result<Tensor> {
        // seq = arange(seqlen)
        let seq = Tensor::arange(0u32, seqlen as u32, self.inv_freq.device())?
            .to_dtype(self.inv_freq.dtype())?;

        // freqs = outer(seq, inv_freq)
        let freqs = seq.unsqueeze(1)?.broadcast_mul(&self.inv_freq.unsqueeze(0)?)?;

        Ok(freqs)
    }
}

/// 3D Patch Embedding
/// Converts image to patches using 3D convolution (temporal + spatial)
pub struct PatchEmbed {
    proj_weight: Tensor,
    proj_bias: Option<Tensor>,
    in_channels: usize,
    embed_dim: usize,
    temporal_patch_size: usize,
    patch_size: usize,
}

impl PatchEmbed {
    pub fn new(config: &VisionConfig, vb: VarBuilder) -> Result<Self> {
        // Load 3D convolution weights
        // Shape: [embed_dim, in_channels, temporal_patch_size, patch_size, patch_size]
        let proj_weight = vb.get(
            (
                config.embed_dim,
                config.in_channels,
                config.temporal_patch_size,
                config.patch_size,
                config.patch_size,
            ),
            "proj.weight",
        )?;

        let proj_bias = vb.get(config.embed_dim, "proj.bias").ok();

        Ok(Self {
            proj_weight,
            proj_bias,
            in_channels: config.in_channels,
            embed_dim: config.embed_dim,
            temporal_patch_size: config.temporal_patch_size,
            patch_size: config.patch_size,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Input x: [batch, channels, height, width]
        let (batch, channels, height, width) = x.dims4()?;

        // Calculate number of patches
        let num_patches_h = height / self.patch_size;
        let num_patches_w = width / self.patch_size;

        // Extract patches: unfold spatially
        // For simplicity, we'll process patch by patch
        let mut patches = Vec::new();

        for i in 0..num_patches_h {
            for j in 0..num_patches_w {
                let h_start = i * self.patch_size;
                let w_start = j * self.patch_size;

                // Extract patch [batch, channels, patch_size, patch_size]
                let patch = x.i((
                    ..,
                    ..,
                    h_start..h_start + self.patch_size,
                    w_start..w_start + self.patch_size,
                ))?;

                // Add temporal dimension for 3D conv [batch, channels, temporal=1, h, w]
                let patch = patch.unsqueeze(2)?;

                // Apply 3D convolution (currently a workaround using 2D)
                let embedded = self.conv3d_workaround(&patch)?;

                patches.push(embedded);
            }
        }

        // Stack patches: [batch, num_patches, embed_dim]
        let x = Tensor::stack(&patches, 1)?;

        // Apply bias if present
        let x = match &self.proj_bias {
            Some(bias) => x.broadcast_add(&bias.reshape((1, 1, self.embed_dim))?)?,
            None => x,
        };

        Ok(x)
    }

    /// Workaround for 3D convolution using 2D conv
    /// Process each temporal slice and combine
    fn conv3d_workaround(&self, x: &Tensor) -> Result<Tensor> {
        let (batch, c, t, h, w) = x.dims5()?;

        // For single-frame images, we need to pad temporal dimension
        // The weights expect temporal_patch_size=2, but we have t=1
        // So we need to pad or slice the weights appropriately

        // Slice weights to use only first temporal slice
        // weights: [embed_dim, channels, 2, 14, 14] -> use [:, :, 0:1, :, :]
        let weight_slice = self.proj_weight.i((.., .., 0..1, .., ..))?;

        // Merge temporal into channels: [batch, c*t, h, w]
        let x = x.reshape((batch, c * t, h, w))?;

        // Reshape sliced weights: [embed_dim, channels, 1, 14, 14] -> [embed_dim, channels*1, 14, 14]
        let (out_c, in_c, _t, h, w) = weight_slice.dims5()?;
        let weight_2d = weight_slice.reshape((out_c, in_c * t, h, w))?;

        // Apply 2D convolution with stride=patch_size
        let result = x.conv2d(
            &weight_2d,
            0,                  // padding
            self.patch_size,    // stride = patch_size
            1,                  // dilation
            1,                  // groups
        )?;

        // Result should be [batch, embed_dim, 1, 1] after convolution
        // Flatten to [batch, embed_dim]
        result.flatten_from(1)
    }
}

/// Multi-head attention for vision
pub struct VisionAttention {
    qkv: Linear,
    proj: Linear,
    num_heads: usize,
    head_dim: usize,
}

impl VisionAttention {
    pub fn new(hidden_size: usize, num_heads: usize, vb: VarBuilder) -> Result<Self> {
        let head_dim = hidden_size / num_heads;

        let qkv = linear(hidden_size, hidden_size * 3, vb.pp("qkv"))?;
        let proj = linear(hidden_size, hidden_size, vb.pp("proj"))?;

        Ok(Self {
            qkv,
            proj,
            num_heads,
            head_dim,
        })
    }

    pub fn forward(&self, x: &Tensor, rope_cos: &Tensor, rope_sin: &Tensor) -> Result<Tensor> {
        let (batch_size, seq_len, hidden_size) = x.dims3()?;

        // QKV projection
        let qkv = self.qkv.forward(x)?;
        let qkv = qkv.reshape((batch_size, seq_len, 3, self.num_heads, self.head_dim))?;
        let qkv = qkv.permute((2, 0, 3, 1, 4))?; // (3, batch, heads, seq, head_dim)

        let q = qkv.i(0)?.contiguous()?;
        let k = qkv.i(1)?.contiguous()?;
        let v = qkv.i(2)?.contiguous()?;

        // Apply rotary embeddings
        let q = self.apply_rotary_pos_emb(&q, rope_cos, rope_sin)?;
        let k = self.apply_rotary_pos_emb(&k, rope_cos, rope_sin)?;

        // Attention
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let attn = q.matmul(&k.transpose(D::Minus2, D::Minus1)?)?;
        let attn = (attn * scale)?;
        let attn = softmax(&attn, D::Minus1)?;

        let out = attn.matmul(&v)?;
        let out = out.transpose(1, 2)?;
        let out = out.reshape((batch_size, seq_len, hidden_size))?;

        self.proj.forward(&out)
    }

    fn apply_rotary_pos_emb(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        // Simplified rotary embedding application
        // Full implementation would use candle_nn::rotary_emb::rope
        candle_nn::rotary_emb::rope(x, cos, sin)
    }
}

/// MLP block
pub struct VisionMlp {
    fc1: Linear,
    fc2: Linear,
}

impl VisionMlp {
    pub fn new(hidden_size: usize, intermediate_size: usize, vb: VarBuilder) -> Result<Self> {
        let fc1 = linear(hidden_size, intermediate_size, vb.pp("fc1"))?;
        let fc2 = linear(intermediate_size, hidden_size, vb.pp("fc2"))?;

        Ok(Self { fc1, fc2 })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.fc1.forward(x)?;
        // Qwen2-VL uses "quick_gelu" activation
        let x = self.quick_gelu(&x)?;
        self.fc2.forward(&x)
    }

    fn quick_gelu(&self, x: &Tensor) -> Result<Tensor> {
        // quick_gelu(x) = x * sigmoid(1.702 * x)
        let scaled = (x * 1.702)?;
        let sigmoid = candle_nn::ops::sigmoid(&scaled)?;
        x * sigmoid
    }
}

/// Vision Transformer Block
pub struct VisionBlock {
    norm1: LayerNorm,
    norm2: LayerNorm,
    attn: VisionAttention,
    mlp: VisionMlp,
}

impl VisionBlock {
    pub fn new(config: &VisionConfig, vb: VarBuilder) -> Result<Self> {
        let norm1 = layer_norm(config.hidden_size, config.layer_norm_eps, vb.pp("norm1"))?;
        let norm2 = layer_norm(config.hidden_size, config.layer_norm_eps, vb.pp("norm2"))?;
        let attn = VisionAttention::new(config.hidden_size, config.num_heads, vb.pp("attn"))?;
        let mlp = VisionMlp::new(
            config.hidden_size,
            config.hidden_size * config.mlp_ratio,
            vb.pp("mlp"),
        )?;

        Ok(Self {
            norm1,
            norm2,
            attn,
            mlp,
        })
    }

    pub fn forward(&self, x: &Tensor, rope_cos: &Tensor, rope_sin: &Tensor) -> Result<Tensor> {
        // Pre-norm + attention + residual
        let residual = x;
        let x = self.norm1.forward(x)?;
        let x = self.attn.forward(&x, rope_cos, rope_sin)?;
        let x = (x + residual)?;

        // Pre-norm + MLP + residual
        let residual = &x;
        let x = self.norm2.forward(&x)?;
        let x = self.mlp.forward(&x)?;
        x + residual
    }
}

/// Merger module that projects vision features to language model space
pub struct Merger {
    ln_q: LayerNorm,
    mlp_0: Linear,
    mlp_2: Linear,
}

impl Merger {
    pub fn new(input_dim: usize, intermediate_dim: usize, output_dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let ln_q = layer_norm(input_dim, eps, vb.pp("ln_q"))?;
        let mlp_0 = linear(intermediate_dim, intermediate_dim, vb.pp("mlp").pp("0"))?;
        let mlp_2 = linear(intermediate_dim, output_dim, vb.pp("mlp").pp("2"))?;

        Ok(Self { ln_q, mlp_0, mlp_2 })
    }

    pub fn forward(&self, x: &Tensor, spatial_merge_size: usize) -> Result<Tensor> {
        // Layer norm
        let x = self.ln_q.forward(x)?;

        // Spatial merge: combine 2x2 patches into one
        // Input: [batch, num_tokens, 1280]
        let (batch, num_tokens, hidden) = x.dims3()?;

        // Calculate grid size (assuming square grid)
        let grid_size = (num_tokens as f64).sqrt() as usize;

        // Reshape to [batch, grid_h, grid_w, hidden]
        let x = x.reshape((batch, grid_size, grid_size, hidden))?;

        // Spatial merge by factor: [batch, grid_h/merge, grid_w/merge, hidden*merge²]
        let new_grid = grid_size / spatial_merge_size;
        let merged_hidden = hidden * spatial_merge_size * spatial_merge_size;

        // Create merged tensor
        let mut all_merged = Vec::new();

        for b in 0..batch {
            let mut batch_patches = Vec::new();

            for i in 0..new_grid {
                for j in 0..new_grid {
                    // Extract 2x2 region and flatten
                    let h_start = i * spatial_merge_size;
                    let w_start = j * spatial_merge_size;

                    let region = x.i((
                        b..b + 1,
                        h_start..h_start + spatial_merge_size,
                        w_start..w_start + spatial_merge_size,
                        ..,
                    ))?;

                    // Flatten to [1, hidden*4]
                    let flattened = region.flatten_all()?.reshape((1, merged_hidden))?;
                    batch_patches.push(flattened);
                }
            }

            // Concatenate all patches for this batch
            let batch_result = Tensor::cat(&batch_patches, 0)?;
            all_merged.push(batch_result);
        }

        // Stack batches: [batch, new_num_tokens, hidden*4]
        let x = Tensor::stack(&all_merged, 0)?;

        // First MLP layer: expects 5120 input (1280 * 4)
        let x = self.mlp_0.forward(&x)?;
        let x = x.gelu_erf()?;

        // Second MLP layer: 5120 -> 3584
        self.mlp_2.forward(&x)
    }
}

/// Qwen2-VL Vision Encoder
pub struct Qwen2VLVisionModel {
    patch_embed: PatchEmbed,
    blocks: Vec<VisionBlock>,
    merger: Merger,
    rotary_emb: VisionRotaryEmbedding,
    config: VisionConfig,
}

impl Qwen2VLVisionModel {
    pub fn new(config: VisionConfig, vb: VarBuilder) -> Result<Self> {
        let patch_embed = PatchEmbed::new(&config, vb.pp("patch_embed"))?;

        let mut blocks = Vec::with_capacity(config.depth);
        let vb_blocks = vb.pp("blocks");
        for i in 0..config.depth {
            blocks.push(VisionBlock::new(&config, vb_blocks.pp(i))?);
        }

        // Merger: LayerNorm + 2-layer MLP (1280 -> 5120 -> 3584)
        let merger = Merger::new(
            config.embed_dim,        // 1280
            5120,                    // intermediate (hardcoded from weights)
            3584,                    // output dimension (to language model)
            config.layer_norm_eps,
            vb.pp("merger"),
        )?;

        // Rotary embeddings
        let rotary_emb = VisionRotaryEmbedding::new(
            config.hidden_size / config.num_heads,
            10000.0,
            vb.device(),
        )?;

        Ok(Self {
            patch_embed,
            blocks,
            merger,
            rotary_emb,
            config,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Patch embedding
        let mut x = self.patch_embed.forward(x)?;

        // Generate rotary embeddings
        let seq_len = x.dim(1)?;
        let rope_freqs = self.rotary_emb.forward(seq_len)?;
        let rope_cos = rope_freqs.cos()?;
        let rope_sin = rope_freqs.sin()?;

        // Transformer blocks
        for block in &self.blocks {
            x = block.forward(&x, &rope_cos, &rope_sin)?;
        }

        // Spatial merger: merges tokens and projects to language model space
        x = self.merger.forward(&x, self.config.spatial_merge_size)?;

        Ok(x)
    }
}

// Convenience constructor
pub fn qwen2_vl_vision_encoder(vb: VarBuilder) -> Result<Qwen2VLVisionModel> {
    let config = VisionConfig::from_points_reader_config();
    Qwen2VLVisionModel::new(config, vb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::{Device, DType};

    #[test]
    fn test_vision_rotary_embedding() -> Result<()> {
        let device = Device::Cpu;
        let rope = VisionRotaryEmbedding::new(64, 10000.0, &device)?;

        let freqs = rope.forward(10)?;
        assert_eq!(freqs.dims(), &[10, 32]); // seqlen x (dim/2)

        Ok(())
    }

    #[test]
    fn test_qwen2_vl_config() {
        let config = VisionConfig::from_points_reader_config();
        assert_eq!(config.depth, 32);
        assert_eq!(config.embed_dim, 1280);
        assert_eq!(config.patch_size, 14);
        assert_eq!(config.temporal_patch_size, 2);
    }
}
