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

    /// Generate rotary embeddings for a sequence of given length (1D version)
    pub fn forward(&self, seqlen: usize) -> Result<Tensor> {
        // seq = arange(seqlen)
        let seq = Tensor::arange(0u32, seqlen as u32, self.inv_freq.device())?
            .to_dtype(self.inv_freq.dtype())?;

        // freqs = outer(seq, inv_freq)
        let freqs = seq.unsqueeze(1)?.broadcast_mul(&self.inv_freq.unsqueeze(0)?)?;

        Ok(freqs)
    }

    /// Generate 3D rotary embeddings for vision tokens with grid structure
    /// grid_thw: (temporal, height, width) dimensions
    pub fn forward_3d(&self, temporal: usize, height: usize, width: usize) -> Result<(Tensor, Tensor)> {
        // Split embedding dimension into 3 parts for t, h, w
        let dim_t = self.dim / 4;  // Temporal gets 1/4
        let dim_spatial = (self.dim - dim_t) / 2;  // Height and width each get 3/8

        // Create position indices for each dimension
        let t_positions = Tensor::arange(0u32, temporal as u32, self.inv_freq.device())?
            .to_dtype(self.inv_freq.dtype())?;
        let h_positions = Tensor::arange(0u32, height as u32, self.inv_freq.device())?
            .to_dtype(self.inv_freq.dtype())?;
        let w_positions = Tensor::arange(0u32, width as u32, self.inv_freq.device())?
            .to_dtype(self.inv_freq.dtype())?;

        // Get frequency vectors for each dimension
        let inv_freq_t = self.inv_freq.narrow(0, 0, dim_t / 2)?;
        let inv_freq_h = self.inv_freq.narrow(0, 0, dim_spatial / 2)?;
        let inv_freq_w = self.inv_freq.narrow(0, 0, dim_spatial / 2)?;

        // Compute rotary embeddings for each dimension
        let freqs_t = t_positions.unsqueeze(1)?.broadcast_mul(&inv_freq_t.unsqueeze(0)?)?;
        let freqs_h = h_positions.unsqueeze(1)?.broadcast_mul(&inv_freq_h.unsqueeze(0)?)?;
        let freqs_w = w_positions.unsqueeze(1)?.broadcast_mul(&inv_freq_w.unsqueeze(0)?)?;

        // Create a grid of all position combinations: (t, h, w)
        let seq_len = temporal * height * width;
        let mut all_freqs = Vec::new();

        for t in 0..temporal {
            for h in 0..height {
                for w in 0..width {
                    // Concatenate frequencies from all three dimensions
                    let freq_t = freqs_t.get(t)?;
                    let freq_h = freqs_h.get(h)?;
                    let freq_w = freqs_w.get(w)?;

                    let combined = Tensor::cat(&[&freq_t, &freq_h, &freq_w], 0)?;
                    all_freqs.push(combined);
                }
            }
        }

        // Stack all position embeddings: (seq_len, dim/2)
        let freqs = Tensor::stack(&all_freqs, 0)?;

        // Return cos and sin
        Ok((freqs.cos()?, freqs.sin()?))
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

        // IMPORTANT: Qwen2-VL requires temporal_patch_size=2 for 3D convolution
        // For images, duplicate the frame to create [batch, channels, 2, height, width]
        let x = Tensor::stack(&[x, x], 2)?; // [batch, channels, 2, height, width]

        eprintln!("   [PatchEmbed] Input after temporal duplication: {:?}", x.shape());

        // Apply 3D convolution directly on the full image
        // This will extract patches automatically with stride=(temporal_patch_size, patch_size, patch_size)
        // Input: [batch, channels, 2, height, width]
        // Output: [batch, embed_dim, 1, num_patches_h, num_patches_w]
        let x = self.apply_3d_conv(&x)?;

        eprintln!("   [PatchEmbed] After 3D conv: {:?}", x.shape());

        // Flatten spatial dimensions: [batch, embed_dim, 1, h, w] -> [batch, embed_dim, h*w]
        let (b, embed_dim, _t, h, w) = x.dims5()?;
        let num_patches = h * w;
        let x = x.reshape((b, embed_dim, num_patches))?;

        // Transpose to [batch, num_patches, embed_dim]
        let x = x.transpose(1, 2)?;

        // Apply bias if present
        let x = match &self.proj_bias {
            Some(bias) => x.broadcast_add(&bias.reshape((1, 1, self.embed_dim))?)?,
            None => x,
        };

        Ok(x)
    }

    /// Apply 3D convolution using 2D conv workaround
    /// Processes full image with stride to extract patches
    /// Input: [batch, channels, 2, height, width]
    /// Output: [batch, embed_dim, 1, num_patches_h, num_patches_w]
    fn apply_3d_conv(&self, x: &Tensor) -> Result<Tensor> {
        let (batch, c, t, h, w) = x.dims5()?;

        // Merge temporal dimension into channels: [batch, c*t, h, w]
        // This allows us to use 2D conv to simulate 3D conv
        let x = x.reshape((batch, c * t, h, w))?;

        // Reshape 3D weights: [embed_dim, channels, 2, 14, 14] -> [embed_dim, channels*2, 14, 14]
        let (out_c, in_c, _t, kh, kw) = self.proj_weight.dims5()?;
        let weight_2d = self.proj_weight.reshape((out_c, in_c * t, kh, kw))?;

        // Apply 2D convolution with stride=patch_size on full image
        // This extracts patches automatically
        // Input: [batch, 6, 448, 448]  (3 channels * 2 temporal)
        // Kernel: [1280, 6, 14, 14]
        // Stride: 14
        // Output: [batch, 1280, 32, 32]  (32 = 448/14 patches)
        let result = x.conv2d(
            &weight_2d,
            0,                  // padding
            self.patch_size,    // stride = patch_size to extract non-overlapping patches
            1,                  // dilation
            1,                  // groups
        )?;

        // Add temporal dimension back: [batch, embed_dim, h, w] -> [batch, embed_dim, 1, h, w]
        let (b, e, h, w) = result.dims4()?;
        result.reshape((b, e, 1, h, w))
    }

    /// Process preprocessed patches from Qwen2VLImageProcessor
    /// Input: [num_patches, channels * temporal_patch_size * patch_size * patch_size]
    /// Output: [1, num_patches, embed_dim]
    pub fn forward_preprocessed(&self, patches: &Tensor) -> Result<Tensor> {
        let (num_patches, _patch_features) = patches.dims2()?;

        // Reshape each patch to [channels, temporal, patch_h, patch_w]
        // patch_features = 3 * 2 * 14 * 14 = 1176
        let patches = patches.reshape((
            num_patches,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        ))?;

        // Apply 3D convolution to each patch
        // Weights: [embed_dim, channels, temporal, patch_h, patch_w]
        // For each patch: [channels, temporal, patch_h, patch_w] * weights -> [embed_dim]

        let mut embedded_patches = Vec::new();

        for i in 0..num_patches {
            let patch = patches.i(i)?; // [channels, temporal, patch_h, patch_w]

            // Apply convolution: patch * weights
            // This is equivalent to the 3D conv projection
            let patch_embedded = self.apply_conv_to_patch(&patch)?; // [embed_dim]

            embedded_patches.push(patch_embedded);
        }

        // Stack: [num_patches, embed_dim]
        let x = Tensor::stack(&embedded_patches, 0)?;

        // Add batch dimension: [1, num_patches, embed_dim]
        let x = x.unsqueeze(0)?;

        // Apply bias if present
        let x = match &self.proj_bias {
            Some(bias) => x.broadcast_add(&bias.reshape((1, 1, self.embed_dim))?)?,
            None => x,
        };

        Ok(x)
    }

    /// Apply 3D convolution to a single patch
    /// Input: [channels, temporal, patch_h, patch_w]
    /// Output: [embed_dim]
    fn apply_conv_to_patch(&self, patch: &Tensor) -> Result<Tensor> {
        // Weights: [embed_dim, channels, temporal, patch_h, patch_w]
        // Patch: [channels, temporal, patch_h, patch_w]

        // Flatten patch: [channels * temporal * patch_h * patch_w]
        let patch_flat = patch.flatten_all()?;

        // Flatten each filter in weights: [embed_dim, channels * temporal * patch_h * patch_w]
        let (embed_dim, c, t, h, w) = self.proj_weight.dims5()?;
        let weights_flat = self.proj_weight.reshape((embed_dim, c * t * h * w))?;

        // Matrix multiply: [embed_dim, features] * [features] -> [embed_dim]
        weights_flat.matmul(&patch_flat.unsqueeze(1)?)?.squeeze(1)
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
        // Cast cos/sin to match input dtype (important for F16 on GPU)
        let cos = cos.to_dtype(x.dtype())?;
        let sin = sin.to_dtype(x.dtype())?;
        candle_nn::rotary_emb::rope(x, &cos, &sin)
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
            3584,                    // output dimension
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

        // Compute grid dimensions from input shape
        // Input is [batch, seq_len, hidden], where seq_len = temporal * height * width
        let (batch, seq_len, _hidden) = x.dims3()?;

        // For images: temporal=1, height=width=sqrt(seq_len)
        let temporal = 1;
        let spatial_size = (seq_len as f64).sqrt() as usize;
        let height = spatial_size;
        let width = spatial_size;

        eprintln!("   [Vision Forward] Grid: t={}, h={}, w={}, seq_len={}", temporal, height, width, seq_len);

        // Generate 3D rotary embeddings based on grid structure
        let (rope_cos, rope_sin) = self.rotary_emb.forward_3d(temporal, height, width)?;

        // Transformer blocks with 3D RoPE
        for block in &self.blocks {
            x = block.forward(&x, &rope_cos, &rope_sin)?;
        }

        // Spatial merger: merges tokens and projects to language model space
        x = self.merger.forward(&x, self.config.spatial_merge_size)?;

        Ok(x)
    }

    /// Forward without applying the merger (returns blocks output)
    /// Useful when a custom projection layer is used externally
    pub fn forward_without_merger(&self, x: &Tensor) -> Result<Tensor> {
        // Patch embedding
        let mut x = self.patch_embed.forward(x)?;

        // Compute grid dimensions from input shape
        let (_batch, seq_len, _hidden) = x.dims3()?;

        // For images: temporal=1, height=width=sqrt(seq_len)
        let temporal = 1;
        let spatial_size = (seq_len as f64).sqrt() as usize;
        let height = spatial_size;
        let width = spatial_size;

        eprintln!("   [Vision Without Merger] Grid: t={}, h={}, w={}, seq_len={}", temporal, height, width, seq_len);

        // Generate 3D rotary embeddings based on grid structure
        let (rope_cos, rope_sin) = self.rotary_emb.forward_3d(temporal, height, width)?;

        // Transformer blocks only with 3D RoPE
        for block in &self.blocks {
            x = block.forward(&x, &rope_cos, &rope_sin)?;
        }

        Ok(x)
    }

    /// Forward with preprocessed patches from Qwen2VLImageProcessor
    /// Bypasses patch embedding as patches are already extracted
    pub fn forward_without_merger_preprocessed(
        &self,
        patches: &Tensor,
        grid_thw: (usize, usize, usize),
    ) -> Result<Tensor> {
        // Process preprocessed patches through patch embedding
        let mut x = self.patch_embed.forward_preprocessed(patches)?;

        let (temporal, height, width) = grid_thw;

        // Generate 3D rotary embeddings based on provided grid structure
        let (rope_cos, rope_sin) = self.rotary_emb.forward_3d(temporal, height, width)?;

        // Transformer blocks with 3D RoPE
        for block in &self.blocks {
            x = block.forward(&x, &rope_cos, &rope_sin)?;
        }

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
