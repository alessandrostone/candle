//! Qwen2-VL Vision Encoder
//! Based on: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2_vl/modeling_qwen2_vl.py
//!
//! Key features:
//! - 3D convolution for patch embedding (temporal + spatial)
//! - Vision-specific rotary position embeddings
//! - Supports variable resolution images

use candle::{DType, IndexOp, Module, Result, Tensor, D};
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

    /// Generate 2D rotary embeddings for vision tokens with grid structure
    /// CORRECTED to match HuggingFace implementation: uses 2D spatial positions with spatial merge reordering
    /// grid_thw: (temporal, height, width) dimensions
    /// spatial_merge_size: size of spatial blocks to merge (typically 2 for 2x2 merging)
    pub fn forward_3d(&self, temporal: usize, height: usize, width: usize, spatial_merge_size: usize) -> Result<(Tensor, Tensor)> {
        // BUG #12 FIX: HuggingFace reshapes and permutes position IDs to match spatial merging!
        // This ensures RoPE positions align with how vision projector merges 2x2 blocks.
        //
        // PyTorch code:
        // hpos_ids = hpos_ids.reshape(h // merge_size, merge_size, w // merge_size, merge_size)
        // hpos_ids = hpos_ids.permute(0, 2, 1, 3).flatten()

        let original_device = self.inv_freq.device();

        // PERFORMANCE: Compute RoPE on CPU, then move to target device
        let cpu_device = candle::Device::Cpu;

        // Step 1: Create height position indices with spatial merge reordering
        // hpos_ids = torch.arange(h).unsqueeze(1).expand(-1, w)  [h, w]
        let h_pos = Tensor::arange(0u32, height as u32, &cpu_device)?;
        let mut hpos_ids = h_pos.unsqueeze(1)?.broadcast_as((height, width))?; // [h, w]

        // Reshape for spatial merging: [h, w] -> [h/merge, merge, w/merge, merge]
        let h_blocks = height / spatial_merge_size;
        let w_blocks = width / spatial_merge_size;
        hpos_ids = hpos_ids.reshape((h_blocks, spatial_merge_size, w_blocks, spatial_merge_size))?;

        // Permute to group 2x2 blocks: [h/merge, w/merge, merge, merge]
        hpos_ids = hpos_ids.permute((0, 2, 1, 3))?;

        // Flatten: [h/merge * w/merge * merge * merge] = [h * w]
        let hpos_ids = hpos_ids.flatten_all()?;

        // Step 2: Create width position indices with spatial merge reordering
        // wpos_ids = torch.arange(w).unsqueeze(0).expand(h, -1)  [h, w]
        let w_pos = Tensor::arange(0u32, width as u32, &cpu_device)?;
        let mut wpos_ids = w_pos.unsqueeze(0)?.broadcast_as((height, width))?; // [h, w]

        // Reshape and permute (same as height)
        wpos_ids = wpos_ids.reshape((h_blocks, spatial_merge_size, w_blocks, spatial_merge_size))?;
        wpos_ids = wpos_ids.permute((0, 2, 1, 3))?;
        let wpos_ids = wpos_ids.flatten_all()?;

        // Step 3: Stack height and width position IDs: [h*w, 2]
        let pos_ids = Tensor::stack(&[&hpos_ids, &wpos_ids], 1)?;

        // Step 4: Repeat across temporal dimension
        let mut all_pos_ids = Vec::new();
        for _ in 0..temporal {
            all_pos_ids.push(pos_ids.clone());
        }
        let pos_ids = Tensor::cat(&all_pos_ids.iter().collect::<Vec<_>>(), 0)?; // [t * h * w, 2]

        // Step 5: Compute rotary embeddings using max grid size (like PyTorch)
        let max_grid_size = height.max(width);

        // Generate rotary embeddings for max_grid_size ON CPU
        let inv_freq_cpu = self.inv_freq.to_device(&cpu_device)?;
        let max_seq = Tensor::arange(0u32, max_grid_size as u32, &cpu_device)?
            .to_dtype(inv_freq_cpu.dtype())?;
        let freqs = max_seq.unsqueeze(1)?.broadcast_mul(&inv_freq_cpu.unsqueeze(0)?)?; // [max_grid_size, dim/2]

        // Step 6: Index embeddings with position IDs (vectorized ON CPU - much faster!)
        // pos_ids: [total_seq_len, 2] where columns are [h_idx, w_idx]
        // freqs: [max_grid_size, dim/2]

        // Extract h and w indices: both [total_seq_len]
        let h_indices = pos_ids.i((.., 0))?.contiguous()?;
        let w_indices = pos_ids.i((.., 1))?.contiguous()?;

        // Index into freqs tensor using h and w indices (FAST on CPU)
        // This is equivalent to freqs[h_indices] and freqs[w_indices]
        let freq_h = freqs.index_select(&h_indices, 0)?; // [total_seq_len, dim/2]
        let freq_w = freqs.index_select(&w_indices, 0)?; // [total_seq_len, dim/2]

        // ADD h and w frequencies instead of concatenating (both are dim/2)
        // This combines the 2D spatial information into a single embedding
        let freqs = (freq_h + freq_w)?; // [total_seq_len, dim/2]

        // NOTE: PyTorch duplicates embeddings (torch.cat((freqs, freqs), dim=-1))
        // but Candle's rope() function handles this internally, so we keep dim/2

        // Candle's rope function expects [batch_or_1, seq_len, dim/2]
        // Add batch dimension
        let freqs = freqs.unsqueeze(0)?; // [1, total_seq_len, dim/2]

        // Compute cos and sin on CPU
        let cos = freqs.cos()?;
        let sin = freqs.sin()?;

        // Move results to original device (GPU if needed)
        let cos = cos.to_device(original_device)?;
        let sin = sin.to_device(original_device)?;

        // Return cos and sin
        Ok((cos, sin))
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

    /// Get reference for forward_preprocessed (public method already exists)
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
        // IMPORTANT: PyTorch computes softmax in F32 then converts back for numerical stability
        let original_dtype = attn.dtype();
        let attn = attn.to_dtype(DType::F32)?;
        let attn = softmax(&attn, D::Minus1)?;
        let attn = attn.to_dtype(original_dtype)?;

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
        let x_attn = self.attn.forward(&x, rope_cos, rope_sin)?;
        let x = (x_attn + residual)?;

        // Pre-norm + MLP + residual
        let residual = &x;
        let x_norm2 = self.norm2.forward(&x)?;
        let x_mlp = self.mlp.forward(&x_norm2)?;
        x_mlp + residual
    }

    pub fn forward_debug(&self, x: &Tensor, rope_cos: &Tensor, rope_sin: &Tensor, block_idx: usize) -> Result<Tensor> {
        // Pre-norm + attention + residual
        let residual = x;
        let x_norm1 = self.norm1.forward(x)?;
        let x_attn = self.attn.forward(&x_norm1, rope_cos, rope_sin)?;
        let x_after_attn = (x_attn + residual)?;

        if block_idx == 31 {
            let x_f32 = x_after_attn.to_dtype(candle::DType::F32)?;
            let min = x_f32.flatten_all()?.min(0)?.to_vec0::<f32>()?;
            let max = x_f32.flatten_all()?.max(0)?.to_vec0::<f32>()?;
            eprintln!("     [Block 31 DEBUG] After attn+residual: min={:.3}, max={:.3}", min, max);
        }

        // Pre-norm + MLP + residual
        let residual = &x_after_attn;
        let x_norm2 = self.norm2.forward(&x_after_attn)?;

        if block_idx == 31 {
            let x_f32 = x_norm2.to_dtype(candle::DType::F32)?;
            let min = x_f32.flatten_all()?.min(0)?.to_vec0::<f32>()?;
            let max = x_f32.flatten_all()?.max(0)?.to_vec0::<f32>()?;
            eprintln!("     [Block 31 DEBUG] After norm2 (input to MLP): min={:.3}, max={:.3}", min, max);
        }

        let x_mlp = self.mlp.forward(&x_norm2)?;

        if block_idx == 31 {
            let x_f32 = x_mlp.to_dtype(candle::DType::F32)?;
            let min = x_f32.flatten_all()?.min(0)?.to_vec0::<f32>()?;
            let max = x_f32.flatten_all()?.max(0)?.to_vec0::<f32>()?;
            eprintln!("     [Block 31 DEBUG] After MLP (before residual): min={:.3}, max={:.3}", min, max);
        }

        let result = (x_mlp + residual)?;

        if block_idx == 31 {
            let x_f32 = result.to_dtype(candle::DType::F32)?;
            let min = x_f32.flatten_all()?.min(0)?.to_vec0::<f32>()?;
            let max = x_f32.flatten_all()?.max(0)?.to_vec0::<f32>()?;
            eprintln!("     [Block 31 DEBUG] After MLP+residual: min={:.3}, max={:.3}", min, max);
        }

        Ok(result)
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
        eprintln!("     Loading patch embed...");
        let patch_embed = PatchEmbed::new(&config, vb.pp("patch_embed"))?;
        eprintln!("     ✓ Patch embed loaded");

        eprintln!("     Loading {} vision transformer blocks...", config.depth);
        let mut blocks = Vec::with_capacity(config.depth);
        let vb_blocks = vb.pp("blocks");
        for i in 0..config.depth {
            if i % 10 == 0 {
                eprintln!("       Block {}/{}...", i, config.depth);
            }
            blocks.push(VisionBlock::new(&config, vb_blocks.pp(i))?);
        }
        eprintln!("     ✓ All vision blocks loaded");

        eprintln!("     Loading merger...");
        // Merger: LayerNorm + 2-layer MLP (1280 -> 5120 -> 3584)
        let merger = Merger::new(
            config.embed_dim,        // 1280
            5120,                    // intermediate (hardcoded from weights)
            3584,                    // output dimension
            config.layer_norm_eps,
            vb.pp("merger"),
        )?;
        eprintln!("     ✓ Merger loaded");

        eprintln!("     Creating rotary embeddings...");
        // Rotary embeddings
        let rotary_emb = VisionRotaryEmbedding::new(
            config.hidden_size / config.num_heads,
            10000.0,
            vb.device(),
        )?;
        eprintln!("     ✓ Rotary embeddings created");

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

        // DEBUG: Check patch embedding output
        let x_f32 = x.to_dtype(candle::DType::F32)?;
        let x_min = x_f32.flatten_all()?.min(0)?.to_vec0::<f32>()?;
        let x_max = x_f32.flatten_all()?.max(0)?.to_vec0::<f32>()?;
        eprintln!("   [DEBUG] After patch_embed: min={:.3}, max={:.3}", x_min, x_max);

        // Compute grid dimensions from input shape
        // Input is [batch, seq_len, hidden], where seq_len = temporal * height * width
        let (batch, seq_len, _hidden) = x.dims3()?;

        // For images: temporal=1, height=width=sqrt(seq_len)
        let temporal = 1;
        let spatial_size = (seq_len as f64).sqrt() as usize;
        let height = spatial_size;
        let width = spatial_size;

        eprintln!("   [Vision Forward] Grid: t={}, h={}, w={}, seq_len={}", temporal, height, width, seq_len);

        // Generate 2D rotary embeddings based on grid structure (with spatial merging)
        let (rope_cos, rope_sin) = self.rotary_emb.forward_3d(temporal, height, width, self.config.spatial_merge_size)?;

        // Transformer blocks with 3D RoPE
        for (i, block) in self.blocks.iter().enumerate() {
            x = block.forward(&x, &rope_cos, &rope_sin)?;

            // DEBUG: Check values after key blocks
            if i == 0 || i == 1 || i == 5 || i == 15 || i == 31 {
                let x_f32 = x.to_dtype(candle::DType::F32)?;
                let x_min = x_f32.flatten_all()?.min(0)?.to_vec0::<f32>()?;
                let x_max = x_f32.flatten_all()?.max(0)?.to_vec0::<f32>()?;
                eprintln!("   [DEBUG] After block {}/32: min={:.3}, max={:.3}", i, x_min, x_max);
            }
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

        // Generate 2D rotary embeddings based on grid structure (with spatial merging)
        let (rope_cos, rope_sin) = self.rotary_emb.forward_3d(temporal, height, width, self.config.spatial_merge_size)?;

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

        // DEBUG: Check patch embedding output
        let x_f32 = x.to_dtype(candle::DType::F32)?;
        let x_min = x_f32.flatten_all()?.min(0)?.to_vec0::<f32>()?;
        let x_max = x_f32.flatten_all()?.max(0)?.to_vec0::<f32>()?;
        eprintln!("   [DEBUG] After patch_embed (preprocessed): min={:.3}, max={:.3}", x_min, x_max);

        let (temporal, height, width) = grid_thw;

        // Generate 2D rotary embeddings based on provided grid structure (with spatial merging)
        let (rope_cos, rope_sin) = self.rotary_emb.forward_3d(temporal, height, width, self.config.spatial_merge_size)?;

        // Transformer blocks with 3D RoPE
        for (i, block) in self.blocks.iter().enumerate() {
            if i == 31 {
                x = block.forward_debug(&x, &rope_cos, &rope_sin, i)?;
            } else {
                x = block.forward(&x, &rope_cos, &rope_sin)?;
            }

            // DEBUG: Check values after blocks, especially late ones
            if i == 0 || i == 1 || i == 5 || i == 15 || i >= 20 {
                let x_f32 = x.to_dtype(candle::DType::F32)?;
                let x_min = x_f32.flatten_all()?.min(0)?.to_vec0::<f32>()?;
                let x_max = x_f32.flatten_all()?.max(0)?.to_vec0::<f32>()?;
                eprintln!("   [DEBUG] After block {}/32: min={:.3}, max={:.3}", i, x_min, x_max);
            }
        }

        // NOTE: Block 31 produces extreme values (min~-1259, max~23) but this is EXPECTED!
        // PyTorch also produces similar extreme values (min~-950, max~71)
        // The vision projector's LayerNorm normalizes these back to reasonable range
        // So we should NOT clip or modify these values

        Ok(x)
    }

    /// Get reference to patch embedding for debugging
    pub fn patch_embed_ref(&self) -> &PatchEmbed {
        &self.patch_embed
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
