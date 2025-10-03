//! DINOv3 Vision Transformer implementation
//!
//! Based on: "Scaling Up Visual Foundation Models with Improved Efficiency"
//! Paper: https://arxiv.org/abs/2508.10104
//!
//! Key differences from DINOv2:
//! - RoPE (Rotary Position Embeddings) instead of learned embeddings
//! - SwiGLU activation for large models
//! - 4 register tokens by default
//! - Gram anchoring (training only, not needed for inference)

use candle::{IndexOp, Result, Tensor, D};
use candle_nn::{layer_norm, LayerNorm, Linear, Module, VarBuilder};

fn linear(vb: VarBuilder, in_dim: usize, out_dim: usize, bias: bool) -> Result<Linear> {
    if bias {
        candle_nn::linear(in_dim, out_dim, vb)
    } else {
        candle_nn::linear_no_bias(in_dim, out_dim, vb)
    }
}

/// Configuration for DINOv3 models
#[derive(Debug, Clone)]
pub struct Config {
    pub image_size: usize,
    pub patch_size: usize,
    pub embed_dim: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub mlp_ratio: usize,
    pub use_swiglu: bool,
    pub use_rope: bool,
    pub num_register_tokens: usize,
    pub rope_theta: f32,
    pub num_classes: usize,
    pub layer_scale_init: Option<f64>,
}

impl Config {
    /// DINOv3 ViT-Small (21M parameters) - patch_size=16
    pub fn vit_small() -> Self {
        Self {
            image_size: 518,
            patch_size: 16,
            embed_dim: 384,
            depth: 12,
            num_heads: 6,
            mlp_ratio: 4,
            use_swiglu: false,
            use_rope: true,
            num_register_tokens: 4,
            rope_theta: 10000.0,
            num_classes: 1000,
            layer_scale_init: Some(1e-5),
        }
    }

    /// DINOv3 ViT-Small with patch_size=14
    pub fn vit_small_patch14() -> Self {
        Self {
            patch_size: 14,
            ..Self::vit_small()
        }
    }

    /// DINOv3 ViT-Small+ (29M parameters) - with SwiGLU
    pub fn vit_small_plus() -> Self {
        Self {
            use_swiglu: true,
            ..Self::vit_small()
        }
    }

    /// DINOv3 ViT-Base (86M parameters)
    pub fn vit_base() -> Self {
        Self {
            embed_dim: 768,
            depth: 12,
            num_heads: 12,
            use_swiglu: false,
            ..Self::vit_small()
        }
    }

    /// DINOv3 ViT-Large (300M parameters)
    pub fn vit_large() -> Self {
        Self {
            embed_dim: 1024,
            depth: 24,
            num_heads: 16,
            use_swiglu: false,
            ..Self::vit_small()
        }
    }

    /// DINOv3 ViT-Huge+ (840M parameters) - with SwiGLU
    pub fn vit_huge_plus() -> Self {
        Self {
            embed_dim: 1280,
            depth: 32,
            num_heads: 16,
            use_swiglu: true,
            ..Self::vit_small()
        }
    }

    /// DINOv3 ViT-Giant (1B parameters)
    pub fn vit_giant() -> Self {
        Self {
            embed_dim: 1536,
            depth: 40,
            num_heads: 24,
            use_swiglu: false,
            ..Self::vit_small()
        }
    }

    /// DINOv3 ViT-7B (6716M parameters) - with SwiGLU
    pub fn vit_giant_7b() -> Self {
        Self {
            embed_dim: 4096,
            depth: 40,
            num_heads: 32,
            use_swiglu: true,
            ..Self::vit_small()
        }
    }
}

/// Rotary Position Embeddings for DINOv3
#[derive(Debug)]
pub struct RotaryPositionEmbedding {
    dim: usize,
    theta: f32,
}

impl RotaryPositionEmbedding {
    pub fn new(dim: usize, theta: f32) -> Self {
        Self { dim, theta }
    }

    /// Generate frequency bands for RoPE
    fn get_freqs(&self, seq_len: usize, device: &candle::Device) -> Result<Tensor> {
        let dim = self.dim;
        let theta = self.theta;

        // freq = 1.0 / (theta^(2i/dim)) for i in [0, dim/2)
        let inv_freq: Vec<f32> = (0..dim/2)
            .map(|i| 1.0 / theta.powf(2.0 * i as f32 / dim as f32))
            .collect();
        let inv_freq = Tensor::from_vec(inv_freq, (dim/2,), device)?;

        // positions [0, 1, 2, ..., seq_len-1]
        let positions: Vec<f32> = (0..seq_len).map(|i| i as f32).collect();
        let positions = Tensor::from_vec(positions, (seq_len,), device)?;

        // outer product: (seq_len, dim/2)
        positions.unsqueeze(1)?.broadcast_mul(&inv_freq.unsqueeze(0)?)
    }

    /// Apply rotation to tensor using RoPE
    fn apply_rotary_emb(&self, x: &Tensor, freqs_cos: &Tensor, freqs_sin: &Tensor) -> Result<Tensor> {
        let (b, num_heads, seq_len, head_dim) = x.dims4()?;

        // Split x into first half and second half
        let x1 = x.narrow(D::Minus1, 0, head_dim / 2)?;
        let x2 = x.narrow(D::Minus1, head_dim / 2, head_dim / 2)?;

        // Expand freqs to match shape (1, 1, seq_len, head_dim/2) -> (b, num_heads, seq_len, head_dim/2)
        let freqs_cos = freqs_cos.unsqueeze(0)?.unsqueeze(0)?;
        let freqs_sin = freqs_sin.unsqueeze(0)?.unsqueeze(0)?;

        // RoPE formula: [x1*cos - x2*sin, x1*sin + x2*cos]
        let x1_rotated = (x1.broadcast_mul(&freqs_cos)? - x2.broadcast_mul(&freqs_sin)?)?;
        let x2_rotated = (x1.broadcast_mul(&freqs_sin)? + x2.broadcast_mul(&freqs_cos)?)?;

        Tensor::cat(&[x1_rotated, x2_rotated], D::Minus1)
    }

    /// Apply rotary embeddings to queries and keys
    pub fn forward(&self, q: &Tensor, k: &Tensor) -> Result<(Tensor, Tensor)> {
        let seq_len = q.dim(2)?;
        let device = q.device();

        // Get frequencies: (seq_len, dim/2)
        let freqs = self.get_freqs(seq_len, device)?;
        let freqs_cos = freqs.cos()?;
        let freqs_sin = freqs.sin()?;

        let q_rotated = self.apply_rotary_emb(q, &freqs_cos, &freqs_sin)?;
        let k_rotated = self.apply_rotary_emb(k, &freqs_cos, &freqs_sin)?;

        Ok((q_rotated, k_rotated))
    }
}

/// SwiGLU Feed-Forward Network
/// Used in DINOv3 large models (S+, H+, 7B)
#[derive(Debug)]
pub struct SwiGLUFFN {
    w1: Linear,
    w2: Linear,
    w3: Linear,
}

impl SwiGLUFFN {
    pub fn new(embed_dim: usize, mlp_ratio: usize, vb: VarBuilder) -> Result<Self> {
        let hidden_dim = embed_dim * mlp_ratio;
        Ok(Self {
            w1: linear(vb.pp("w1"), embed_dim, hidden_dim, true)?,
            w2: linear(vb.pp("w2"), embed_dim, hidden_dim, true)?,
            w3: linear(vb.pp("w3"), hidden_dim, embed_dim, true)?,
        })
    }
}

impl Module for SwiGLUFFN {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        // SwiGLU(x) = (Swish(W1·x) ⊙ W2·x) · W3
        // where Swish(x) = x · sigmoid(x)
        let gate = self.w1.forward(xs)?;
        let gate = gate.broadcast_mul(&candle_nn::ops::sigmoid(&gate)?)?; // Swish

        let up = self.w2.forward(xs)?;
        let gated = gate.broadcast_mul(&up)?;

        self.w3.forward(&gated)
    }
}

/// Standard MLP used in smaller DINOv3 models
#[derive(Debug)]
pub struct Mlp {
    fc1: Linear,
    fc2: Linear,
}

impl Mlp {
    fn new(vb: VarBuilder, in_features: usize, hidden_features: usize, bias: bool) -> Result<Self> {
        let out_features = in_features;
        let fc1 = linear(vb.pp("fc1"), in_features, hidden_features, bias)?;
        let fc2 = linear(vb.pp("fc2"), hidden_features, out_features, bias)?;
        Ok(Self { fc1, fc2 })
    }
}

impl Module for Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self.fc1.forward(xs)?.gelu()?;
        self.fc2.forward(&xs)
    }
}

/// FFN enum: either standard MLP or SwiGLU
#[derive(Debug)]
pub enum FFN {
    StandardMlp(Mlp),
    SwiGLU(SwiGLUFFN),
}

impl Module for FFN {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            FFN::StandardMlp(mlp) => mlp.forward(xs),
            FFN::SwiGLU(swiglu) => swiglu.forward(xs),
        }
    }
}

/// Attention module with optional RoPE
#[derive(Debug)]
pub struct Attention {
    qkv: Linear,
    proj: Linear,
    num_heads: usize,
    scale: f64,
    rope: Option<RotaryPositionEmbedding>,
}

impl Attention {
    fn new(
        vb: VarBuilder,
        dim: usize,
        num_heads: usize,
        qkv_bias: bool,
        proj_bias: bool,
        use_rope: bool,
        rope_theta: f32,
    ) -> Result<Self> {
        let qkv = linear(vb.pp("qkv"), dim, dim * 3, qkv_bias)?;
        let proj = linear(vb.pp("proj"), dim, dim, proj_bias)?;
        let scale = 1. / ((dim / num_heads) as f64).sqrt();
        let rope = if use_rope {
            Some(RotaryPositionEmbedding::new(dim / num_heads, rope_theta))
        } else {
            None
        };
        Ok(Self {
            qkv,
            proj,
            num_heads,
            scale,
            rope,
        })
    }
}

impl Module for Attention {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, n, c) = xs.dims3()?;
        let qkv = self
            .qkv
            .forward(xs)?
            .reshape((b, n, 3, self.num_heads, c / self.num_heads))?
            .transpose(1, 2)? // 02134
            .transpose(0, 1)? // 20134
            .transpose(2, 3)?; // 20314

        let mut q = (qkv.i(0)? * self.scale)?;
        let mut k = qkv.i(1)?.contiguous()?;
        let v = qkv.i(2)?.contiguous()?;

        // Apply RoPE to Q and K if enabled
        if let Some(ref rope) = self.rope {
            // Reshape to (b, num_heads, seq_len, head_dim) for RoPE
            let (q_rot, k_rot) = rope.forward(&q, &k)?;
            q = q_rot;
            k = k_rot;
        }

        let attn = candle_nn::ops::softmax(&q.matmul(&k.t()?)?, D::Minus1)?;
        let attn = attn.matmul(&v)?.transpose(1, 2)?.reshape((b, n, c))?;
        self.proj.forward(&attn)
    }
}

#[derive(Debug)]
pub struct LayerScale {
    gamma: Tensor,
}

impl LayerScale {
    fn new(vb: VarBuilder, dim: usize) -> Result<Self> {
        let gamma = vb.get(dim, "gamma")?;
        Ok(Self { gamma })
    }
}

impl Module for LayerScale {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        xs.broadcast_mul(&self.gamma)
    }
}

/// Transformer block with optional SwiGLU
#[derive(Debug)]
pub struct Block {
    norm1: LayerNorm,
    attn: Attention,
    ls1: LayerScale,
    norm2: LayerNorm,
    ffn: FFN,
    ls2: LayerScale,
}

impl Block {
    fn new(
        vb: VarBuilder,
        dim: usize,
        num_heads: usize,
        use_swiglu: bool,
        use_rope: bool,
        rope_theta: f32,
        mlp_ratio: usize,
    ) -> Result<Self> {
        let norm1 = layer_norm(dim, 1e-5, vb.pp("norm1"))?;
        let attn = Attention::new(vb.pp("attn"), dim, num_heads, true, true, use_rope, rope_theta)?;
        let ls1 = LayerScale::new(vb.pp("ls1"), dim)?;
        let norm2 = layer_norm(dim, 1e-5, vb.pp("norm2"))?;

        let ffn = if use_swiglu {
            FFN::SwiGLU(SwiGLUFFN::new(dim, mlp_ratio, vb.pp("mlp"))?)
        } else {
            FFN::StandardMlp(Mlp::new(vb.pp("mlp"), dim, dim * mlp_ratio, true)?)
        };

        let ls2 = LayerScale::new(vb.pp("ls2"), dim)?;
        Ok(Self {
            norm1,
            attn,
            ls1,
            norm2,
            ffn,
            ls2,
        })
    }
}

impl Module for Block {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let residual = xs;
        let xs = self
            .ls1
            .forward(&self.attn.forward(&self.norm1.forward(xs)?)?)?;
        let xs = (xs + residual)?;
        let residual = &xs;
        let xs = self
            .ls2
            .forward(&self.ffn.forward(&self.norm2.forward(&xs)?)?)?;
        xs + residual
    }
}

#[derive(Debug)]
pub struct PatchEmbed {
    proj: candle_nn::Conv2d,
    patch_size: (usize, usize),
    num_patches: usize,
}

impl PatchEmbed {
    fn new(
        vb: VarBuilder,
        img_size: usize,
        patch_size: usize,
        in_chans: usize,
        embed_dim: usize,
    ) -> Result<Self> {
        let config = candle_nn::Conv2dConfig {
            stride: patch_size,
            ..Default::default()
        };
        let proj = candle_nn::conv2d(in_chans, embed_dim, patch_size, config, vb.pp("proj"))?;
        let num_patches = (img_size / patch_size) * (img_size / patch_size);
        Ok(Self {
            proj,
            patch_size: (patch_size, patch_size),
            num_patches,
        })
    }
}

impl Module for PatchEmbed {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (_b, _c, h, w) = xs.dims4()?;
        let (patch_h, patch_w) = self.patch_size;
        if (h % patch_h) != 0 {
            candle::bail!("image height {h} is not a multiple of patch height {patch_h}")
        }
        if (w % patch_w) != 0 {
            candle::bail!("image width {w} is not a multiple of patch width {patch_w}")
        }
        let xs = self.proj.forward(xs)?;
        let (b, c, h, w) = xs.dims4()?;
        // flatten embeddings.
        xs.reshape((b, c, h * w))?.transpose(1, 2)
    }
}

/// DINOv3 Vision Transformer
#[derive(Debug)]
pub struct DinoV3VisionTransformer {
    patch_embed: PatchEmbed,
    cls_token: Tensor,
    register_tokens: Option<Tensor>,
    num_register_tokens: usize,
    blocks: Vec<Block>,
    norm: LayerNorm,
    head: Option<Linear>,
    config: Config,
}

impl DinoV3VisionTransformer {
    pub fn new(config: Config, vb: VarBuilder) -> Result<Self> {
        let patch_embed = PatchEmbed::new(
            vb.pp("patch_embed"),
            config.image_size,
            config.patch_size,
            3,
            config.embed_dim,
        )?;

        let cls_token = vb.get((1, 1, config.embed_dim), "cls_token")?;

        // Initialize register tokens if needed
        let register_tokens = if config.num_register_tokens > 0 {
            Some(vb.get(
                (1, config.num_register_tokens, config.embed_dim),
                "register_tokens",
            )?)
        } else {
            None
        };

        // Head is optional (pre-training models don't have it)
        let head = match vb.get((config.num_classes, config.embed_dim * 2), "head.weight") {
            Ok(_) => Some(linear(vb.pp("head"), config.embed_dim * 2, config.num_classes, true)?),
            Err(_) => None,
        };
        let norm = layer_norm(config.embed_dim, 1e-5, vb.pp("norm"))?;

        let vb_b = vb.pp("blocks");
        let blocks = (0..config.depth)
            .map(|i| {
                Block::new(
                    vb_b.pp(i.to_string()),
                    config.embed_dim,
                    config.num_heads,
                    config.use_swiglu,
                    config.use_rope,
                    config.rope_theta,
                    config.mlp_ratio,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            patch_embed,
            cls_token,
            register_tokens,
            num_register_tokens: config.num_register_tokens,
            blocks,
            norm,
            head,
            config: config.clone(),
        })
    }

    fn prepare_tokens(&self, xs: &Tensor) -> Result<Tensor> {
        let batch_size = xs.dim(0)?;

        // 1. Patch embedding
        let mut xs = self.patch_embed.forward(xs)?;

        // 2. Prepend CLS token
        let cls_token = self.cls_token.broadcast_as((batch_size, 1, self.config.embed_dim))?;
        xs = Tensor::cat(&[&cls_token, &xs], 1)?;

        // 3. Add register tokens if present (after CLS, before patches)
        if let Some(ref register_tokens) = self.register_tokens {
            let register_tokens = register_tokens.broadcast_as((batch_size, self.num_register_tokens, self.config.embed_dim))?;
            // Split: CLS token (first) and patch tokens (rest)
            let cls = xs.narrow(1, 0, 1)?;
            let patches = xs.narrow(1, 1, xs.dim(1)? - 1)?;
            xs = Tensor::cat(&[&cls, &register_tokens, &patches], 1)?;
        }

        Ok(xs)
    }

    pub fn get_intermediate_layers(
        &self,
        xs: &Tensor,
        blocks_to_take: &[usize],
        reshape: bool,
        return_class_token: bool,
        norm: bool,
    ) -> Result<Tensor> {
        let mut xs = self.prepare_tokens(xs)?;
        let mut outputs = Vec::new();

        for (i, blk) in self.blocks.iter().enumerate() {
            xs = blk.forward(&xs)?;
            if blocks_to_take.contains(&i) {
                outputs.push(xs.clone());
            }
        }

        if outputs.len() != blocks_to_take.len() {
            candle::bail!(
                "only {} / {} blocks found",
                outputs.len(),
                blocks_to_take.len()
            );
        }

        let outputs = if norm {
            outputs
                .iter()
                .map(|out| self.norm.forward(out))
                .collect::<Result<Vec<_>>>()?
        } else {
            outputs
        };

        // Skip CLS and register tokens to get patch tokens
        let num_prefix_tokens = 1 + self.num_register_tokens;
        let class_tokens = outputs
            .iter()
            .map(|out| out.i((.., 0)))
            .collect::<Result<Vec<_>>>()?;
        let outputs = outputs
            .iter()
            .map(|out| out.i((.., num_prefix_tokens..)))
            .collect::<Result<Vec<_>>>()?;

        let outputs = if reshape {
            let (b, _c, w, h) = xs.dims4()?;
            let patch_size = self.patch_embed.patch_size.0;
            let num_channels = outputs[0].elem_count() / (b * (w / patch_size) * (h / patch_size));
            outputs
                .iter()
                .map(|out| {
                    out.reshape((b, w / patch_size, h / patch_size, num_channels))?
                        .transpose(2, 3)?
                        .transpose(1, 2)
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            outputs
        };

        let outputs = if return_class_token {
            outputs
                .iter()
                .zip(class_tokens.iter())
                .map(|(out, class_token)| Tensor::cat(&[out, class_token], D::Minus1))
                .collect::<Result<Vec<_>>>()?
        } else {
            outputs
        };

        Tensor::stack(&outputs[..], 0)
    }

    /// Extract features without classification head (for pre-training models)
    pub fn forward_features(&self, xs: &Tensor) -> Result<Tensor> {
        let mut xs = self.prepare_tokens(xs)?;

        for blk in self.blocks.iter() {
            xs = blk.forward(&xs)?
        }

        let xs = self.norm.forward(&xs)?;

        // Extract CLS token (skip register tokens)
        xs.i((.., 0))
    }
}

impl Module for DinoV3VisionTransformer {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let mut xs = self.prepare_tokens(xs)?;

        for blk in self.blocks.iter() {
            xs = blk.forward(&xs)?
        }

        let xs = self.norm.forward(&xs)?;

        // Extract CLS token and average of patch tokens (skip register tokens)
        let xs_norm_clstoken = xs.i((.., 0))?;

        // If head exists, use it for classification, otherwise return features
        match &self.head {
            Some(head) => {
                let num_prefix_tokens = 1 + self.num_register_tokens;
                let xs_norm_patchtokens = xs.i((.., num_prefix_tokens..))?.mean(1)?;
                let xs = Tensor::cat(&[&xs_norm_clstoken, &xs_norm_patchtokens], D::Minus1)?;
                head.forward(&xs)
            }
            None => Ok(xs_norm_clstoken), // Return CLS token features
        }
    }
}

// Convenience functions for creating models
pub fn vit_small(vb: VarBuilder) -> Result<DinoV3VisionTransformer> {
    DinoV3VisionTransformer::new(Config::vit_small(), vb)
}

pub fn vit_small_plus(vb: VarBuilder) -> Result<DinoV3VisionTransformer> {
    DinoV3VisionTransformer::new(Config::vit_small_plus(), vb)
}

pub fn vit_base(vb: VarBuilder) -> Result<DinoV3VisionTransformer> {
    DinoV3VisionTransformer::new(Config::vit_base(), vb)
}

pub fn vit_large(vb: VarBuilder) -> Result<DinoV3VisionTransformer> {
    DinoV3VisionTransformer::new(Config::vit_large(), vb)
}

pub fn vit_huge_plus(vb: VarBuilder) -> Result<DinoV3VisionTransformer> {
    DinoV3VisionTransformer::new(Config::vit_huge_plus(), vb)
}

pub fn vit_giant(vb: VarBuilder) -> Result<DinoV3VisionTransformer> {
    DinoV3VisionTransformer::new(Config::vit_giant(), vb)
}

pub fn vit_giant_7b(vb: VarBuilder) -> Result<DinoV3VisionTransformer> {
    DinoV3VisionTransformer::new(Config::vit_giant_7b(), vb)
}
