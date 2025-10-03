# DINOv3: Scaling Up Visual Foundation Models

This example demonstrates how to use DINOv3 vision transformer models for image classification using Candle.

## About DINOv3

DINOv3 is Meta AI's improved vision foundation model with the following key features:

- **RoPE (Rotary Position Embeddings)**: Enables variable resolution inference (256×256 to 4096×4096)
- **SwiGLU Activation**: Used in larger models for better performance
- **Register Tokens**: 4 learnable tokens for global context
- **Scalability**: Models from 21M to 6.7B parameters

### Architecture Differences from DINOv2

| Feature | DINOv2 | DINOv3 |
|---------|--------|--------|
| Position Embeddings | Learnable (fixed) | RoPE (rotary) |
| FFN Activation | GELU + standard MLP | SwiGLU (for large models) |
| Register Tokens | Optional | 4 tokens (standard) |
| Model Sizes | S, B, L, g | S, S+, B, L, H+, 7B |

## Available Model Variants

| Model | Parameters | Embed Dim | Depth | Heads | FFN Type | Use Case |
|-------|------------|-----------|-------|-------|----------|----------|
| **ViT-Small** | 21M | 384 | 12 | 6 | MLP | Fast inference |
| **ViT-Small+** | 29M | 384 | 12 | 6 | SwiGLU | Better accuracy |
| **ViT-Base** | 86M | 768 | 12 | 12 | MLP | General purpose |
| **ViT-Large** | 300M | 1024 | 24 | 16 | MLP | High accuracy |
| **ViT-Huge+** | 840M | 1280 | 32 | 16 | SwiGLU | Research |
| **ViT-7B** | 6716M | 4096 | 40 | 32 | SwiGLU | Maximum performance |

## Usage

### Basic Image Classification

```bash
cargo run --example dinov3 --release -- \
    --image path/to/image.jpg \
    --variant base
```

### Using Different Model Variants

```bash
# Small model (fastest)
cargo run --example dinov3 --release -- \
    --image bike.jpg \
    --variant small

# Base model (recommended)
cargo run --example dinov3 --release -- \
    --image bike.jpg \
    --variant base

# Large model (highest accuracy)
cargo run --example dinov3 --release -- \
    --image bike.jpg \
    --variant large
```

### Using Custom Model Weights

```bash
cargo run --example dinov3 --release -- \
    --image bike.jpg \
    --model /path/to/dinov3_vitb14.safetensors \
    --variant base
```

### CPU Mode

```bash
cargo run --example dinov3 --release -- \
    --image bike.jpg \
    --variant base \
    --cpu
```

## Command-Line Arguments

- `--image <PATH>`: Path to input image (required)
- `--variant <VARIANT>`: Model variant [default: base]
  - Options: `small`, `small-plus`, `base`, `large`, `huge-plus`, `giant-7b`
- `--model <PATH>`: Path to custom model weights (optional)
- `--cpu`: Run on CPU instead of GPU

## Example Output

```
loaded image Tensor[dims 3, 518, 518; f32]
DINOv3 base model built

Top 5 predictions:
mountain bike           : 43.67%
tandem bicycle          : 33.20%
crash helmet            : 13.23%
unicycle                : 2.44%
maillot                 : 2.42%
```

## Downloading Pre-trained Weights

⚠️ **DINOv3 models are gated on HuggingFace**. You must:

1. **Accept the license** at one of these model pages:
   - https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m (base model)
   - https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m (small model)
   - https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m (large model)
   - https://huggingface.co/facebook/dinov3-vitg16-pretrain-lvd1689m (giant model)

2. **Login with HuggingFace CLI**:
   ```bash
   pip install huggingface_hub
   huggingface-cli login
   ```

3. **Download using the helper script**:
   ```bash
   python download_model.py --variant base --output dinov3_vitb16.safetensors
   ```

   Or manually with Python:
   ```python
   from huggingface_hub import hf_hub_download

   path = hf_hub_download(
       repo_id='facebook/dinov3-vitb16-pretrain-lvd1689m',
       filename='model.safetensors'
   )
   print(f"Downloaded to: {path}")
   ```

## Implementation Features

### RoPE (Rotary Position Embeddings)

```rust
let rope = RotaryPositionEmbedding::new(head_dim, theta: 10000.0);
let (q_rotated, k_rotated) = rope.forward(&q, &k)?;
```

- Enables variable resolution without retraining
- Applied only to queries and keys (not values)
- Frequency base θ = 10,000

### SwiGLU Activation

```rust
// SwiGLU(x) = (Swish(W1·x) ⊙ W2·x) · W3
let gate = gate.broadcast_mul(&sigmoid(&gate)?)?; // Swish
let gated = gate.broadcast_mul(&up)?;
```

- Used in models with `+` suffix (Small+, Huge+, 7B)
- Better performance than standard GELU MLP
- More parameters but improved accuracy

### Register Tokens

```rust
// Sequence: [CLS] [REG×4] [PATCHES]
let xs = Tensor::cat(&[&cls, &register_tokens, &patches], 1)?;
```

- 4 learnable tokens for global context
- Positioned after CLS, before patch tokens
- Standard in all DINOv3 models

## Performance Considerations

- **ViT-Small**: Best for real-time applications (~21M params)
- **ViT-Base**: Recommended for general use (~86M params)
- **ViT-Large**: High accuracy applications (~300M params)
- **ViT-Huge+ / 7B**: Research and maximum performance

## References

- **Paper**: [Scaling Up Visual Foundation Models](https://arxiv.org/abs/2508.10104)
- **GitHub**: https://github.com/facebookresearch/dinov3
- **HuggingFace**: https://huggingface.co/collections/facebook/dinov3
- **DINOv2 (predecessor)**: https://github.com/facebookresearch/dinov2

## Comparison with DINOv2

DINOv3 improvements over DINOv2:

1. **Variable Resolution**: RoPE enables inference at any resolution
2. **Better Scaling**: Efficient training up to 6.7B parameters
3. **Improved Features**: SwiGLU activation in larger models
4. **Global Context**: Standard register tokens across all variants
5. **Training Stability**: Gram anchoring prevents feature degradation

## License

DINOv3 models are released under Apache 2.0 license by Meta AI Research.
