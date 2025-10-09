# Testing POINTS-Reader with Real Weights

This guide explains how to obtain and test POINTS-Reader with real model weights.

## Prerequisites

```bash
# Install Python dependencies
pip install torch transformers safetensors huggingface-hub
```

## Option 1: Download from HuggingFace (Recommended)

### Step 1: Check Model Availability

First, check if POINTS-Reader is available on HuggingFace:

```bash
# Search for POINTS-Reader
# Likely locations:
# - https://huggingface.co/Tencent/POINTS-Reader
# - https://huggingface.co/opendatalab/POINTS-Reader
```

**Note**: As of October 2025, POINTS-Reader may not be publicly available on HuggingFace. If not found, see Option 2.

### Step 2: Download and Convert (if available)

```bash
cd /Users/alessandroaresta/ML_TESTS/candle/candle-examples/examples/points_reader

# Download and convert in one step
python convert_points_weights.py \
    --hf-model Tencent/POINTS-Reader \
    --output points_reader.safetensors
```

This will:
1. Download ~14.6GB of weights
2. Convert PyTorch format to SafeTensors
3. Remap layer names for Candle
4. Save to `points_reader.safetensors`

## Option 2: Manual Download from GitHub

### Step 1: Clone POINTS Repository

```bash
# Clone the official repo
git clone https://github.com/TencentYoutuResearch/POINTS.git
cd POINTS
```

### Step 2: Download Model Weights

Follow the instructions in the POINTS repository to download weights:

```bash
# Typically involves:
# 1. Requesting access (if gated)
# 2. Using wget/curl to download
# 3. Extracting archives

# Example (actual commands may differ):
wget https://example.com/points_reader_weights.tar.gz
tar -xzf points_reader_weights.tar.gz
```

### Step 3: Convert to Candle Format

```bash
cd /Users/alessandroaresta/ML_TESTS/candle/candle-examples/examples/points_reader

python convert_points_weights.py \
    --input /path/to/POINTS/checkpoints/pytorch_model.bin \
    --output points_reader.safetensors
```

**Expected output**:
```
Loading weights from pytorch_model.bin...
Found 487 tensors
Remapping NaViT vision encoder weights...
Remapping vision-language fusion weights...
Remapping Qwen2.5 language model weights...
Remapped to 487 tensors
Total parameters: 3,650,000,000 (3.65B)

Parameter breakdown:
  Vision encoder (NaViT):  600,000,000 (600.0M)
  Fusion adapter:            5,000,000 (5.0M)
  Language model (Qwen2.5): 3,045,000,000 (3.05B)

Saving to points_reader.safetensors...
✓ Saved 14400.0 MB
✓ Conversion complete!
```

## Option 3: Use Individual Components

If POINTS-Reader weights are not available, you can test components separately:

### Test NaViT with Pre-trained ViT Weights

```python
# Download a standard ViT model and adapt it
from transformers import ViTModel
import torch
from safetensors.torch import save_file

# Load pre-trained ViT
vit = ViTModel.from_pretrained("google/vit-base-patch16-224")

# Adapt weights to NaViT format (approximate)
navit_weights = {
    "cls_token": vit.embeddings.cls_token,
    "patch_embed.proj.weight": vit.embeddings.patch_embeddings.projection.weight,
    "patch_embed.proj.bias": vit.embeddings.patch_embeddings.projection.bias,
    # ... etc
}

save_file(navit_weights, "navit_base.safetensors")
```

### Test with Qwen2.5 Weights Only

```bash
# Download Qwen2.5-3B separately
huggingface-cli download Qwen/Qwen2.5-3B-Instruct --local-dir qwen2.5-3b
```

## Running Tests

### Test 1: Vision Encoding Only

```bash
cd /Users/alessandroaresta/ML_TESTS/candle

# Build example
cargo build --example points_reader --release

# Run with test image
cargo run --example points_reader --release -- \
    --model examples/points_reader/points_reader.safetensors \
    --image /path/to/document.png \
    --mode general
```

**Expected output**:
```
Loading image: document.png
Image loaded: [1, 3, 224, 224]
Loading POINTS-Reader model...
✓ POINTS-Reader model loaded

Extracting visual features...
✓ Vision features extracted: [1, 197, 1536]

Extraction mode: general
Prompt: Please extract all the text from the image...

Vision encoder output shape: [1, 197, 1536]
Ready for language model generation!

📊 Vision Features Statistics:
  - Number of tokens: 197
  - Hidden dimension: 1536
  - Mean activation: 0.0234
  - Std deviation: 0.8765
```

### Test 2: Unit Tests with Real Weights

Create a test that loads real weights:

```rust
#[test]
#[ignore] // Ignore by default (requires large download)
fn test_points_reader_real_weights() -> Result<()> {
    use candle::{Device, DType};
    use candle_nn::VarBuilder;

    let device = Device::cuda_if_available(0)?;
    let model_path = "points_reader.safetensors";

    // Load real weights
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(
            &[model_path],
            DType::F32,
            &device
        )?
    };

    let model = points_reader(vb)?;

    // Test with real image
    let image = load_image("test_document.png")?;
    let vision_features = model.encode_image(&image)?;

    // Verify reasonable output
    assert_eq!(vision_features.dims(), &[1, 197, 1536]);

    // Check feature statistics
    let mean = vision_features.mean_all()?.to_scalar::<f32>()?;
    assert!(mean.abs() < 1.0, "Mean should be reasonable");

    Ok(())
}
```

Run with:
```bash
cargo test --release test_points_reader_real_weights -- --ignored --nocapture
```

### Test 3: Compare with PyTorch Reference

```python
# test_pytorch_parity.py
import torch
from transformers import AutoModel
from safetensors import safe_open
import numpy as np

# Load PyTorch model
pytorch_model = AutoModel.from_pretrained("Tencent/POINTS-Reader")
pytorch_model.eval()

# Load test image
from PIL import Image
image = Image.open("test_document.png")
# ... preprocess image

# Get PyTorch output
with torch.no_grad():
    pytorch_output = pytorch_model.encode_image(image)

# Load Candle output (from running the Rust example)
candle_output = np.load("candle_vision_features.npy")

# Compare
diff = np.abs(pytorch_output.numpy() - candle_output)
max_diff = diff.max()
mean_diff = diff.mean()

print(f"Max difference: {max_diff}")
print(f"Mean difference: {mean_diff}")

# Should be very close (< 1e-4 for FP32)
assert max_diff < 1e-4, f"Outputs differ too much: {max_diff}"
print("✓ Candle matches PyTorch!")
```

## Validation Checklist

Once you have real weights, verify:

- [ ] Model loads without errors
- [ ] Vision encoding produces reasonable features
- [ ] Feature statistics are in expected range (mean ~0, std ~1)
- [ ] Output shape matches expected dimensions
- [ ] (If available) Output matches PyTorch reference
- [ ] Performance is acceptable (< 1s on GPU)
- [ ] Works with different image sizes (variable resolution)

## Troubleshooting

### Error: "cannot find tensor X"

**Problem**: Weight names don't match expected format

**Solution**: Update the conversion script to handle the specific weight naming:
```python
# In convert_points_weights.py, add custom remapping
if "actual_name" in key:
    new_key = key.replace("actual_name", "expected_name")
```

### Error: "shape mismatch"

**Problem**: Model architecture doesn't match weights

**Solution**: Check the model configuration:
```bash
# Inspect the weights to see actual shapes
python -c "
from safetensors import safe_open
with safe_open('points_reader.safetensors', framework='pt') as f:
    for key in f.keys():
        print(f'{key}: {f.get_tensor(key).shape}')
"
```

### Error: "out of memory"

**Problem**: Model is too large for available VRAM

**Solutions**:
1. Use CPU (slower but works):
   ```bash
   cargo run --example points_reader --release -- --cpu --model ...
   ```

2. Use smaller model variant (if available)

3. Implement model quantization (INT8/INT4)

### Features look wrong (all zeros, all same value, etc.)

**Problem**: Weights not loaded correctly

**Solution**: Verify conversion worked:
```python
from safetensors import safe_open
import torch

with safe_open('points_reader.safetensors', framework='pt') as f:
    # Check a few key tensors
    cls_token = f.get_tensor('vision_encoder.cls_token')
    print(f"CLS token stats: mean={cls_token.mean()}, std={cls_token.std()}")

    # Should have non-zero mean/std
    assert cls_token.std() > 0.01
```

## Performance Benchmarking

```bash
# Run with timing
time cargo run --example points_reader --release -- \
    --model points_reader.safetensors \
    --image document.png

# Expected times:
# CPU (16-core): 2-3 seconds
# GPU (RTX 3090): 50-100ms
# GPU (A100): 30-50ms
```

## Next Steps After Successful Testing

1. **Document actual performance** on your hardware
2. **Create benchmark suite** with various document types
3. **Implement text generation** (see main README)
4. **Compare accuracy** with PyTorch implementation
5. **Optimize** (quantization, batching, etc.)

## Alternative: Use Smaller Test Model

If full POINTS-Reader weights are not available, create a minimal test version:

```python
# create_minimal_model.py
import torch
from safetensors.torch import save_file

# Create minimal random weights for testing architecture only
weights = {
    # NaViT (Base, not Huge for faster testing)
    "vision_encoder.cls_token": torch.randn(1, 1, 768),
    "vision_encoder.pos_embed.pos_embed_x.weight": torch.randn(28, 384),
    "vision_encoder.pos_embed.pos_embed_y.weight": torch.randn(28, 384),
    # ... create all layers with correct shapes
}

save_file(weights, "points_reader_minimal.safetensors")
```

This won't give meaningful results but will test the architecture.
