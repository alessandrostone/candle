# Download POINTS-Reader Weights Using huggingface-cli

## Method 1: Using huggingface-cli (Recommended - Fastest)

### Step 1: Install huggingface-cli

```bash
pip install -U "huggingface_hub[cli]"
```

### Step 2: Download the Model

```bash
# Navigate to the examples directory
cd /Users/alessandroaresta/ML_TESTS/candle/candle-examples/examples/points_reader

# Download the entire model repository
huggingface-cli download tencent/POINTS-Reader \
    --local-dir ./tencent-points-reader \
    --local-dir-use-symlinks False
```

**What this does**:
- Downloads all files from `tencent/POINTS-Reader`
- Saves to `./tencent-points-reader/`
- `--local-dir-use-symlinks False` creates actual files (not symlinks)
- No authentication needed (model is public)

### Step 3: Check What Was Downloaded

```bash
ls -lh ./tencent-points-reader/

# Expected files:
# - *.safetensors (model weights)
# - config.json (model configuration)
# - README.md
# - etc.
```

### Step 4: Convert to Candle Format

```bash
# Find the safetensors file
ls ./tencent-points-reader/*.safetensors

# Convert to Candle format
python convert_points_weights.py \
    --input ./tencent-points-reader/model.safetensors \
    --output points_reader.safetensors
```

## Method 2: Download Specific Files Only (Faster, Less Space)

If you only need the model weights (not README, etc.):

```bash
# Download only safetensors files
huggingface-cli download tencent/POINTS-Reader \
    --include "*.safetensors" \
    --local-dir ./tencent-points-reader \
    --local-dir-use-symlinks False
```

Or even more specific:

```bash
# Download only the main model file
huggingface-cli download tencent/POINTS-Reader \
    model.safetensors \
    --local-dir ./tencent-points-reader \
    --local-dir-use-symlinks False
```

## Method 3: Use Python Script with Downloaded Files

Instead of re-downloading via the Python script, use the already downloaded files:

```bash
# After downloading with huggingface-cli:
python convert_points_weights.py \
    --input ./tencent-points-reader/model.safetensors \
    --output points_reader_candle.safetensors
```

## Complete Workflow (All Steps)

```bash
# 1. Navigate to examples directory
cd /Users/alessandroaresta/ML_TESTS/candle/candle-examples/examples/points_reader

# 2. Install huggingface-cli (if not already installed)
pip install -U "huggingface_hub[cli]"

# 3. Download model (choose what you need)
# Option A: Everything
huggingface-cli download tencent/POINTS-Reader \
    --local-dir ./tencent-points-reader \
    --local-dir-use-symlinks False

# Option B: Just weights
huggingface-cli download tencent/POINTS-Reader \
    --include "*.safetensors" "config.json" \
    --local-dir ./tencent-points-reader \
    --local-dir-use-symlinks False

# 4. Check what was downloaded
find ./tencent-points-reader -type f -name "*.safetensors"

# 5. Convert to Candle format
python convert_points_weights.py \
    --input ./tencent-points-reader/model.safetensors \
    --output points_reader.safetensors

# 6. Verify the output
ls -lh points_reader.safetensors

# 7. Test it!
cd /Users/alessandroaresta/ML_TESTS/candle
cargo run --example points_reader --release -- \
    --model candle-examples/examples/points_reader/points_reader.safetensors \
    --image test.png \
    --mode general
```

## Advanced: Download with Resume Support

If download gets interrupted, `huggingface-cli` automatically resumes:

```bash
# This is resumable - safe to Ctrl+C and re-run
huggingface-cli download tencent/POINTS-Reader \
    --local-dir ./tencent-points-reader \
    --local-dir-use-symlinks False \
    --resume-download
```

## Check Download Progress

```bash
# In another terminal, watch download progress
watch -n 1 'du -sh ./tencent-points-reader'
```

## Troubleshooting

### Error: "Repository not found"

Try with exact capitalization:
```bash
huggingface-cli download tencent/POINTS-Reader
# vs
huggingface-cli download Tencent/POINTS-Reader
```

Check the actual URL: https://huggingface.co/tencent/POINTS-Reader

### Error: "Not enough space"

Check required space:
```bash
# Model is ~8-10GB, need ~20GB free for conversion
df -h .
```

Clean up after conversion:
```bash
# After successful conversion, remove original
rm -rf ./tencent-points-reader
```

### List Files Without Downloading

See what's in the repo first:
```bash
huggingface-cli scan-cache
# Or visit: https://huggingface.co/tencent/POINTS-Reader/tree/main
```

## Compare Methods

| Method | Speed | Disk Space | Resume | Flexibility |
|--------|-------|------------|--------|-------------|
| **huggingface-cli** | ⭐⭐⭐ Fast | Less (selective) | ✅ Yes | ⭐⭐⭐ High |
| **Python script** | ⭐⭐ Medium | More (temporary) | ❌ No | ⭐⭐ Medium |
| **Manual download** | ⭐ Slow | Most | ⚠️ Maybe | ⭐ Low |

## Quick Reference

**Just want to download and test?** Run this:

```bash
cd /Users/alessandroaresta/ML_TESTS/candle/candle-examples/examples/points_reader

# One-liner download
huggingface-cli download tencent/POINTS-Reader --local-dir ./weights --local-dir-use-symlinks False

# Find and convert
python convert_points_weights.py --input ./weights/*.safetensors --output points_reader.safetensors

# Test
cd ../../.. && cargo run --example points_reader --release -- \
    --model candle-examples/examples/points_reader/points_reader.safetensors \
    --image test.png
```

Done! 🚀
