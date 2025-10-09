#!/bin/bash
# Download and test POINTS-Reader with real weights from HuggingFace

set -e  # Exit on error

echo "========================================================================"
echo "POINTS-Reader: Download and Test with Real Weights"
echo "========================================================================"
echo ""

# Check prerequisites
echo "Checking prerequisites..."
command -v python3 >/dev/null 2>&1 || { echo "Error: python3 not found"; exit 1; }
command -v cargo >/dev/null 2>&1 || { echo "Error: cargo not found"; exit 1; }

# Install Python dependencies
echo ""
echo "Installing Python dependencies..."
pip install -q huggingface-hub safetensors torch transformers

# Download model from HuggingFace
echo ""
echo "========================================================================"
echo "Step 1: Downloading POINTS-Reader from HuggingFace"
echo "========================================================================"
echo ""
echo "Repository: https://huggingface.co/tencent/POINTS-Reader"
echo "Model size: ~4.11B parameters (BF16 format)"
echo "This will download several GB - may take a while..."
echo ""

python3 convert_points_weights.py \
    --hf-model tencent/POINTS-Reader \
    --output points_reader.safetensors

if [ ! -f "points_reader.safetensors" ]; then
    echo "Error: Weight conversion failed"
    exit 1
fi

echo ""
echo "✓ Weights downloaded and converted successfully!"
ls -lh points_reader.safetensors

# Build the example
echo ""
echo "========================================================================"
echo "Step 2: Building POINTS-Reader example"
echo "========================================================================"
echo ""

cd ../../..
cargo build --example points_reader --release

echo ""
echo "✓ Build complete!"

# Create a test image if needed
echo ""
echo "========================================================================"
echo "Step 3: Preparing test image"
echo "========================================================================"
echo ""

if [ ! -f "test_document.png" ]; then
    echo "Creating test document image..."
    # Try to create a simple test image with ImageMagick
    if command -v convert >/dev/null 2>&1; then
        convert -size 640x480 xc:white \
            -gravity northwest \
            -pointsize 24 -annotate +20+20 "POINTS-Reader Test Document" \
            -pointsize 18 -annotate +20+60 "This is a sample document for testing." \
            -pointsize 18 -annotate +20+90 "The model should extract this text." \
            test_document.png
        echo "✓ Test image created: test_document.png"
    else
        echo "⚠️  ImageMagick not found. Please provide your own test image."
        echo "   Place a document image at: test_document.png"
        exit 1
    fi
else
    echo "✓ Using existing test_document.png"
fi

# Run the test
echo ""
echo "========================================================================"
echo "Step 4: Testing POINTS-Reader"
echo "========================================================================"
echo ""

cargo run --example points_reader --release -- \
    --model candle-examples/examples/points_reader/points_reader.safetensors \
    --image test_document.png \
    --mode general

echo ""
echo "========================================================================"
echo "Testing Complete!"
echo "========================================================================"
echo ""
echo "Next steps:"
echo "  1. Try different extraction modes:"
echo "     --mode table    # Extract tables"
echo "     --mode formula  # Extract mathematical formulas"
echo "     --mode heading  # Extract headings only"
echo ""
echo "  2. Test with your own documents:"
echo "     cargo run --example points_reader --release -- \\"
echo "         --model candle-examples/examples/points_reader/points_reader.safetensors \\"
echo "         --image your_document.pdf \\"
echo "         --mode general"
echo ""
echo "  3. To enable text generation, see README.md"
echo ""
