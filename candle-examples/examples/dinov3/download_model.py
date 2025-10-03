#!/usr/bin/env python3
"""
Download DINOv3 models from HuggingFace.

This script downloads DINOv3 model weights from HuggingFace.
Note: These models are gated and require accepting the license.

Usage:
    python download_model.py --variant base --output dinov3_vitb16.safetensors

Requirements:
    pip install huggingface_hub
"""

import argparse
from pathlib import Path
from huggingface_hub import hf_hub_download


MODELS = {
    "small": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "base": "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "large": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "giant": "facebook/dinov3-vitg16-pretrain-lvd1689m",
}


def download_model(variant: str, output: str = None):
    """Download DINOv3 model from HuggingFace."""

    if variant not in MODELS:
        print(f"❌ Unknown variant: {variant}")
        print(f"Available variants: {', '.join(MODELS.keys())}")
        return

    repo_id = MODELS[variant]
    filename = "model.safetensors"

    print(f"📥 Downloading DINOv3 {variant} model...")
    print(f"   Repository: {repo_id}")
    print(f"   File: {filename}")
    print()
    print("ℹ️  This model is gated. You must:")
    print(f"   1. Accept the license at: https://huggingface.co/{repo_id}")
    print("   2. Login with: huggingface-cli login")
    print()

    try:
        downloaded_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            resume_download=True,
        )

        print(f"\n✅ Downloaded to: {downloaded_path}")

        # Copy to output location if specified
        if output:
            import shutil
            shutil.copy(downloaded_path, output)
            print(f"✅ Copied to: {output}")
            final_path = output
        else:
            final_path = downloaded_path

        print()
        print("🚀 You can now run:")
        print(f"   cargo run --example dinov3 --release -- \\")
        print(f"       --model {final_path} \\")
        print(f"       --variant {variant} \\")
        print(f"       --image your_image.jpg")

    except Exception as e:
        print(f"\n❌ Download failed: {e}")
        print()
        print("Make sure you have:")
        print("  1. Accepted the model license on HuggingFace")
        print("  2. Logged in with: huggingface-cli login")


def main():
    parser = argparse.ArgumentParser(
        description="Download DINOv3 models from HuggingFace"
    )
    parser.add_argument(
        '--variant', '-v',
        required=True,
        choices=list(MODELS.keys()),
        help='Model variant to download'
    )
    parser.add_argument(
        '--output', '-o',
        help='Output file path (optional, defaults to HuggingFace cache)'
    )

    args = parser.parse_args()

    download_model(args.variant, args.output)


if __name__ == '__main__':
    main()
