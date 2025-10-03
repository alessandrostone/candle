#!/usr/bin/env python3
"""
Convert DINOv3 PyTorch weights to SafeTensors format for Candle.

Usage:
    python convert_weights.py --input dinov3_vitb14.pth --output dinov3_vitb14.safetensors

Requirements:
    pip install torch safetensors
"""

import argparse
import torch
from safetensors.torch import save_file
from pathlib import Path


def convert_dinov3_weights(input_path: str, output_path: str):
    """Convert DINOv3 PyTorch checkpoint to SafeTensors format."""

    print(f"Loading PyTorch checkpoint from: {input_path}")
    checkpoint = torch.load(input_path, map_location='cpu')

    # Extract model state dict (handle different checkpoint formats)
    if isinstance(checkpoint, dict):
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'teacher' in checkpoint:
            # DINOv3 training checkpoints have teacher/student
            state_dict = checkpoint['teacher']
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    # Remove any 'module.' prefix from DataParallel training
    cleaned_state_dict = {}
    for key, value in state_dict.items():
        new_key = key.replace('module.', '')
        cleaned_state_dict[new_key] = value

    print(f"\nFound {len(cleaned_state_dict)} tensors in checkpoint")
    print("\nSample keys:")
    for i, key in enumerate(list(cleaned_state_dict.keys())[:5]):
        print(f"  {key}: {cleaned_state_dict[key].shape}")

    # Save to SafeTensors format
    print(f"\nSaving to SafeTensors format: {output_path}")
    save_file(cleaned_state_dict, output_path)

    # Verify the saved file
    output_size = Path(output_path).stat().st_size / (1024 * 1024)
    print(f"✅ Conversion complete! Output file size: {output_size:.1f} MB")

    return cleaned_state_dict


def print_model_info(state_dict: dict):
    """Print information about the model architecture from state dict."""

    print("\n" + "="*60)
    print("Model Architecture Information")
    print("="*60)

    # Detect embed_dim
    if 'cls_token' in state_dict:
        embed_dim = state_dict['cls_token'].shape[-1]
        print(f"Embedding Dimension: {embed_dim}")

    # Count transformer blocks
    block_keys = [k for k in state_dict.keys() if k.startswith('blocks.')]
    if block_keys:
        block_indices = set()
        for key in block_keys:
            parts = key.split('.')
            if len(parts) > 1 and parts[1].isdigit():
                block_indices.add(int(parts[1]))
        depth = max(block_indices) + 1 if block_indices else 0
        print(f"Depth (Transformer Blocks): {depth}")

    # Detect num_heads
    if 'blocks.0.attn.qkv.weight' in state_dict:
        qkv_dim = state_dict['blocks.0.attn.qkv.weight'].shape[0]
        num_heads = qkv_dim // (3 * embed_dim) if 'embed_dim' in locals() else 'unknown'
        print(f"Number of Heads: {num_heads}")

    # Check for register tokens
    if 'register_tokens' in state_dict:
        num_registers = state_dict['register_tokens'].shape[1]
        print(f"Register Tokens: {num_registers}")

    # Check for SwiGLU (3 linear layers in FFN instead of 2)
    has_swiglu = 'blocks.0.mlp.w3.weight' in state_dict
    ffn_type = "SwiGLU" if has_swiglu else "Standard MLP"
    print(f"FFN Type: {ffn_type}")

    # Patch size and image size
    if 'patch_embed.proj.weight' in state_dict:
        patch_size = state_dict['patch_embed.proj.weight'].shape[-1]
        print(f"Patch Size: {patch_size}")

    # Suggest Candle config
    print("\n" + "="*60)
    print("Suggested Candle Config:")
    print("="*60)

    if 'embed_dim' in locals() and depth:
        configs = {
            (384, 12): "vit_small()",
            (768, 12): "vit_base()",
            (1024, 24): "vit_large()",
            (1280, 32): "vit_huge_plus()",
            (4096, 40): "vit_giant_7b()",
        }

        config_name = configs.get((embed_dim, depth), "custom config")
        print(f"dinov3::Config::{config_name}")

        if config_name == "custom config":
            print(f"\nCustom config needed:")
            print(f"  embed_dim: {embed_dim}")
            print(f"  depth: {depth}")
            if isinstance(num_heads, int):
                print(f"  num_heads: {num_heads}")
            print(f"  use_swiglu: {has_swiglu}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert DINOv3 PyTorch weights to SafeTensors format"
    )
    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Input PyTorch checkpoint file (.pth, .pt, or .bin)'
    )
    parser.add_argument(
        '--output', '-o',
        required=True,
        help='Output SafeTensors file (.safetensors)'
    )
    parser.add_argument(
        '--info',
        action='store_true',
        help='Print detailed model architecture information'
    )

    args = parser.parse_args()

    # Convert weights
    state_dict = convert_dinov3_weights(args.input, args.output)

    # Print model info if requested
    if args.info:
        print_model_info(state_dict)

    print("\n✅ Done! You can now use this file with:")
    print(f"   cargo run --example dinov3 --release -- \\")
    print(f"       --model {args.output} \\")
    print(f"       --variant base \\")
    print(f"       --image your_image.jpg")


if __name__ == '__main__':
    main()
