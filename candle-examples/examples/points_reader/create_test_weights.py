#!/usr/bin/env python3
"""
Create minimal test weights for POINTS-Reader architecture validation.

This creates a SafeTensors file with random weights that match the
architecture structure, allowing you to test the implementation
without downloading 14GB of real weights.

Note: This is for ARCHITECTURE TESTING ONLY. The outputs will be
random and meaningless. For real text extraction, you need actual
pre-trained weights.

Usage:
    python create_test_weights.py --output points_reader_test.safetensors
"""

import argparse
import torch
from safetensors.torch import save_file
from pathlib import Path


def create_navit_weights(config_name="base"):
    """Create NaViT vision encoder weights."""
    configs = {
        "base": {"hidden": 768, "layers": 12, "heads": 12, "intermediate": 3072},
        "large": {"hidden": 1024, "layers": 24, "heads": 16, "intermediate": 4096},
        "huge": {"hidden": 1280, "layers": 32, "heads": 16, "intermediate": 5120},
    }

    cfg = configs[config_name]
    weights = {}

    # CLS token
    weights["vision_encoder.cls_token"] = torch.randn(1, 1, cfg["hidden"])

    # Factorized position embeddings (max 28x28 patches for 448x448 with patch size 16)
    weights["vision_encoder.pos_embed.pos_embed_x.weight"] = torch.randn(56, cfg["hidden"] // 2)
    weights["vision_encoder.pos_embed.pos_embed_y.weight"] = torch.randn(56, cfg["hidden"] // 2)

    # Patch embedding
    weights["vision_encoder.patch_embed.proj.weight"] = torch.randn(cfg["hidden"], 3, 16, 16)
    weights["vision_encoder.patch_embed.proj.bias"] = torch.randn(cfg["hidden"])

    # Transformer blocks
    for i in range(cfg["layers"]):
        prefix = f"vision_encoder.blocks.{i}"

        # Attention
        weights[f"{prefix}.norm1.weight"] = torch.ones(cfg["hidden"])
        weights[f"{prefix}.norm1.bias"] = torch.zeros(cfg["hidden"])
        weights[f"{prefix}.attn.qkv.weight"] = torch.randn(cfg["hidden"] * 3, cfg["hidden"])
        weights[f"{prefix}.attn.qkv.bias"] = torch.randn(cfg["hidden"] * 3)
        weights[f"{prefix}.attn.proj.weight"] = torch.randn(cfg["hidden"], cfg["hidden"])
        weights[f"{prefix}.attn.proj.bias"] = torch.randn(cfg["hidden"])

        # MLP
        weights[f"{prefix}.norm2.weight"] = torch.ones(cfg["hidden"])
        weights[f"{prefix}.norm2.bias"] = torch.zeros(cfg["hidden"])
        weights[f"{prefix}.mlp.fc1.weight"] = torch.randn(cfg["intermediate"], cfg["hidden"])
        weights[f"{prefix}.mlp.fc1.bias"] = torch.randn(cfg["intermediate"])
        weights[f"{prefix}.mlp.fc2.weight"] = torch.randn(cfg["hidden"], cfg["intermediate"])
        weights[f"{prefix}.mlp.fc2.bias"] = torch.randn(cfg["hidden"])

    # Final layer norm
    weights["vision_encoder.norm.weight"] = torch.ones(cfg["hidden"])
    weights["vision_encoder.norm.bias"] = torch.zeros(cfg["hidden"])

    return weights, cfg["hidden"]


def create_fusion_weights(vision_hidden, text_hidden):
    """Create vision-language fusion weights."""
    weights = {}

    # Vision projection
    weights["fusion.vision_proj.weight"] = torch.randn(text_hidden, vision_hidden)
    weights["fusion.vision_proj.bias"] = torch.randn(text_hidden)

    # MLP adapter
    intermediate = text_hidden * 4
    weights["fusion.adapter.fc1.weight"] = torch.randn(intermediate, text_hidden)
    weights["fusion.adapter.fc1.bias"] = torch.randn(intermediate)
    weights["fusion.adapter.fc2.weight"] = torch.randn(text_hidden, intermediate)
    weights["fusion.adapter.fc2.bias"] = torch.randn(text_hidden)

    return weights


def create_qwen_weights(config_name="3b"):
    """Create Qwen2.5 language model weights."""
    configs = {
        "0.5b": {
            "vocab": 151936, "hidden": 896, "intermediate": 4864,
            "layers": 24, "heads": 14, "kv_heads": 2
        },
        "1.5b": {
            "vocab": 151936, "hidden": 1536, "intermediate": 8960,
            "layers": 28, "heads": 12, "kv_heads": 2
        },
        "3b": {
            "vocab": 151936, "hidden": 1536, "intermediate": 8960,
            "layers": 36, "heads": 12, "kv_heads": 2
        },
    }

    cfg = configs[config_name]
    weights = {}

    # Embeddings
    weights["language_model.embed_tokens.weight"] = torch.randn(cfg["vocab"], cfg["hidden"])

    # Transformer layers
    for i in range(cfg["layers"]):
        prefix = f"language_model.layers.{i}"

        # Attention
        head_dim = cfg["hidden"] // cfg["heads"]
        weights[f"{prefix}.self_attn.q_proj.weight"] = torch.randn(cfg["heads"] * head_dim, cfg["hidden"])
        weights[f"{prefix}.self_attn.k_proj.weight"] = torch.randn(cfg["kv_heads"] * head_dim, cfg["hidden"])
        weights[f"{prefix}.self_attn.v_proj.weight"] = torch.randn(cfg["kv_heads"] * head_dim, cfg["hidden"])
        weights[f"{prefix}.self_attn.o_proj.weight"] = torch.randn(cfg["hidden"], cfg["heads"] * head_dim)

        # MLP
        weights[f"{prefix}.mlp.gate_proj.weight"] = torch.randn(cfg["intermediate"], cfg["hidden"])
        weights[f"{prefix}.mlp.up_proj.weight"] = torch.randn(cfg["intermediate"], cfg["hidden"])
        weights[f"{prefix}.mlp.down_proj.weight"] = torch.randn(cfg["hidden"], cfg["intermediate"])

        # Layer norms
        weights[f"{prefix}.input_layernorm.weight"] = torch.ones(cfg["hidden"])
        weights[f"{prefix}.post_attention_layernorm.weight"] = torch.ones(cfg["hidden"])

    # Final layer norm
    weights["language_model.norm.weight"] = torch.ones(cfg["hidden"])

    # LM head
    weights["language_model.lm_head.weight"] = torch.randn(cfg["vocab"], cfg["hidden"])

    return weights, cfg["hidden"]


def create_points_reader_weights(navit_config="base", qwen_config="1.5b"):
    """Create complete POINTS-Reader weights."""
    print(f"Creating POINTS-Reader test weights:")
    print(f"  NaViT: {navit_config}")
    print(f"  Qwen2.5: {qwen_config}")
    print()

    # Create all components
    print("Creating NaViT vision encoder weights...")
    navit_weights, vision_hidden = create_navit_weights(navit_config)

    print("Creating Qwen2.5 language model weights...")
    qwen_weights, text_hidden = create_qwen_weights(qwen_config)

    print("Creating vision-language fusion weights...")
    fusion_weights = create_fusion_weights(vision_hidden, text_hidden)

    # Combine all weights
    all_weights = {}
    all_weights.update(navit_weights)
    all_weights.update(fusion_weights)
    all_weights.update(qwen_weights)

    # Count parameters
    total_params = sum(w.numel() for w in all_weights.values())
    vision_params = sum(w.numel() for k, w in navit_weights.items())
    fusion_params = sum(w.numel() for k, w in fusion_weights.items())
    lang_params = sum(w.numel() for k, w in qwen_weights.items())

    print(f"\nParameter breakdown:")
    print(f"  Vision encoder:  {vision_params:>12,} ({vision_params/1e6:.1f}M)")
    print(f"  Fusion adapter:  {fusion_params:>12,} ({fusion_params/1e6:.1f}M)")
    print(f"  Language model:  {lang_params:>12,} ({lang_params/1e9:.2f}B)")
    print(f"  Total:           {total_params:>12,} ({total_params/1e9:.2f}B)")

    return all_weights


def main():
    parser = argparse.ArgumentParser(
        description="Create test weights for POINTS-Reader architecture validation"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("points_reader_test.safetensors"),
        help="Output SafeTensors file (default: points_reader_test.safetensors)",
    )
    parser.add_argument(
        "--navit",
        choices=["base", "large", "huge"],
        default="base",
        help="NaViT model size (default: base for faster testing)",
    )
    parser.add_argument(
        "--qwen",
        choices=["0.5b", "1.5b", "3b"],
        default="1.5b",
        help="Qwen2.5 model size (default: 1.5b for faster testing)",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("POINTS-Reader Test Weights Generator")
    print("=" * 70)
    print()
    print("⚠️  WARNING: These are RANDOM weights for testing ONLY!")
    print("⚠️  Outputs will be meaningless. Use real weights for production.")
    print()

    # Create weights
    weights = create_points_reader_weights(args.navit, args.qwen)

    # Save to SafeTensors
    print(f"\nSaving to {args.output}...")
    save_file(weights, str(args.output))

    output_size_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"✓ Saved {output_size_mb:.1f} MB")
    print()
    print("=" * 70)
    print("Next steps:")
    print("=" * 70)
    print()
    print("1. Test that it loads correctly:")
    print(f"   cargo run --example points_reader --release -- \\")
    print(f"       --model {args.output} \\")
    print(f"       --image test.png \\")
    print(f"       --mode general")
    print()
    print("2. Expected output:")
    print("   ✓ Model loads without errors")
    print("   ✓ Vision features extracted: [1, 197, <hidden_size>]")
    print("   ✓ Feature statistics displayed")
    print()
    print("3. For real text extraction, download actual weights:")
    print("   See TESTING_GUIDE.md for instructions")
    print()


if __name__ == "__main__":
    main()
