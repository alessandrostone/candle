#!/usr/bin/env python3
"""
Remap HuggingFace DINOv3 weights to match our Candle implementation.

The HuggingFace models use different tensor names than the original DINOv2/DINOv3
implementation. This script remaps them to match our Candle dinov3.rs structure.

Usage:
    python remap_weights.py \
        --input dinov3_vitb16.safetensors \
        --output dinov3_vitb16_remapped.safetensors
"""

import argparse
from safetensors import safe_open
from safetensors.torch import save_file
import torch


def remap_weights(input_path: str, output_path: str):
    """Remap HuggingFace DINOv3 weights to Candle format."""

    print(f"Loading weights from: {input_path}")

    state_dict = {}
    with safe_open(input_path, framework="pt") as f:
        for key in f.keys():
            state_dict[key] = f.get_tensor(key)

    print(f"Loaded {len(state_dict)} tensors")

    # Create new state dict with remapped names
    remapped = {}

    for key, tensor in state_dict.items():
        new_key = key

        # Remap embeddings
        if key == "embeddings.cls_token":
            new_key = "cls_token"
        elif key == "embeddings.register_tokens":
            new_key = "register_tokens"
        elif key == "embeddings.patch_embeddings.weight":
            new_key = "patch_embed.proj.weight"
        elif key == "embeddings.patch_embeddings.bias":
            new_key = "patch_embed.proj.bias"

        # Remap layer -> blocks
        elif key.startswith("layer."):
            new_key = key.replace("layer.", "blocks.")

            # Remap attention: separate q/k/v -> combined qkv
            # We'll handle this separately below
            if ".attention.q_proj." in new_key:
                continue  # Skip, will combine later
            elif ".attention.k_proj." in new_key:
                continue  # Skip, will combine later
            elif ".attention.v_proj." in new_key:
                continue  # Skip, will combine later
            elif ".attention.o_proj." in new_key:
                new_key = new_key.replace(".attention.o_proj.", ".attn.proj.")

            # Remap MLP
            elif ".mlp.up_proj." in new_key:
                new_key = new_key.replace(".mlp.up_proj.", ".mlp.fc1.")
            elif ".mlp.down_proj." in new_key:
                new_key = new_key.replace(".mlp.down_proj.", ".mlp.fc2.")

            # Remap layer scale
            elif ".layer_scale1.lambda1" in new_key:
                new_key = new_key.replace(".layer_scale1.lambda1", ".ls1.gamma")
            elif ".layer_scale2.lambda1" in new_key:
                new_key = new_key.replace(".layer_scale2.lambda1", ".ls2.gamma")

        # Remap final norm
        elif key.startswith("norm."):
            new_key = key.replace("norm.", "norm.")  # Already correct

        remapped[new_key] = tensor

    # Now combine q_proj, k_proj, v_proj into qkv
    print("\nCombining Q/K/V projections into QKV...")
    num_layers = max([int(k.split('.')[1]) for k in state_dict.keys()
                      if k.startswith('layer.')]) + 1

    for i in range(num_layers):
        # Get q, k, v weights
        q_weight = state_dict[f"layer.{i}.attention.q_proj.weight"]
        k_weight = state_dict[f"layer.{i}.attention.k_proj.weight"]
        v_weight = state_dict[f"layer.{i}.attention.v_proj.weight"]

        # Combine weights: [q; k; v]
        qkv_weight = torch.cat([q_weight, k_weight, v_weight], dim=0)
        remapped[f"blocks.{i}.attn.qkv.weight"] = qkv_weight

        # Check for biases (HuggingFace models only have q_proj.bias, not k/v)
        q_bias = state_dict.get(f"layer.{i}.attention.q_proj.bias")
        k_bias = state_dict.get(f"layer.{i}.attention.k_proj.bias")
        v_bias = state_dict.get(f"layer.{i}.attention.v_proj.bias")

        # If we have q_bias, create zero biases for k and v to match
        if q_bias is not None:
            embed_dim = q_bias.shape[0]
            if k_bias is None:
                k_bias = torch.zeros_like(q_bias)
            if v_bias is None:
                v_bias = torch.zeros_like(q_bias)
            qkv_bias = torch.cat([q_bias, k_bias, v_bias], dim=0)
            remapped[f"blocks.{i}.attn.qkv.bias"] = qkv_bias

    print(f"\nRemapped to {len(remapped)} tensors")

    # Verify critical tensors
    print("\nVerifying critical tensors:")
    critical = [
        "cls_token",
        "register_tokens",
        "patch_embed.proj.weight",
        "blocks.0.attn.qkv.weight",
        "blocks.0.mlp.fc1.weight",
        "norm.weight",
    ]
    for key in critical:
        if key in remapped:
            print(f"  ✓ {key}: {list(remapped[key].shape)}")
        else:
            print(f"  ✗ {key}: MISSING!")

    # Save remapped weights
    print(f"\nSaving remapped weights to: {output_path}")
    save_file(remapped, output_path)

    print("✅ Done!")
    print("\nYou can now run:")
    print(f"  cargo run --example dinov3 --release -- \\")
    print(f"      --model {output_path} \\")
    print(f"      --variant small \\")  # 384 dim = small
    print(f"      --image your_image.jpg")


def main():
    parser = argparse.ArgumentParser(
        description="Remap HuggingFace DINOv3 weights to Candle format"
    )
    parser.add_argument(
        '--input', '-i',
        required=True,
        help='Input HuggingFace model file (.safetensors)'
    )
    parser.add_argument(
        '--output', '-o',
        required=True,
        help='Output remapped model file (.safetensors)'
    )

    args = parser.parse_args()
    remap_weights(args.input, args.output)


if __name__ == '__main__':
    main()
