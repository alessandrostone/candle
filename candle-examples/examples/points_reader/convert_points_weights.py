#!/usr/bin/env python3
"""
Convert POINTS-Reader weights from PyTorch/HuggingFace format to Candle SafeTensors.

Usage:
    python convert_points_weights.py \\
        --input pytorch_model.bin \\
        --output points_reader.safetensors

The POINTS-Reader model consists of:
1. NaViT vision encoder (~600M params)
2. Vision-language fusion adapter
3. Qwen2.5-3B language model

This script handles the weight conversion and name remapping for all components.
"""

import argparse
import torch
from pathlib import Path
from safetensors.torch import save_file
from typing import Dict


def remap_navit_weights(state_dict: Dict[str, torch.Tensor], prefix: str = "vision_encoder") -> Dict[str, torch.Tensor]:
    """Remap NaViT vision encoder weights."""
    remapped = {}

    for key, value in state_dict.items():
        if not key.startswith("vision_encoder"):
            continue

        # Remove vision_encoder prefix for processing
        short_key = key.replace("vision_encoder.", "")

        # Patch embedding
        if "patch_embed" in short_key:
            new_key = f"{prefix}.{short_key}"
            remapped[new_key] = value

        # CLS token
        elif short_key == "cls_token":
            remapped[f"{prefix}.cls_token"] = value

        # Factorized position embeddings
        elif "pos_embed_x" in short_key:
            remapped[f"{prefix}.pos_embed.pos_embed_x.weight"] = value
        elif "pos_embed_y" in short_key:
            remapped[f"{prefix}.pos_embed.pos_embed_y.weight"] = value

        # Transformer blocks
        elif "blocks." in short_key:
            # Extract block number
            parts = short_key.split(".")
            block_idx = parts[1]
            rest = ".".join(parts[2:])

            # Remap attention components
            if "attn.qkv" in rest:
                new_key = f"{prefix}.blocks.{block_idx}.attn.qkv.{rest.split('.')[-1]}"
                remapped[new_key] = value
            elif "attn.proj" in rest:
                new_key = f"{prefix}.blocks.{block_idx}.attn.proj.{rest.split('.')[-1]}"
                remapped[new_key] = value
            elif "norm1" in rest:
                new_key = f"{prefix}.blocks.{block_idx}.norm1.{rest.split('.')[-1]}"
                remapped[new_key] = value
            elif "norm2" in rest:
                new_key = f"{prefix}.blocks.{block_idx}.norm2.{rest.split('.')[-1]}"
                remapped[new_key] = value
            elif "mlp.fc1" in rest:
                new_key = f"{prefix}.blocks.{block_idx}.mlp.fc1.{rest.split('.')[-1]}"
                remapped[new_key] = value
            elif "mlp.fc2" in rest:
                new_key = f"{prefix}.blocks.{block_idx}.mlp.fc2.{rest.split('.')[-1]}"
                remapped[new_key] = value
            else:
                remapped[f"{prefix}.{short_key}"] = value

        # Layer norm
        elif short_key.startswith("norm"):
            remapped[f"{prefix}.{short_key}"] = value
        else:
            # Keep other keys as-is
            remapped[key] = value

    return remapped


def remap_fusion_weights(state_dict: Dict[str, torch.Tensor], prefix: str = "fusion") -> Dict[str, torch.Tensor]:
    """Remap vision-language fusion adapter weights."""
    remapped = {}

    for key, value in state_dict.items():
        if not any(x in key for x in ["vision_proj", "adapter"]):
            continue

        # Vision projection
        if "vision_proj" in key:
            new_key = key.replace("vision_proj", f"{prefix}.vision_proj")
            remapped[new_key] = value

        # MLP adapter
        elif "adapter.fc1" in key:
            new_key = key.replace("adapter.fc1", f"{prefix}.adapter.fc1")
            remapped[new_key] = value
        elif "adapter.fc2" in key:
            new_key = key.replace("adapter.fc2", f"{prefix}.adapter.fc2")
            remapped[new_key] = value
        else:
            remapped[key] = value

    return remapped


def remap_qwen_weights(state_dict: Dict[str, torch.Tensor], prefix: str = "language_model") -> Dict[str, torch.Tensor]:
    """Remap Qwen2.5 language model weights."""
    remapped = {}

    for key, value in state_dict.items():
        if not any(x in key for x in ["lm_head", "model.embed_tokens", "model.layers", "model.norm"]):
            continue

        # Already in correct format for Qwen2 in Candle
        if key.startswith("model."):
            new_key = key.replace("model.", f"{prefix}.")
            remapped[new_key] = value
        elif key == "lm_head.weight":
            remapped[f"{prefix}.lm_head.weight"] = value
        else:
            remapped[key] = value

    return remapped


def convert_points_reader(input_path: Path, output_path: Path):
    """Convert complete POINTS-Reader model."""
    print(f"Loading weights from {input_path}...")

    # Load checkpoint
    if input_path.suffix == ".bin":
        checkpoint = torch.load(input_path, map_location="cpu")
    elif input_path.suffix == ".safetensors":
        from safetensors.torch import load_file
        checkpoint = load_file(input_path)
    else:
        raise ValueError(f"Unsupported file format: {input_path.suffix}")

    # Extract state dict
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    print(f"Found {len(state_dict)} tensors")

    # Remap all components
    print("Remapping NaViT vision encoder weights...")
    remapped = remap_navit_weights(state_dict)

    print("Remapping vision-language fusion weights...")
    remapped.update(remap_fusion_weights(state_dict))

    print("Remapping Qwen2.5 language model weights...")
    remapped.update(remap_qwen_weights(state_dict))

    print(f"Remapped to {len(remapped)} tensors")

    # Count parameters
    total_params = sum(t.numel() for t in remapped.values())
    print(f"Total parameters: {total_params:,} ({total_params / 1e9:.2f}B)")

    # Show breakdown
    vision_params = sum(t.numel() for k, t in remapped.items() if "vision_encoder" in k)
    fusion_params = sum(t.numel() for k, t in remapped.items() if "fusion" in k)
    lang_params = sum(t.numel() for k, t in remapped.items() if "language_model" in k)

    print("\nParameter breakdown:")
    print(f"  Vision encoder (NaViT):  {vision_params:>12,} ({vision_params / 1e6:.1f}M)")
    print(f"  Fusion adapter:          {fusion_params:>12,} ({fusion_params / 1e6:.1f}M)")
    print(f"  Language model (Qwen2.5):{lang_params:>12,} ({lang_params / 1e9:.2f}B)")

    # Save to SafeTensors
    print(f"\nSaving to {output_path}...")
    save_file(remapped, output_path)

    output_size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"✓ Saved {output_size_mb:.1f} MB")
    print(f"✓ Conversion complete!")


def download_from_huggingface(model_id: str, output_path: Path):
    """Download POINTS-Reader from HuggingFace and convert."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Error: huggingface_hub not installed")
        print("Install with: pip install huggingface-hub")
        return

    print(f"Downloading {model_id} from HuggingFace...")
    print("Note: This is a large model and may take a while.")

    # Download entire repository (to get all safetensors files)
    local_dir = snapshot_download(
        repo_id=model_id,
        allow_patterns=["*.safetensors", "*.bin", "config.json"],
    )

    print(f"Downloaded to: {local_dir}")

    # Find the model file (prefer safetensors over bin)
    from pathlib import Path
    repo_path = Path(local_dir)

    safetensors_files = list(repo_path.glob("*.safetensors"))
    bin_files = list(repo_path.glob("*.bin"))

    if safetensors_files:
        model_file = safetensors_files[0]
        print(f"Found SafeTensors file: {model_file}")
    elif bin_files:
        model_file = bin_files[0]
        print(f"Found PyTorch bin file: {model_file}")
    else:
        print("Error: No model files found")
        return

    # Convert to SafeTensors
    convert_points_reader(model_file, output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Convert POINTS-Reader weights to Candle SafeTensors format"
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Input PyTorch checkpoint (.bin or .safetensors)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("points_reader.safetensors"),
        help="Output SafeTensors file (default: points_reader.safetensors)",
    )
    parser.add_argument(
        "--hf-model",
        type=str,
        help="HuggingFace model ID to download and convert (e.g., Tencent/POINTS-Reader)",
    )

    args = parser.parse_args()

    if args.hf_model:
        download_from_huggingface(args.hf_model, args.output)
    elif args.input:
        if not args.input.exists():
            print(f"Error: Input file not found: {args.input}")
            return
        convert_points_reader(args.input, args.output)
    else:
        parser.print_help()
        print("\nError: Must specify either --input or --hf-model")


if __name__ == "__main__":
    main()
