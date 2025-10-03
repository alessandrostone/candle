#!/usr/bin/env python3
"""
Inspect DINOv3 model structure to understand tensor naming.

Usage:
    python inspect_model.py <path/to/model.safetensors>
"""

import sys
from safetensors import safe_open

def inspect_model(model_path: str):
    """Inspect the structure of a SafeTensors model file."""

    print(f"Inspecting: {model_path}\n")
    print("="*80)

    with safe_open(model_path, framework="pt") as f:
        keys = f.keys()

        print(f"Total tensors: {len(keys)}\n")

        # Group tensors by prefix
        prefixes = {}
        for key in keys:
            prefix = key.split('.')[0]
            if prefix not in prefixes:
                prefixes[prefix] = []
            prefixes[prefix].append(key)

        print("Tensor groups:")
        print("-"*80)
        for prefix in sorted(prefixes.keys()):
            print(f"\n{prefix}/ ({len(prefixes[prefix])} tensors)")
            for key in sorted(prefixes[prefix])[:10]:  # Show first 10
                tensor = f.get_tensor(key)
                print(f"  {key}: {list(tensor.shape)}")
            if len(prefixes[prefix]) > 10:
                print(f"  ... and {len(prefixes[prefix]) - 10} more")

        print("\n" + "="*80)
        print("\nAll tensor names:")
        print("-"*80)
        for key in sorted(keys):
            tensor = f.get_tensor(key)
            print(f"{key}: {list(tensor.shape)}")

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python inspect_model.py <path/to/model.safetensors>")
        sys.exit(1)

    inspect_model(sys.argv[1])
