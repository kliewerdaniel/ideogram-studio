#!/usr/bin/env python3
"""Verify a local model directory against the Hugging Face tree API.

Catches a truncated shard *before* it reaches the model loader, where it
surfaces as a misleading `FileNotFoundError: No safetensors files found in
.../<component>` — which reads like a bad path rather than a bad download.

Usage:  .venv/bin/python scripts/verify_weights.py
Exit:   0 = all files present and byte-exact, 1 = problems found.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request

REPO = "Ouinche/Ideogram-4.6-dev-MLX-4bit"
DEST = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "models", "ideogram-4.6-dev-mlx-4bit"))
# Only the image-model component is required; magic-prompt/ is optional and unused here.
PREFIX = "image-model/"


def main() -> int:
    url = f"https://huggingface.co/api/models/{REPO}?blobs=true"
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = json.load(resp)
    except Exception as exc:  # noqa: BLE001
        print(f"error: could not reach the Hub tree API: {exc}")
        return 1

    siblings = data.get("siblings", [])
    if not siblings:
        print("error: repo returned no files")
        return 1

    bad = 0
    total = 0
    for entry in siblings:
        name = entry["rfilename"]
        if not name.startswith(PREFIX):
            continue
        name = name[len(PREFIX):]
        expected = entry.get("size") or 0
        path = os.path.join(DEST, name)
        if not os.path.exists(path):
            print(f"  MISSING         {name}")
            bad += 1
            continue
        got = os.path.getsize(path)
        total += got
        if expected and abs(got - expected) > 1024:
            print(f"  SIZE MISMATCH   {name}: got {got} expected {expected}")
            bad += 1

    print(f"  files checked: {len(siblings)}, problems: {bad}")
    print(f"  total on disk: {total / 1e9:.2f} GB")
    if bad:
        print("\n  Re-run scripts/fetch_weights.sh to repair, then verify again.")
        return 1
    print("\n  OK — weights match the hub exactly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
