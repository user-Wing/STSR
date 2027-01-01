"""Offline export RIFE 4.26 Heavy / 4.26 / 4.25 weights to the native Vulkan binary format.

Header (little endian):
  magic  b"RIFEVK02"
  u32 version = 1
  u32 variant (0 = Heavy: F=16, 1 = 4.26 / 4.25: F=4)
  u32 nweight_f16
  u32 nparam_f32
  f16 weights[nweight_f16]   ([kh,kw,in,out] per conv / deconv, export order)
  f32 params[nparam_f32]     (biases and ResConv betas in the same order)

Runtime also accepts the older 20-byte "RIFEVK01" header (Heavy, variant 0).
"""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import torch

CHANNELS = [192, 128, 96, 64, 32]


def conv_w(t):
    return t.permute(2, 3, 1, 0).contiguous().to(torch.float16).numpy()


def deconv_w(t):
    return t.permute(2, 3, 0, 1).contiguous().to(torch.float16).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    heavy = "heavy" in args.weights.name.lower()
    f = 16 if heavy else 4
    if args.weights.name.lower() not in ("rife4.26.heavy.pkl", "rife4.26.pkl", "rife4.25.pkl"):
        raise SystemExit(f"Unsupported RIFE weights: {args.weights.name}")
    if args.weights.name.lower() == "rife4.25.pkl" and args.out is None:
        args.out = args.weights.with_suffix(".vksr")
    w = torch.load(args.weights, map_location="cpu", weights_only=True)
    weights = []
    params = []

    def add_w(t, deconv=False):
        arr = deconv_w(t) if deconv else conv_w(t)
        if not np.isfinite(arr).all():
            raise ValueError("non-finite weights")
        weights.append(arr.reshape(-1).view(np.uint16))

    def add_p(t):
        params.append(t.to(torch.float32).reshape(-1).numpy().astype("<f4", copy=False))

    base = "module."
    # head
    add_w(w[base + "encode.cnn0.weight"]); add_p(w[base + "encode.cnn0.bias"])
    add_w(w[base + "encode.cnn1.weight"]); add_p(w[base + "encode.cnn1.bias"])
    add_w(w[base + "encode.cnn2.weight"]); add_p(w[base + "encode.cnn2.bias"])
    add_w(w[base + "encode.cnn3.weight"], deconv=True); add_p(w[base + "encode.cnn3.bias"])
    for i, c in enumerate(CHANNELS):
        b = f"block{i}."
        add_w(w[base + b + "conv0.0.0.weight"]); add_p(w[base + b + "conv0.0.0.bias"])
        add_w(w[base + b + "conv0.1.0.weight"]); add_p(w[base + b + "conv0.1.0.bias"])
        for r in range(8):
            add_w(w[base + b + f"convblock.{r}.conv.weight"])
            add_p(w[base + b + f"convblock.{r}.conv.bias"])
            add_p(w[base + b + f"convblock.{r}.beta"])
        add_w(w[base + b + "lastconv.0.weight"], deconv=True)
        add_p(w[base + b + "lastconv.0.bias"])

    wa = np.concatenate(weights).astype("<u2", copy=False)
    pa = np.concatenate(params).astype("<f4", copy=False)
    out = args.out
    if out is None:
        out = Path(__file__).resolve().parents[1] / "cache" / "weights" / (
            "rife-vk-heavy.bin" if heavy else "rife-vk-426.bin"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fh:
        fh.write(b"RIFEVK02")
        fh.write(struct.pack("<IIII", 1, 0 if heavy else 1, wa.size, pa.size))
        fh.write(wa.tobytes())
        fh.write(pa.tobytes())
    print(f"variant={args.weights.stem} F={f} weights_f16={wa.size} params_f32={pa.size} bytes={out.stat().st_size} -> {out}")


if __name__ == "__main__":
    main()
