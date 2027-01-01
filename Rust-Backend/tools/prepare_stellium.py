"""Offline conversion of the single wide Stellium CoreExpert 20261204, 2x head."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch


def convert(source, target):
    if hashlib.sha256(source.read_bytes()).hexdigest() != (
        "6284e9c45ec2b96105f14d91d422d7ff5bfe654ee98b07802184d4060d74a92a"
    ):
        raise ValueError("Expected Stellium-CoreExpert-20261204.pth")
    state = torch.load(source, weights_only=True, map_location="cpu")["state_dict"]
    kernels, params = [], []

    def append(name, inputs, outputs, activation=None):
        weight = state[name + ".weight"].permute(2, 3, 1, 0).numpy()
        kh, kw, ci, co = weight.shape
        matrix = np.zeros((kh, kw, inputs, outputs), dtype="<f2")
        matrix[:, :, :ci, :co] = weight
        param = np.zeros((2, 16, outputs), dtype="<f4")
        param[0, :, :co] = state[name + ".bias"].numpy()
        if activation:
            param[1, :, :co] = state[activation + ".weight"].numpy()
        if not np.isfinite(matrix).all() or not np.isfinite(param).all():
            raise ValueError(f"Non-finite values in {name}")
        kernels.append(matrix.tobytes())
        params.append(param.tobytes())

    append("shared.0", 96, 96, "shared.1")
    for i in range(0, 12, 2):
        append(f"shared.2.{i}", 96, 96, f"shared.2.{i+1}")
    append("experts.0.input_projection", 96, 320)
    for i in range(6):
        block = f"experts.0.blocks.{i}"
        append(block + ".0", 320, 320, block + ".1")
        append(block + ".2", 320, 320)
    append("experts.0.output_projection", 320, 96)
    append("head", 96, 16)
    pack = b"".join(kernels + params)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(pack)
    print(target, len(pack), hashlib.sha256(pack).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    convert(args.source, args.target)
