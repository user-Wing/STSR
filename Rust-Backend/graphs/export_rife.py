"""离线生成动态 FP32 RIFE 图。运行增强程序不需要 Python。"""

import argparse
import hashlib
import os
from pathlib import Path
import sys
import tempfile

import onnx
import torch


class Pair(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, a, b, t):
        h, w = a.shape[2:]
        # 与 RVE 的 align_corners=True 及双线性边界采样保持一致。
        div = torch.stack([(w - 1) / 2, (h - 1) / 2])
        y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
        grid = torch.stack((x, y))[None]
        return self.model(a, b, t, div, grid, self.model.encode(a), self.model.encode(b))


@torch.no_grad()
def convert(source: Path, cache: Path):
    if source.name.lower() not in ("rife4.25.pkl", "rife4.26.pkl", "rife4.26.heavy.pkl"):
        raise ValueError(f"Unknown RIFE architecture: {source}")
    if source.name.lower().endswith(".heavy.pkl"):
        from InterpolateArchs.RIFE.rife425_heavyIFNET import IFNet
    else:
        from InterpolateArchs.RIFE.rife425IFNET import IFNet

    model = IFNet().eval()
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        weights = torch.load(stream, map_location="cpu", weights_only=True)
    model.load_state_dict({
        key.removeprefix("module."): value
        for key, value in weights.items() if key.startswith(("module.block", "module.encode."))
    }, strict=True)
    pair = Pair(model).eval()
    a = torch.zeros(1, 3, 128, 192)
    t = torch.full((1, 1, 128, 192), 0.5)
    target = cache / f"rife-v1-{digest}.onnx"
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        path = Path(tmp) / "pair.onnx"
        torch.onnx.export(
            pair, (a, torch.ones_like(a), t), str(path), dynamo=False, opset_version=17,
            input_names=["a", "b", "t"], output_names=["out"],
            dynamic_axes={name: {2: "H", 3: "W"} for name in ("a", "b", "t", "out")},
        )
        onnx.checker.check_model(str(path))
        path.replace(target)
    print(f"{source.name} -> {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", nargs="+", type=Path)
    parser.add_argument("--videoenhancer", type=Path, help="VideoEnhancer 安装目录")
    args = parser.parse_args()
    root = args.videoenhancer or args.weights[0].resolve().parents[3]
    sys.path.insert(0, str(root / "python/backend/src/pytorch"))
    base = Path(__file__).resolve().parents[1]
    base = base.parent if base.name.lower() == "tools" else base
    cache = Path(os.environ.get("FUI_GRAPH_CACHE") or base / "cache/graphs")
    cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    for weight in args.weights:
        convert(weight, cache)


if __name__ == "__main__":
    main()
