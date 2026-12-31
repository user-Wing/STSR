"""离线导出单步 AnimeSR。输入包含三张 RGB 帧、上一张超分结果和递归状态。"""

import argparse
import hashlib
import os
from pathlib import Path
import sys
import tempfile

import onnx
import torch


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weight", type=Path)
    parser.add_argument("--videoenhancer", type=Path, help="VideoEnhancer 安装目录")
    args = parser.parse_args()
    root = args.videoenhancer or args.weight.resolve().parents[2]
    sys.path.insert(0, str(root / "python/backend/src/pytorch/VSRArchs/AnimeSR"))
    from animesr_arch import AnimeSR

    torch.set_num_threads(2)
    model = AnimeSR().eval()
    with args.weight.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
        src.seek(0)
        model.load_state_dict(torch.load(src, weights_only=True, map_location="cpu"), strict=True)
    base = Path(__file__).resolve().parents[1]
    base = base.parent if base.name.lower() == "tools" else base
    cache = Path(os.environ.get("FUI_GRAPH_CACHE") or base / "cache/graphs")
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"animesr-v1-{digest}.onnx"
    low, high = {2: "H", 3: "W"}, {2: "H4", 3: "W4"}
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        path = Path(tmp) / "step.onnx"
        torch.onnx.export(
            model, (torch.zeros(1, 9, 64, 64), torch.zeros(1, 3, 256, 256), torch.zeros(1, 64, 64, 64)),
            str(path), dynamo=False, opset_version=17,
            input_names=["rgb", "previous", "state"], output_names=["hr", "next_state"],
            dynamic_axes={"rgb": low, "previous": high, "state": low, "hr": high, "next_state": low},
        )
        onnx.checker.check_model(str(path))
        path.replace(target)
    print(f"{args.weight.name} -> {target}")


if __name__ == "__main__":
    main()
