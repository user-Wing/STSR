"""将本机非 Compact 的单帧模型离线导出成固定输入块，供 Rust 图执行器读取。"""
import argparse
from pathlib import Path
import sys
import warnings
import torch
from prepare import cache, identity

ANISCALE_DITN = "783d332ee5049c5a60fedd6f20573838751cca9d3476b9de55a061a7358b145a"


def export(path, tile, loader):
    if path.name.lower().startswith("apisr"):
        raise ValueError("APISR excluded")
    key = cache() / identity(path)
    if key.with_suffix(".compact").exists():
        print(path.name, "native", flush=True)
        return
    ditn = key.name == ANISCALE_DITN
    dst = key.with_suffix(".ditn-v2.onnx" if ditn else ".onnx")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        print(path.name, "cached", flush=True)
        return
    desc = loader.load_from_file(path).eval()
    model = desc.model
    if ditn:
        # 这份权重训练时使用 SDPA 默认缩放，存档中的 temperature 没参与训练。
        layers = [layer for layer in model.modules() if type(layer).__name__ == "ISA"]
        if type(model).__name__ != "DITN_Real" or len(layers) != 4 or model.patch_size != 8:
            raise ValueError("Unexpected AniScale2 DITN architecture")
        with torch.no_grad():
            for layer in layers:
                layer.temperature.fill_(1.0 / model.patch_size)
    # 原位更新局部通道会引入 DirectML 不支持的散射算子。
    for layer in model.modules():
        if type(layer).__name__ == "PLKConv2d":
            layer.forward = lambda x, m=layer: torch.cat([m.conv(x[:, :m.idx]), x[:, m.idx:]], 1)
    sample = torch.rand(1, 3, tile, tile)
    with torch.inference_mode():
        result = model(sample)
        if result.shape != (1,3,tile*desc.scale,tile*desc.scale):
            raise ValueError("unexpected output shape")
        tmp = key.with_suffix(".pending")
        torch.onnx.export(model, sample, str(tmp), input_names=["rgb"],
                          output_names=["output"], opset_version=18, dynamo=False)
        if type(model).__name__ == "OmniSR":
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "graphs"))
            from lower_omni import lower_omni
            lower_omni(tmp)
        tmp.replace(dst)
    print(path.name, "graph", tile, desc.scale, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--tile", type=int, default=128)
    parser.add_argument("--backend", type=Path)
    args = parser.parse_args()
    base = args.backend or args.files[0].resolve().parents[2] / "python/backend"
    sys.path[:0] = [str(base), str(base/"src/pytorch")]
    from src.pytorch.spandrel import ModelLoader
    torch.set_num_threads(2)
    warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
    loader = ModelLoader()
    failed = 0
    for file in args.files:
        try:
            export(file, args.tile, loader)
        except Exception as e:
            failed += 1
            print(file.name, type(e).__name__, str(e)[:220], flush=True)
    sys.exit(int(failed != 0))
