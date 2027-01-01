"""离线把已知的 SRVGG / MoeSR 权重转为 Vulkan 可直接使用的布局。"""
import argparse
import hashlib
import math
import os
from pathlib import Path
import re
import struct
import sys
import numpy as np


def shader(src):
    hlsl = src.suffix.lower() == ".hlsl"
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    known = ("5ecdfa7cfe1576efcd98f7dc31df96b64fd43b24be43fdc5eeef7103a052ed77"
             if hlsl else "7f87bf8b69234b3ff59bf728cc86c0c22362fc3a5f760da8949702fc3312ed76")
    if digest != known:
        raise ValueError("unrecognized MoeSR shader")
    passes = src.read_text(encoding="utf-8-sig").split("//!HOOK MAIN")[1:]
    vec = "float4" if hlsl else "vec4"
    def values(s):
        return np.fromstring(s.replace("f", ""), sep=",", dtype=np.float32)
    for i in range(7):
        cin, cout = 3 if not i else 32, 32 if i < 6 else 12
        w = np.zeros((9, cin, cout), np.float32)
        b = np.zeros(cout, np.float32)
        slope = np.ones(cout, np.float32)
        for tile in range(cout // 4):
            q = passes[8*i + tile]
            sl = slice(4*tile, 4*tile+4)
            b[sl] = values(re.search(r"v=" + vec + r"\((.*?)\);", q)[1])
            if hlsl:
                rows = [x for x in q.splitlines() if x.startswith("v +=")]
                raw = [values(m) for x in rows for m in re.findall(r"float4\((.*?)\)", x)]
            else:
                pat = r"v \+= " + ("mat4" if i else vec) + r"\((.*?)\) \* "
                raw = [values(m) for m in re.findall(pat, q)]
            w[:, :, sl] = np.array(raw).reshape(9, cin, 4)
            if i < 6:
                slope[sl] = values(re.search(vec + r"\(([^()]*)\) \* min", q)[1])
        yield w, b, slope


def compact(path):
    import torch
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ["params_ema", "params", "state_dict"]:
        if key in state:
            state = state[key]
            break
    count = sum(k.startswith("body.") and k.endswith(".bias") for k in state)
    if count < 2 or len(state) != count * 3 - 1:
        raise ValueError("not a Compact model")
    for i in range(count):
        key = f"body.{2*i}."
        def array(name):
            x = state[name]
            if x.dtype not in (torch.float16, torch.float32, torch.float64, torch.bfloat16):
                raise ValueError("quantized tensor")
            return x.float().numpy()
        b = array(key + "bias")
        w = array(key + "weight")
        if w.shape[-2:] != (3, 3):
            raise ValueError("unexpected kernel")
        slope = array(f"body.{2*i+1}.weight") if i < count-1 else np.ones_like(b)
        yield w.transpose(2, 3, 1, 0).reshape(9, -1, len(b)), b, slope


def ncnn(src):
    rows = [r.split() for r in src.read_text().splitlines()[2:] if r.strip()]
    ops = [r[0] for r in rows]
    n = ops.count("Convolution")
    prefix = ["Input", "Split"] + ["Convolution", "PReLU"]*(n-1) + ["Convolution", "PixelShuffle"]
    if n < 2 or ops[:len(prefix)] != prefix:
        raise ValueError("unsupported NCNN topology")
    tail = ops[len(prefix):]
    if tail not in (["BinaryOp"], ["Interp", "BinaryOp"], ["Interp", "BinaryOp", "Interp"]):
        raise ValueError("unsupported residual")
    def args(row):
        return dict(x.split("=") for x in row if "=" in x)
    scale = int(args(rows[len(prefix)-1])["0"])
    dst = scale
    if tail[-1] == "Interp":
        p = args(rows[-1])
        if p["0"] != "3" or p["1"] != p["2"]:
            raise ValueError("expected bicubic")
        dst = round(scale * float(p["1"]))
    if args(rows[len(prefix)-1]).get("1","0") != "0":
        raise ValueError("unknown pixel shuffle mode")
    if len(tail) > 1:
        p = args(rows[len(prefix)])
        if p["0"] != "1" or float(p["1"]) != scale or float(p["2"]) != scale:
            raise ValueError("expected nearest residual")
    if args(next(r for r in rows if r[0]=="BinaryOp")).get("0","0") != "0":
        raise ValueError("expected addition")
    layers = []
    with src.with_suffix(".bin").open("rb") as stream:
        def read(size, dtype="<f4"):
            a = np.fromfile(stream, dtype, size)
            if a.size != size:
                raise ValueError("truncated weight file")
            return a
        for i in range(n):
            p = args(rows[2+2*i])
            if any(p.get(k, v) != v for k,v in {"1":"3","11":"3","4":"1","5":"1","2":"1","3":"1","8":"0","9":"0"}.items()):
                raise ValueError("unexpected convolution or quantization")
            tag = int(read(1, "<u4")[0])
            if tag not in (0, 0x01306B47):
                raise ValueError("NCNN weights must be FP16 or FP32")
            dim = int(p["0"])
            w = read(int(p["6"]), "<f2" if tag else "<f4").astype(np.float32)
            stream.seek((-stream.tell()) % 4, 1)
            w = w.reshape(dim, -1, 9).transpose(2, 1, 0)
            b = read(dim)
            slope = read(dim) if i < n-1 else np.ones_like(b)
            layers.append((w, b, slope))
        if stream.read(1) or len(b) != 3*scale*scale:
            raise ValueError("invalid model end")
    return layers, dst


def identity(src):
    h = hashlib.sha256(src.read_bytes())
    if src.suffix.lower() == ".param":
        h.update(src.with_suffix(".bin").read_bytes())
    return h.hexdigest()


def cache():
    return Path(os.environ.get("FUI_WEIGHT_CACHE") or Path(__file__).resolve().parents[1] / "cache/weights")


def pack_anime4k(src):
    """Extract Mode A's restore and upscale CNNs for the fixed 2x Vulkan path."""
    digest = identity(src)
    if digest != "27264a412fbebf203253f280d39acc4cacd42be58bc01d0cf719d61dd6d12adf":
        raise ValueError("unrecognized Anime4K Mode A shader")
    passes = src.read_text(encoding="utf-8-sig").split("//!HOOK ")[1:]
    data = []
    # Statistics, depth-to-space and PREKERNEL are implemented in the shader.
    # At exactly 2x the later scale-dependent CNN does not execute.
    for i in range(3, 37):
        stage = passes[i]
        matrices = re.findall(r"mat4\(([^)]+)\)\s*\*", stage)
        count = 9 if i in (3, 4, 20, 21) else 28 if i in (19, 34, 35, 36) else 36
        if len(matrices) != count:
            raise ValueError(f"unexpected Anime4K pass {i}")
        bias = re.search(r"result \+= vec4\(([^)]+)\)", stage)[1]
        data.extend(np.fromstring(s, sep=",", dtype=np.float32) for s in [*matrices, bias])
    packed = np.concatenate(data).astype("<f2")
    if packed.size != 4370 * 4 or not np.isfinite(packed).all():
        raise ValueError("invalid Anime4K weights")
    out = cache() / (digest + ".a4kvk")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(packed.tobytes())
    print(src.name, "Vulkan", out)


def pack(src, layers, dst, clip):
    n = len(layers)
    scale = math.isqrt(len(layers[-1][1]) // 3)
    f = len(layers[0][1])
    stride = (max(f, 3*scale*scale) + 15) // 16 * 16
    if not 1 <= scale <= 4 or stride > 128:
        raise ValueError("unsupported dimensions")
    weights = np.zeros((n, 9, stride, stride), "<f4")
    params = np.zeros((n, 2, 16, stride), "<f4")
    for i, (w,b,a) in enumerate(layers):
        ci,co = (f if i else 3), (f if i < n-1 else 3*scale*scale)
        if w.shape != (9,ci,co) or b.shape != (co,) or a.shape != (co,):
            raise ValueError("inconsistent channel dimensions")
        weights[i,:,:ci,:co] = w
        params[i,0,:,:co] = b
        params[i,1,:,:co] = a
    if not (np.isfinite(weights).all() and np.isfinite(params).all()):
        raise ValueError("non-finite tensor")
    out = cache() / (identity(src) + ".compact")
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(".tmp")
    with temp.open("wb") as file:
        file.write(struct.pack("<4s5I", b"SR01", n, stride, scale, dst or scale, int(clip)))
        weights.tofile(file)
        params.tofile(file)
    temp.replace(out)
    print(src.name, "Vulkan", n, stride, scale, "->", dst or scale, flush=True)


def prepare(src):
    ext = src.suffix.lower()
    if src.name.lower() == "anime4k-mode-a.glsl":
        return pack_anime4k(src)
    if src.name.lower().startswith("apisr"):
        raise ValueError("APISR excluded")
    if ext == ".pth":
        pack(src, list(compact(src)), 0, True)
    elif ext in [".glsl", ".hlsl"]:
        pack(src, list(shader(src)), 0, False)
    elif ext in [".param", ".bin"]:
        src = src.with_suffix(".param")
        layers, dst = ncnn(src)
        pack(src, layers, dst, True)
    else:
        raise ValueError("unsupported input")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    failed = 0
    for path in args.files:
        try:
            prepare(path)
        except Exception as e:
            failed += 1
            print(path.name, "SKIP", str(e), file=sys.stderr)
    sys.exit(int(failed != 0))
