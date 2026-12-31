"""离线验收 VSRHLSL1。用 VS Player 原始 CustomShader.h 跑相同输入并对比 Y4M。"""
import argparse
from pathlib import Path
import subprocess as sp
import tempfile
import numpy as np


def build(root, temp):
    # 原测试器接收 RGBA64 范围 [0,1]，改为直接读入 RGBA16F，以保留色域外值。
    source = (root / "tests/performance/hlsl/bench11.cpp").read_text("utf-8")
    for token in ['#include "render/Anime4KFast.h"', "vsr::anime4k::Pipeline fast;",
                  "if(algo)rt=fast.input(dev.Get(),w,h);else",
                  "algo?fast.process(ctx.Get(),ow,oh,algo):", "algo?fast.output():",
                  "for(auto &v:bits)v=DirectX::PackedVector::XMConvertFloatToHalf(float(v)/65535.f);"]:
        if token not in source:
            raise RuntimeError("Review changes to VS Player bench11.cpp")
        source = source.replace(token, "")
    path = temp / "vs.cpp"
    path.write_text(source, encoding="utf-8")
    sp.run(["cl.exe", "/nologo", "/std:c++20", "/EHsc", "/O2", "/I", root / "src", path,
            "/Fe:vs.exe", "d3d11.lib", "d3d12.lib", "d3dcompiler.lib", "dxgi.lib"],
           check=True, cwd=temp)
    return temp / "vs.exe"


def inputs(path, w, h, count):
    raw = sp.check_output(["ffmpeg", "-loglevel", "error", "-i", path, "-frames:v", str(count),
                           "-vf", "zscale=matrixin=709:matrix=709:range=limited,format=yuv444p16le",
                           "-f", "rawvideo", "-"])
    for frame in np.frombuffer(raw, "<u2").reshape(count, 3, h, w):
        y, u, v = frame.astype(np.float32)
        y, u, v = (y-4096)*(1/56064), (u-32768)*(1/57344), (v-32768)*(1/57344)
        yield np.stack([y+1.5748*v, y-.18732427*u-.46812427*v, y+1.8556*u])


def compare(label, rgb, actual, depth):
    r, g, b = rgb
    l = .2126*r+.7152*g+.0722*b
    codes = np.stack([16+219*l, 128+224/1.8556*(b-l), 128+224/1.5748*(r-l)])
    peak = 2**depth-1
    diff = np.rint(codes * 2**(depth-8)).clip(0, peak) - actual
    mse = np.mean(diff**2, dtype=np.float64)
    psnr = 10*np.log10(peak**2/mse) if mse else np.inf
    print(f"{label} {depth}bit PSNR={psnr:.3f} dB peak={abs(diff).max():.0f}", flush=True)
    if not psnr >= 60:
        raise RuntimeError("PSNR below 60 dB")


def check(args, temp):
    bench = build(args.vsp.resolve(), temp)
    if args.rife:
        import hashlib
        import os
        import onnxruntime as ort
        with args.rife.open("rb") as f:
            key = hashlib.file_digest(f, "sha256").hexdigest()
        cache = Path(os.getenv("FUI_GRAPH_CACHE") or args.exe.resolve().parent / "cache/graphs")
        session = ort.InferenceSession(str(cache / f"rife-v1-{key}.onnx"), providers=["CPUExecutionProvider"])

        def mid(a, b):
            t = np.full((1, 1, *a.shape[1:]), .5, np.float32)
            return session.run(None, {"a": a[None], "b": b[None], "t": t})[0][0]

        w, h, count = 192, 128, 4
    else:
        w, h, count = 1920, 1080, 1
    frames = list(inputs(args.input, w, h, count))
    for pkg in args.package:
        def reference(frame):
            np.concatenate((frame, np.ones_like(frame[:1]))).transpose(1, 2, 0).astype("<f2").tofile(temp / "src.f16")
            sp.run([bench, pkg.resolve(), "src.f16", "1" if args.rife else "60", "dst.f16",
                    str(w), str(h), str(w*2), str(h*2)], cwd=temp, check=True,
                   stdout=sp.DEVNULL if args.rife else None)
            rgba = np.fromfile(temp / "dst.f16", "<f2").reshape(h*2, w*2, 4)
            return rgba[:, :, :3].astype(np.float32).transpose(2, 0, 1)

        def render(depth, n, *extra):
            data = sp.check_output([args.exe, "--input", args.input, "--model", pkg, "--frames", str(n),
                                    "--depth", str(depth), *extra])
            hdr, payload = data.split(b"\n", 1)
            if f"C444p{depth}".encode() not in hdr:
                raise ValueError(hdr)
            rows = np.frombuffer(payload, "u1").reshape(n, 6 + 24*w*h)
            if not np.all(rows[:, :6] == np.frombuffer(b"FRAME\n", "u1")):
                raise ValueError("Y4M framing")
            return rows[:, 6:].view("<u2").reshape(n, 3, 2*h, 2*w)

        up = [reference(f) for f in frames]
        if not args.rife:
            for depth in (10, 12):
                compare(pkg.name, up[0], render(depth, 1)[0], depth)
            continue
        for order in ("rife-first", "sr-first"):
            inserted = render(12, 2*count-1, "--rife", args.rife, "--order", order)[1::2]
            for i, actual in enumerate(inserted):
                if order == "rife-first":
                    expected = reference(mid(frames[i], frames[i+1]))
                else:
                    expected = mid(up[i], up[i+1])
                compare(f"{pkg.name} {order} frame={2*i+1}", expected, actual, 12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vsp", type=Path, required=True)
    parser.add_argument("--input", type=Path, default=Path("runs/hd.mkv"))
    parser.add_argument("--exe", type=Path, default=Path("target/release/enhance.exe"))
    parser.add_argument("--rife", type=Path, help="Check inserted frames instead. Use --input runs/source.mkv (192x128).")
    parser.add_argument("package", type=Path, nargs="+")
    with tempfile.TemporaryDirectory() as folder:
        check(parser.parse_args(), Path(folder))
