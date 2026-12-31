"""3FUI-RS 离线验收。普通模式测同帧和插帧，--speed 另测 1080p 冷启动。"""
import argparse
import json
from pathlib import Path
import subprocess as sp
import tempfile
import time

import numpy as np


def stream(exe, src, args, depth=10, measure=False):
    with tempfile.TemporaryFile() as log:
        start = time.perf_counter()
        cmd = [exe, "--input", src, "--depth", str(depth), *args]
        with sp.Popen(cmd, stdout=sp.PIPE, stderr=log) as proc:
            header = proc.stdout.readline().split()
            if not header:
                log.seek(0)
                raise RuntimeError(log.read().decode(errors="replace"))
            assert header[0] == b"YUV4MPEG2" and f"C444p{depth}".encode() in header
            w, h = [int(v[1:]) for v in header[1:3]]
            assert (w, h) == ((3840, 2160) if measure else (768, 432))
            values = []
            while block := proc.stdout.read(w*h*6+6):
                assert block[:6] == b"FRAME\n" and len(block) == w*h*6+6
                if measure:
                    values.append(time.perf_counter()-start)
                else:
                    values.append(np.frombuffer(block, "<u2", offset=6))
            if proc.wait():
                log.seek(0)
                raise RuntimeError(log.read().decode(errors="replace"))
        if measure:
            elapsed = time.perf_counter()-start
            edges = [(values[i]-values[i-1])*1000 for i in (24, 48) if i < len(values)]
            print(f"{len(values)} 帧，{len(values)/elapsed:.3f} fps，首帧 {values[0]:.3f} s，第 25/49 帧间隔 ms", edges, flush=True)
        return values


def compare(title, obs, ref, depth):
    assert len(ref) == len(obs) > 0
    scores = []
    for a, b in zip(obs, ref):
        error = ((a.astype("float64")-b)**2).mean()
        scores.append(float("inf") if error == 0 else 10*np.log10((2**depth-1)**2/error))
    print(title, depth, "bit", len(scores), "frames, min PSNR", min(scores), flush=True)
    if min(scores) < 60:
        raise RuntimeError(f"{title} PSNR < 60 dB")


def test(exe, root, speed):
    models = exe.parent/"models"
    real = models/"PTH/realesr-animevideov3.pth"
    anime = models/"shaders/anime4k-mode-a.hlsl"
    moe = models/"shaders/moesr-50k.glsl"
    rife = models/"Frame-Interpolation/RIFE/rife4.26.pkl"
    ff = exe.parent/"tools/ffmpeg/ffmpeg.exe"
    size, n = ("1920x1080", 24) if speed else ("384x216", 32)
    src = root/"source.mkv"
    sp.run([ff, "-v", "error", "-f", "lavfi", "-i", f"testsrc2=s={size}:r=24,format=yuv420p10le",
            "-frames:v", str(3*n), "-c:v", "ffv1", src], check=True)
    plan = [[0, str(real)], [n, str(anime)], [2*n, None]]
    seq = ["--sequence", json.dumps(plan, ensure_ascii=False)]
    print("混合分段", flush=True)
    mixed = stream(exe, src, seq, measure=speed)
    assert len(mixed) == n*3
    for i, (_, model) in enumerate(plan):
        label = Path(model).name if model else "Lanczos 3"
        print(label, flush=True)
        opts = ["--model", model, "--scale", "2"] if model else ["--lanczos"]
        ref = stream(exe, src, opts, measure=speed)
        assert len(ref) == n*3
        if not speed:
            part = slice(i*n, (i+1)*n)
            compare(label, mixed[part], ref[part], 10)
        del ref
    if speed:
        for model in (anime, real, moe):
            print("RIFE 4.26 +", model.name, flush=True)
            opts = ["--model", model, "--scale", "2", "--rife", rife, "--frames", "16"]
            assert len(stream(exe, src, opts, measure=True)) == 16
        return
    for d in (10, 12, 16):
        opts = ["--lanczos", "--frames", "5"]
        compare("Lanczos / zscale", stream(exe, src, opts, d), stream(exe, src, opts+["--plain"], d), d)
    for order in ("rife-first", "sr-first"):
        for d in (10, 12):
            opts = ["--model", anime, "--rife", rife, "--order", order, "--frames", "8"]
            obs = stream(exe, src, opts, d)
            ref = stream(exe, src, opts+["--plain", "--precision", "fp32"], d)
            assert len(obs) == len(ref) == 8
            compare(order+" 原帧", obs[::2], ref[::2], d)
            compare(order+" 生成帧", obs[1::2], ref[1::2], d)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("--speed", action="store_true")
    options = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        test(options.exe.resolve(), Path(temp), options.speed)
