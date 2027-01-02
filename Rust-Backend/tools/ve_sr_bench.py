"""Offline VideoEnhancer SR benchmark. Use a fresh result directory per clip.

The input is a limited-range 10-bit 4:2:0 Y4M excerpt. The reference and
candidate use the same model, frame range, scale, geometry and output format.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess as sp
import tempfile
import time

import numpy as np
from stsr_vmafx import VMAFX, MODEL


def psnr(mse):
    return 10 * math.log10(1023**2 / mse) if mse else "+inf"


def score(ref, test, w, h, n, packed, log):
    if packed:
        result = ref.parent / "psnr.json"
        sp.run(["target/release/psnr_gpu.exe", ref, test, str(w), str(h), str(n), result],
               check=True, stderr=log)
        errors = [r["mse"] for r in json.loads(result.read_text())["frames"]]
    else:
        errors = []
        with ref.open("rb") as a, test.open("rb") as b:
            if a.readline() != b.readline():
                raise ValueError("Y4M headers differ")
            for _ in range(n):
                if a.readline() != b"FRAME\n" or b.readline() != b"FRAME\n":
                    raise ValueError("Missing Y4M frame")
                x, y = [np.fromfile(f, "<u2", w*h*3) for f in (a, b)]
                assert len(x) == len(y) == w*h*3 and max(x.max(), y.max()) <= 1023
                d = np.subtract(x, y, dtype=np.int32)
                errors.append(float(np.mean(d*d)))
            assert not a.read(1) and not b.read(1)
    raw = []
    for path in [ref, test]:
        raw.append(path.with_suffix(".yuv"))
        fmt = ["-f", "rawvideo", "-pixel_format", "p010le", "-video_size", f"{w}x{h}"] if packed else []
        sp.run(["ffmpeg", "-nostdin", "-v", "error", *fmt, "-i", path,
                "-pix_fmt", "yuv420p10le", "-f", "rawvideo", raw[-1]], check=True, stderr=log)
        assert raw[-1].stat().st_size == 3*w*h*n
    model = MODEL if max(w, h) >= 3840 else MODEL.with_name("vmaf_v1.0.16_3d0h.json")
    out = ref.parent / "vmaf.json"
    sp.run([VMAFX, "score", "--model", model, "--pix-fmt", "yuv420p10le", "--threads", "12",
            "--raw", "--width", str(w), "--height", str(h), "--ref", raw[0], "--dist", raw[1],
            "--json", out], check=True, stdout=log, stderr=log)
    scores = [float(f["metrics"]["vmaf"]) for f in json.loads(out.read_text())["frames"]]
    for p in raw:
        p.unlink()
    if len(scores) != n or len(errors) != n or not all(0 <= s <= 100 for s in scores):
        raise ValueError("Invalid frame count or VMAF score outside [0, 100]")
    p = psnr(sum(errors)/n)
    v = sum(scores)/n
    min_p, min_v = psnr(max(errors)), min(scores)
    return dict(psnr=p, vmaf=v, model=model.name, min_psnr=min_p, min_vmaf=min_v,
                below50=sum(float(psnr(e)) < 50 for e in errors), below95=sum(s < 95 for s in scores),
                passed=float(min_p) > 35 and v >= 95 and min_v >= 60,
                frames=[dict(psnr=psnr(e), mse=e, vmaf=s) for e, s in zip(errors, scores)])


def run(model, scale, src, n, mode, thresholds, dest, tile=None, refresh_psnr=None):
    packed = mode == "sparse"
    with src.open("rb") as f:
        header = f.readline().split()
        assert b"C420p10" in header
        w, h = [int(next(s[1:] for s in header if s.startswith(k)))*scale for k in (b"W", b"H")]
    name = hashlib.sha256(model.read_bytes()).hexdigest()
    tag = f"{name[:12]}-{scale}x-{w}x{h}-{n}-{mode}"
    if tile is not None:
        tag += f"-{tile}"
    dest.mkdir(parents=True, exist_ok=True)
    report = dest / (tag + ".json")
    if report.exists():
        prior = json.loads(report.read_text(encoding="utf-8"))
        if prior["sha256"] == name and prior["file"] != model.name:
            print(model.name, "identical to", prior["file"], flush=True)
            return
        raise FileExistsError(report)
    data = dict(file=model.name, sha256=name, scale=scale, output=[w,h], mode=mode, n=n, tile=tile, runs=[])
    if packed and refresh_psnr is not None:
        data["refresh_psnr"] = refresh_psnr
    print(time.strftime("%H:%M:%S"), tag, model.name, flush=True)
    with tempfile.TemporaryDirectory(dir=dest, prefix="raw-") as td, (dest / (tag + ".log")).open("wb") as log:
        ref, test = [Path(td) / (k + (".p010" if packed else ".y4m")) for k in ("ref", "test")]
        cmd = ["target/release/enhance.exe", "--input", str(src), "--model", str(model),
               "--scale", str(scale), "--depth", "10", "--frames", str(n)]
        if packed:
            cmd += ["--p010"]
        if tile is not None:
            cmd += ["--tile", str(tile)]
        def generate(dst, extra):
            args = cmd + extra
            log.write((sp.list2cmdline(args) + "\n").encode())
            log.flush()
            with dst.open("wb") as f:
                start = time.perf_counter()
                sp.run(args, stdout=f, stderr=log, check=True,
                       env=None if packed else dict(os.environ, FUI_PROFILE="1"))
                elapsed = time.perf_counter() - start
            with dst.open("rb") as f:
                if packed:
                    assert dst.stat().st_size == w*h*3*n
                else:
                    hdr = f.readline()
                    assert all(s in hdr.split() for s in (f"W{w}".encode(), f"H{h}".encode(), b"C444p10"))
                    assert dst.stat().st_size == len(hdr) + (6 + w*h*6)*n
            return elapsed
        data["base_s"] = generate(ref, [])
        print("  base", round(n/data["base_s"], 4), flush=True)
        for t in ([] if mode == "recurrent" else thresholds):
            extra = (["--stsr", "--stsr-decode", "software", "--stsr-stream-window", "24",
                      "--stsr-cross-window", "--stsr-threshold", str(t)] if packed else
                     ["--stsr-tiles", str(t)])
            if packed and refresh_psnr is not None:
                extra += ["--stsr-refresh-psnr", str(refresh_psnr)]
            elapsed = generate(test, extra)
            result = score(ref, test, w, h, n, packed, log)
            test.unlink()
            data["runs"].append(dict(threshold=t, seconds=elapsed, **result))
            print("  T", t, "fps", round(n/elapsed, 4), "speedup", round(data["base_s"]/elapsed, 3),
                  "PSNR", result["psnr"], "VMAF", result["vmaf"], flush=True)
            if result["passed"]:
                break
    report.write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["sparse", "tiles", "recurrent"])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("scale", type=int)
    parser.add_argument("frames", type=int)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--tile", type=int)
    parser.add_argument("--thresholds", nargs="+", type=float, default=[42, 48, 53])
    parser.add_argument("--refresh-psnr", type=float, help="Override sparse STSR anchor refresh threshold")
    args = parser.parse_args()
    for path in args.models:
        if path.name.lower().startswith(("apisr", "realhatgan", "basicvsr", "flashvsr")):
            raise ValueError(path)
        run(path, args.scale, args.input, args.frames, args.mode, args.thresholds, args.output, args.tile, args.refresh_psnr)
