"""Measure FFmpeg HEVC 1080p decode backends and the raw-frame pipe ceiling.

Decoder-only cases use `-f null -`; pipe cases consume real raw frames through
stdout. This deliberately separates decoder throughput from the conversion/pipe
bottleneck used by the STSR planner.
"""
import argparse
import json
import subprocess as sp
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--frames", type=int, default=1200)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--out")
    args = ap.parse_args()
    i = args.input
    n = args.frames
    w, h = args.width, args.height
    null_cases = {
        "software_threads16": ["-threads:v", "16", "-i", i],
        "d3d11va": ["-hwaccel", "d3d11va", "-i", i],
        "d3d11va_d3d11_output": ["-hwaccel", "d3d11va", "-hwaccel_output_format", "d3d11", "-i", i],
        "d3d12va": ["-hwaccel", "d3d12va", "-i", i],
        "vulkan": ["-hwaccel", "vulkan", "-i", i],
        "vulkan_output": ["-hwaccel", "vulkan", "-hwaccel_output_format", "vulkan", "-i", i],
        "amf_generic": ["-hwaccel", "amf", "-i", i],
        "qsv_unavailable_on_amd": ["-hwaccel", "qsv", "-i", i],
        "nvdec_cuda_unavailable_no_nvidia": ["-hwaccel", "cuda", "-i", i],
        "dxva2": ["-hwaccel", "dxva2", "-i", i],
    }
    pipe_cases = {
        "sw_gray10_pipe": (["-threads:v", "16", "-i", i], "format=gray10le", "gray10le", w * h * 2),
        "d3d11_gray10_pipe": (["-hwaccel", "d3d11va", "-i", i], "format=gray10le", "gray10le", w * h * 2),
        "d3d11_p010_pipe": (["-hwaccel", "d3d11va", "-i", i], "format=p010le", "p010le", w * h * 3),
        "d3d11_nv12_pipe": (["-hwaccel", "d3d11va", "-i", i], "format=nv12", "nv12", w * h * 3),
        "d3d11_yuv444p16_zscale_pipe": (
            ["-hwaccel", "d3d11va", "-i", i],
            "zscale=matrixin=709:matrix=709:range=limited,format=yuv444p16le",
            "yuv444p16le",
            w * h * 6,
        ),
    }
    out = {"input": i, "frames": n, "decoder_null": {}, "pipe": {}}
    for name, pre in null_cases.items():
        cmd = ["ffmpeg", "-v", "error", "-noautorotate", *pre, "-map", "0:V:0", "-an", "-sn", "-dn",
               "-frames:v", str(n), "-f", "null", "-"]
        t = time.perf_counter()
        p = sp.run(cmd, stdout=sp.DEVNULL, stderr=sp.PIPE)
        dt = time.perf_counter() - t
        out["decoder_null"][name] = {
            "rc": p.returncode,
            "seconds": round(dt, 3),
            "fps": round(n / dt, 1) if p.returncode == 0 else None,
            "stderr": p.stderr.decode(errors="replace")[:240],
        }
        print(name, out["decoder_null"][name], flush=True)
    for name, (pre, vf, pix, frame_bytes) in pipe_cases.items():
        cmd = ["ffmpeg", "-v", "error", "-noautorotate", *pre, "-map", "0:V:0", "-an", "-sn", "-dn",
               "-vf", vf, "-pix_fmt", pix, "-frames:v", str(n), "-f", "rawvideo", "pipe:1"]
        t = time.perf_counter()
        p = sp.Popen(cmd, stdout=sp.PIPE, stderr=sp.PIPE)
        total = 0
        while True:
            b = p.stdout.read(8 << 20)
            if not b:
                break
            total += len(b)
        err = p.stderr.read()
        rc = p.wait()
        dt = time.perf_counter() - t
        out["pipe"][name] = {
            "rc": rc,
            "bytes": total,
            "expected_bytes": frame_bytes * n,
            "seconds": round(dt, 3),
            "fps": round(n / dt, 1) if rc == 0 else None,
            "MBps": round(total / dt / 1e6, 1),
            "stderr": err.decode(errors="replace")[:240],
        }
        print(name, out["pipe"][name], flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
