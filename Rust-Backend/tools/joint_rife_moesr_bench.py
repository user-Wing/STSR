#!/usr/bin/env python3
"""Strict RIFE 4.26 Heavy + MoeSR-50K baseline and joint-pipeline benchmark.

Baseline is deliberately not a reuse run:
  1. native Vulkan RIFE 4.26 Heavy evaluates every inserted frame (--rife-vk,
     no --rife-reuse), emitting 10-bit-in-16-bit YUV444 Y4M;
  2. MoeSR-50K evaluates every 4K frame (--stsr-no-reuse) into P010.

The joint mode streams RIFE stdout directly into STSR, optionally uses the
same-parity temporal reference planner (--stsr-rife-parity), and can pace the
result at 48 fps.  score compares two P010 files with the Vulkan YUV420 PSNR
program and VMAFx using vmaf_v1.0.16_1d5h_2160.json.  All passes accept an
--out-dir and keep their JSON reports/logs next to the result.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SR_ROOT = HERE.parent
DEFAULT_ENV = {
    "FREEUI_FFMPEG_DIR": r"C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer\bin\ffmpeg",
}


def runtime_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("FREEUI_FFMPEG_DIR", DEFAULT_ENV["FREEUI_FFMPEG_DIR"])
    env.setdefault("STSR_FFMPEG_DIR", env["FREEUI_FFMPEG_DIR"])
    env.setdefault("STSR_FFDEC", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    if extra:
        env.update(extra)
    return env


def run_logged(name: str, cmd: list[str], out_path: Path | None, log_path: Path,
               env: dict[str, str]) -> tuple[int, float]:
    t0 = time.perf_counter()
    if out_path is None:
        with log_path.open("wb") as err:
            rc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=err, env=env).returncode
    else:
        with out_path.open("wb") as out, log_path.open("wb") as err:
            rc = subprocess.run(cmd, stdout=out, stderr=err, env=env).returncode
    dt = time.perf_counter() - t0
    print(json.dumps({"stage": name, "returncode": rc, "seconds": round(dt, 3),
                      "output_bytes": out_path.stat().st_size if out_path and out_path.exists() else None},
                     ensure_ascii=False), flush=True)
    if rc:
        tail = log_path.read_text(errors="replace")[-4000:]
        raise SystemExit(f"{name} failed rc={rc}\n{tail}")
    return rc, dt


def baseline(a: argparse.Namespace) -> Path:
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    y4m = out / f"{a.label}_rife_full_{a.frames}.y4m"
    rife_report = out / f"{a.label}_rife_full_{a.frames}.json"
    payload = a.width * a.height * 6
    if not y4m.exists() or y4m.stat().st_size <= a.frames * (6 + payload):
        cmd = [a.rife_exe, "--input", a.input, "--seek", str(a.seek), "--frames", str(a.frames),
               "--rife", a.rife_model, "--factor", "2", "--scene-threshold", "0.1373",
               "--rife-vk", "--depth", "16", "--rife-reuse-report", str(rife_report)]
        run_logged("baseline_rife_full", cmd, y4m, out / f"{a.label}_rife_full.log", runtime_env())
    else:
        print(json.dumps({"stage": "baseline_rife_full", "skipped": True, "bytes": y4m.stat().st_size}))
    size = y4m.stat().st_size
    if not (a.frames * (6 + payload) < size <= a.frames * (6 + payload) + 2048):
        raise SystemExit(f"unexpected Y4M size {size}")

    p010 = out / f"{a.label}_moe_full_{a.frames}.p010"
    wanted = a.frames * a.out_w * a.out_h * 3
    if not p010.exists() or p010.stat().st_size != wanted:
        cmd = [a.sr_exe, "--input", str(y4m), "--frames", str(a.frames),
               "--model", a.model, "--scale", "2", "--depth", "10", "--p010",
               "--stsr", "--stsr-shader", a.shader, "--stsr-block", str(a.block),
               "--stsr-threshold", "28", "--stsr-refresh-psnr", "0",
               "--stsr-stream-window", "24", "--stsr-first-window", "16",
               "--stsr-no-reuse", "--stsr-decode", "software",
               "--stsr-report", str(out / f"{a.label}_moe_full_{a.frames}.json")]
        run_logged("baseline_moe_full", cmd, p010, out / f"{a.label}_moe_full.log", runtime_env())
    if p010.stat().st_size != wanted:
        raise SystemExit(f"unexpected P010 size {p010.stat().st_size} != {wanted}")
    return p010


def joint(a: argparse.Namespace) -> Path | None:
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result: Path | None = None if a.nul else out / f"{a.label}.p010"
    report = out / f"{a.label}.json"
    cmd = [a.sr_exe, "--input", a.input, "--seek", str(a.seek), "--frames", str(a.frames),
           "--rife", a.rife_model, "--factor", "2", "--scene-threshold", "0.1373",
           "--model", a.model, "--scale", "2", "--depth", "10", "--p010",
           "--stsr", "--stsr-shader", a.shader, "--stsr-block", str(a.block),
           "--stsr-threshold", str(a.threshold), "--stsr-refresh-psnr", "0",
           "--stsr-stream-window", str(a.window), "--stsr-first-window", str(a.first_window),
           "--stsr-decode", "software", "--rife-combo", "--rife-combo-exe", a.rife_exe,
           "--stsr-report", str(report)]
    if a.parity:
        cmd.append("--stsr-rife-parity")
    if a.inter:
        cmd.append("--stsr-rife-inter")
    if a.cross_window:
        cmd.append("--stsr-cross-window")
    extra: dict[str, str] = {
        "STSR_PIPE_DEPTH": str(a.pipe_depth),
        "STSR_PLAN_WORKERS": str(a.plan_workers),
    }
    if a.realtime:
        cmd += ["--stsr-realtime", "--stsr-pace-fps", str(a.fps),
                "--stsr-prebuffer-secs", str(a.prebuffer)]
        extra["STSR_BUFFER_EXTRA_SECS"] = str(a.extra_buffer_secs)
        extra["STSR_BUFFER_MAX_FRAMES"] = str(a.buffer_max_frames)
        if a.live_trace:
            extra["STSR_LIVE_TRACE"] = "1"
    if a.live_trace:
        extra["STSR_LIVE_TRACE"] = "1"
    if a.merge_pct:
        extra["STSR_MERGE_PCT"] = str(a.merge_pct)
    if a.merge_gap:
        extra["STSR_MERGE_GAP"] = str(a.merge_gap)
    run_logged("joint", cmd, result, out / f"{a.label}.log", runtime_env(extra))
    if result is not None:
        wanted = a.frames * a.out_w * a.out_h * 3
        if result.stat().st_size != wanted:
            raise SystemExit(f"unexpected joint P010 size {result.stat().st_size} != {wanted}")
    return result


def score(a: argparse.Namespace) -> dict:
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    psnr_path = out / f"{a.label}_psnr.json"
    vmaf_path = out / f"{a.label}_vmafx.json"
    env = runtime_env()
    cmd = [a.psnr_exe, a.reference, a.distorted, str(a.out_w), str(a.out_h), str(a.frames), str(psnr_path)]
    run_logged("psnr_gpu", cmd, None, out / f"{a.label}_psnr.log", env)
    cmd = [sys.executable, "-B", str(HERE / "stsr_vmafx.py"), a.reference, a.distorted,
           "--threads", str(a.vmaf_threads), "--out", str(vmaf_path)]
    run_logged("vmafx", cmd, None, out / f"{a.label}_vmafx.log", env)
    p = json.loads(psnr_path.read_text(encoding="utf-8"))
    v = json.loads(vmaf_path.read_text(encoding="utf-8"))
    frames = p["frames"]
    vm = v["frame_metrics"]
    def report_db(value):
        return "+inf" if math.isinf(value) else round(value, 4)

    parts = {}
    for name, selector in (("all", lambda i: True), ("orig_even", lambda i: i % 2 == 0),
                           ("inserted_odd", lambda i: i % 2 == 1)):
        idx = [i for i in range(a.frames) if selector(i)]
        mse = sum(frames[i]["mse"] for i in idx) / max(len(idx), 1)
        # psnr_gpu's mse is sample-weighted full-range 10-bit MSE.
        overall = 10.0 * math.log10((1023.0 ** 2) / mse) if mse > 0 else math.inf
        ps = [float(frames[i]["psnr_db"]) if frames[i]["mse"] else math.inf for i in idx]
        vals = [vm[i]["vmaf"] for i in idx]
        parts[name] = {
            "frames": len(idx),
            "psnr_overall_db": report_db(overall),
            "psnr_mean_frame_db": report_db(sum(ps) / len(ps)),
            "psnr_min_frame_db": report_db(min(ps)),
            "vmaf_mean": round(sum(vals) / max(len(vals), 1), 4),
            "vmaf_harmonic": round(len(vals) / sum(1.0 / max(x, 1e-9) for x in vals), 4) if vals else 0.0,
            "vmaf_min": round(min(vals), 4) if vals else 0.0,
            "vmaf_below_95": sum(x < 95 for x in vals),
        }
    summary = {"model": v["model"], "backend": p["summary"]["backend"], "by_parity": parts}
    summary_path = out / f"{a.label}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out-dir", required=True)
    p.add_argument("--label", default="liz")
    p.add_argument("--input", required=True)
    p.add_argument("--seek", type=float, default=4424.0)
    p.add_argument("--frames", type=int, default=2880)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--out-w", type=int, default=3840)
    p.add_argument("--out-h", type=int, default=2160)
    p.add_argument("--rife-exe", required=True)
    p.add_argument("--sr-exe", required=True)
    p.add_argument("--rife-model", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--shader", required=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("baseline")
    add_common(b)
    b.add_argument("--block", type=int, default=64)
    b.set_defaults(func=baseline)
    j = sub.add_parser("joint")
    add_common(j)
    j.add_argument("--threshold", type=float, default=38.0)
    j.add_argument("--block", type=int, default=64)
    j.add_argument("--window", type=int, default=24)
    j.add_argument("--first-window", type=int, default=16)
    j.add_argument("--parity", action="store_true", default=True)
    j.add_argument("--no-parity", dest="parity", action="store_false")
    j.add_argument("--inter", action="store_true")
    j.add_argument("--cross-window", action="store_true", default=True)
    j.add_argument("--pipe-depth", type=int, default=1)
    j.add_argument("--plan-workers", type=int, default=8)
    j.add_argument("--realtime", action="store_true")
    j.add_argument("--fps", type=float, default=48.0)
    j.add_argument("--prebuffer", type=float, default=8.0)
    j.add_argument("--extra-buffer-secs", type=float, default=2.0)
    j.add_argument("--buffer-max-frames", type=int, default=576)
    j.add_argument("--nul", action="store_true")
    j.add_argument("--live-trace", action="store_true")
    j.add_argument("--merge-pct", type=int, default=0)
    j.add_argument("--merge-gap", type=int, default=0)
    j.set_defaults(func=joint)
    s = sub.add_parser("score")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--label", default="liz")
    s.add_argument("--reference", required=True)
    s.add_argument("--distorted", required=True)
    s.add_argument("--frames", type=int, required=True)
    s.add_argument("--out-w", type=int, default=3840)
    s.add_argument("--out-h", type=int, default=2160)
    s.add_argument("--psnr-exe", required=True)
    s.add_argument("--vmaf-threads", type=int, default=12)
    s.set_defaults(func=score)
    a = p.parse_args()
    result = a.func(a)
    if isinstance(result, Path):
        print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
