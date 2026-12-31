#!/usr/bin/env python3
"""Run one paced STSR realtime measurement and save its report + summary."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

try:
    import psutil
except ImportError:  # optional: measurements still work without contention tracking
    psutil = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--exe", default="target/release/enhance.exe")
    p.add_argument("--input", required=True)
    p.add_argument("--model")
    p.add_argument("--shader")
    p.add_argument("--hybrid-shader")
    p.add_argument("--seek", type=float, default=0.0)
    p.add_argument("--frames", type=int, default=720)
    p.add_argument("--fps", type=float, default=48.0)
    p.add_argument("--preload", type=float, default=6.0)
    p.add_argument("--block", type=int, default=32)
    p.add_argument("--threshold", type=float, default=34.0)
    p.add_argument("--window", type=int, default=24)
    p.add_argument("--first-window", type=int, default=24)
    p.add_argument("--no-cross-window", action="store_true")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--require-quiet", action="store_true")
    p.add_argument("--quiet-timeout-secs", type=float, default=180.0)
    return p.parse_args()


def foreign_contenders(own_pid: int | None, since_epoch: float) -> list[int]:
    if psutil is None:
        return []
    found = []
    for proc in psutil.process_iter(["pid", "name"]):
        if proc.info["pid"] in {own_pid, os.getpid(), os.getppid()}:
            continue
        name = (proc.info.get("name") or "").lower()
        if name in {"enhance", "enhance.exe"}:
            found.append(proc.info["pid"])
        elif name in {"ffmpeg", "ffmpeg.exe", "python", "python.exe", "pythonw", "pythonw.exe"}:
            try:
                if proc.create_time() >= since_epoch:
                    found.append(proc.info["pid"])
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    return sorted(found)


def wait_quiet(timeout: float) -> list[int]:
    started = time.perf_counter()
    quiet_since: float | None = None
    while time.perf_counter() - started < timeout:
        busy = foreign_contenders(None, time.time() - 300.0)
        now = time.perf_counter()
        if busy:
            quiet_since = None
        elif quiet_since is None:
            quiet_since = now
        elif now - quiet_since >= 1.5:
            return []
        time.sleep(0.25)
    return foreign_contenders(None, time.time() - 300.0)


def main() -> int:
    a = parse_args()
    if not a.model and not a.shader:
        raise SystemExit("one of --model or --shader is required")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = out_dir / f"{a.label}.json"
    stderr = out_dir / f"{a.label}.stderr.log"
    cmd = [
        a.exe,
        "--input", a.input,
        "--seek", str(a.seek),
        "--frames", str(a.frames),
        "--scale", "2",
        "--depth", "10",
        "--p010",
        "--stsr",
        "--stsr-block", str(a.block),
        "--stsr-threshold", str(a.threshold),
        "--stsr-refresh-psnr", "0",
        "--stsr-stream-window", str(a.window),
        "--stsr-first-window", str(a.first_window),
        "--stsr-decode", "software",
        "--stsr-pace-fps", str(a.fps),
        "--stsr-realtime",
        "--stsr-prebuffer-secs", str(a.preload),
        "--stsr-report", str(report),
    ]
    if a.model:
        cmd += ["--model", a.model]
    if a.shader:
        cmd += ["--stsr-shader", a.shader]
    if a.hybrid_shader:
        cmd += ["--stsr-hybrid-shader", a.hybrid_shader]
    if not a.no_cross_window:
        cmd += ["--stsr-cross-window"]
    env = os.environ.copy()
    for item in a.env:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"bad --env {item!r}; expected KEY=VALUE")
        env[key] = value
    if a.require_quiet:
        busy = wait_quiet(a.quiet_timeout_secs)
        if busy:
            print(json.dumps({"label": a.label, "error": "GPU busy", "foreign_pids": busy}))
            return 75
    started = time.perf_counter()
    started_epoch = time.time()
    contended_by: set[int] = set()
    with stderr.open("wb") as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=err, env=env)
        while proc.poll() is None:
            contended_by.update(foreign_contenders(proc.pid, started_epoch - 2.0))
            time.sleep(0.2)
        returncode = proc.returncode
    wall = time.perf_counter() - started
    if returncode != 0:
        sys.stderr.write(stderr.read_text(encoding="utf-8", errors="replace")[-2000:])
        return returncode
    data = json.loads(report.read_text(encoding="utf-8"))
    rt = data.get("realtime", {})
    summary = {
        "label": a.label,
        "wall_secs": round(wall, 3),
        "model": a.model,
        "shader": a.shader,
        "hybrid_shader": a.hybrid_shader,
        "seek": a.seek,
        "frames": data["frames"],
        "fps": data["pace_target_fps"],
        "preload_requested_secs": data["pace_prebuffer_secs"],
        "preload_actual_secs": round(data["preload_actual_secs"], 3),
        "preload_inventory_frames": data["preload_inventory_frames"],
        "preload_timed_out": data["preload_timed_out"],
        "start_latency_secs": round(data["pace_start_latency_secs"], 3),
        "deadline_misses": data["pace_deadline_misses"],
        "max_delivery_late_ms": round(data["pace_max_delivery_late_ms"], 3),
        "max_interval_ms": round(data["pace_max_interval_ms"], 3),
        "p99_interval_ms": round(data["pace_p99_interval_ms"], 3),
        "delivery_span_secs": round(data["pace_delivery_span_secs"], 3),
        "mean_delivery_interval_ms": round(
            1000.0 * data["pace_delivery_span_secs"]
            / max(data["pace_frames"] - 1, 1),
            3,
        ),
        "compute_frames": data["compute_frames"],
        "anchor_frames": data["anchor_frames"],
        "frame_scheduler": rt.get("frame_scheduler", False),
        "full_frame_jobs_counted": rt.get("full_frame_jobs_counted", 0),
        "full_frame_jobs_prefetched": rt.get("full_frame_jobs_prefetched", 0),
        "full_prefetch_mean_lead_frames": rt.get("full_prefetch_mean_lead_frames", 0.0),
        "full_prefetch_max_lead_frames": rt.get("full_prefetch_max_lead_frames", 0),
        "max_pending_frames": rt.get("max_pending_frames", 0),
        "shader_frames": data.get("shader_frames", 0),
        "contended_by_pids": sorted(contended_by),
        "contended": bool(contended_by),
        "report": str(report),
        "stderr": str(stderr),
    }
    (out_dir / f"{a.label}.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
