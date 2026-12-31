#!/usr/bin/env python3
"""Sequential RIFE 4.26 Heavy -> STSR RealESR combo baseline.

This prototype writes a lossless 1080p48 Y4M between the two existing engines.
It measures the stacked pipeline and the STSR realtime stage separately; it does
not yet overlap both stages or share their internal reuse state.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--rife-exe", required=True)
    p.add_argument("--sr-exe", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--rife-model", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--seek", type=float, default=4424.0)
    p.add_argument("--source-frames", type=int, default=168)
    p.add_argument("--fps", type=float, default=48.0)
    p.add_argument("--preload", type=float, default=6.0)
    p.add_argument("--block", type=int, default=32)
    p.add_argument("--threshold", type=float, default=34.0)
    p.add_argument("--window", type=int, default=24)
    p.add_argument("--hybrid-shader")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--keep-y4m", action="store_true")
    a = p.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rife_json = out_dir / f"{a.label}.rife.json"
    sr_json = out_dir / f"{a.label}.stsr.json"
    y4m = out_dir / f"{a.label}.y4m"
    output_frames = a.source_frames * 2

    rife_cmd = [
        a.rife_exe,
        "--input", a.input,
        "--seek", str(a.seek),
        "--frames", str(output_frames),
        "--rife", a.rife_model,
        "--factor", "2",
        "--scene-threshold", "0.1373",
        "--rife-reuse",
        "--rife-vk",
        "--rife-reuse-block", "32",
        "--rife-reuse-threshold", "2.0",
        "--rife-reuse-halo", "16",
        "--depth", "10",
        "--rife-reuse-report", str(rife_json),
    ]
    rife_err = out_dir / f"{a.label}.rife.log"
    t0 = time.perf_counter()
    with y4m.open("wb") as dst, rife_err.open("wb") as err:
        r = subprocess.run(rife_cmd, stdout=dst, stderr=err)
    rife_wall = time.perf_counter() - t0
    if r.returncode != 0:
        raise SystemExit(f"RIFE stage failed ({r.returncode}); see {rife_err}")

    sr_cmd = [
        a.sr_exe,
        "--input", str(y4m),
        "--seek", "0",
        "--frames", str(output_frames),
        "--model", a.model,
        "--scale", "2",
        "--depth", "10",
        "--p010",
        "--stsr",
        "--stsr-block", str(a.block),
        "--stsr-threshold", str(a.threshold),
        "--stsr-refresh-psnr", "0",
        "--stsr-stream-window", str(a.window),
        "--stsr-first-window", str(a.window),
        "--stsr-cross-window",
        "--stsr-decode", "software",
        "--stsr-pace-fps", str(a.fps),
        "--stsr-realtime",
        "--stsr-prebuffer-secs", str(a.preload),
        "--stsr-report", str(sr_json),
    ]
    env = os.environ.copy()
    if a.hybrid_shader:
        sr_cmd += ["--stsr-hybrid-shader", a.hybrid_shader]
        env.setdefault("STSR_HYBRID_POLICY", "dynamic")
        env.setdefault("STSR_HYBRID_TRACE", "1")
    sr_err = out_dir / f"{a.label}.stsr.log"
    t1 = time.perf_counter()
    with sr_err.open("wb") as err:
        s = subprocess.run(sr_cmd, stdout=subprocess.DEVNULL, stderr=err, env=env)
    sr_wall = time.perf_counter() - t1
    if not a.keep_y4m:
        try:
            y4m.unlink()
        except OSError:
            pass
    if s.returncode != 0:
        raise SystemExit(f"STSR stage failed ({s.returncode}); see {sr_err}")

    rj = json.loads(rife_json.read_text(encoding="utf-8"))
    sj = json.loads(sr_json.read_text(encoding="utf-8"))
    summary = {
        "label": a.label,
        "mode": "sequential_rife_reuse_then_stsr_realtime_no_shared_reuse",
        "source_frames": a.source_frames,
        "output_frames": output_frames,
        "output_fps": a.fps,
        "playback_secs": output_frames / a.fps,
        "rife_wall_secs": round(rife_wall, 3),
        "rife_output_fps": round(output_frames / max(rife_wall, 1e-9), 2),
        "rife_report": str(rife_json),
        "rife_summary_times": rj.get("times", {}),
        "stsr_wall_secs": round(sr_wall, 3),
        "stsr_preload_actual_secs": round(sj["preload_actual_secs"], 3),
        "stsr_start_latency_secs": round(sj["pace_start_latency_secs"], 3),
        "stsr_deadline_misses": sj["pace_deadline_misses"],
        "stsr_max_delivery_late_ms": round(sj["pace_max_delivery_late_ms"], 3),
        "stsr_mean_interval_ms": round(
            1000.0 * sj["pace_delivery_span_secs"] / max(sj["pace_frames"] - 1, 1), 3
        ),
        "stsr_compute_frames": sj["compute_frames"],
        "stsr_anchor_frames": sj["anchor_frames"],
        "stsr_hybrid_frames": sj.get("hybrid_frames", 0),
        "stsr_real_esr_compute_frame_coverage": sj.get("real_esr_compute_frame_coverage", 1.0),
        "sequential_total_wall_secs": round(rife_wall + sr_wall, 3),
        "sequential_effective_fps": round(
            output_frames / max(rife_wall + sr_wall, 1e-9), 2
        ),
        "stsr_report": str(sr_json),
        "stsr_log": str(sr_err),
    }
    summary_path = out_dir / f"{a.label}.summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
