"""Reproduce STSR speed and optional pre-encode quality on the fixed clip.

Only the backend processing chain is measured: output goes to the null device
(DEVNULL) for speed runs, never to an AV1/software encoder. With --quality the
two lossless P010 test files are written temporarily, compared, and deleted.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

CLIP = Path(r"C:\Private\ffmpeg-native\deps-full\AV2\SVT-AV2-Media\Original-MKV\1080p-2D.mkv")
MODEL = Path(r"C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer\models\PTH\realesr-animevideov3.pth")


def run(cmd, **kw):
    t = time.perf_counter()
    p = sp.run(cmd, stdout=sp.DEVNULL, stderr=sp.PIPE, **kw)
    wall = time.perf_counter() - t
    if p.returncode:
        raise RuntimeError(f"exit {p.returncode}: {' '.join(map(str, cmd))}\n{p.stderr.decode(errors='replace')}")
    return wall, p.stderr.decode(errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="target/release/enhance.exe")
    ap.add_argument("--input", default=str(CLIP))
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--workdir", default="runs/stsr_v2/repro")
    ap.add_argument("--frames", type=int, default=383)
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--threshold", type=float, default=24.0)
    ap.add_argument("--motion-radius", type=int, default=24)
    ap.add_argument("--warp-interval", type=int, default=47)
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--quality", action="store_true")
    args = ap.parse_args()
    exe = str(Path(args.exe).resolve())
    work = Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)
    common = [exe, "--input", args.input, "--model", args.model, "--scale", "2", "--depth", "10", "--p010"]
    report = {}

    if not args.skip_baselines:
        for tile, n in ((64, 4), (128, 6)):
            wall, err = run(common + ["--tile", str(tile), "--frames", str(n)])
            report[f"baseline_tile{tile}"] = {"frames": n, "wall_secs": wall, "fps": n / wall}
            print(f"baseline tile{tile}: {n} frames {wall:.3f}s {n / wall:.4f} fps", flush=True)

    plan = work / "plan.json"
    base = common + ["--stsr", "--stsr-block", str(args.block), "--stsr-threshold", str(args.threshold),
                     "--stsr-motion-radius", str(args.motion_radius),
                     "--stsr-warp-interval", str(args.warp_interval)]
    if args.frames != 383:
        base += ["--frames", str(args.frames)]
    plan_wall, plan_err = run(base + ["--stsr-plan-only", "--stsr-plan-out", str(plan)])
    report["preprocess"] = {"secs": plan_wall, "log": plan_err.strip().splitlines()[-2:]}
    print(plan_err.strip().splitlines()[-2], flush=True)

    r1 = work / "bench_noreuse.json"
    first_base = common + ["--stsr", "--stsr-no-reuse", "--stsr-block", str(args.block),
                           "--stsr-threshold", str(args.threshold),
                           "--stsr-motion-radius", str(args.motion_radius),
                           "--stsr-warp-interval", str(args.warp_interval),
                           "--frames", "24"]
    wall, err = run(first_base + ["--stsr-report", str(r1)])
    d = json.loads(r1.read_text())
    report["first_stage_no_reuse_24f"] = {
        "wall_secs": wall, "end_to_end_fps": d["end_to_end_fps"], "stage2_fps": d["stage2_fps"],
        "gpu_wait_secs": d["gpu_wait_secs"], "preprocess_secs": d["preprocess_secs"],
    }
    print(f"first-stage no-reuse: 24 frames {wall:.3f}s {24 / wall:.4f} fps (stage2 {d['stage2_fps']:.4f})", flush=True)

    final_report = work / "final_report.json"
    wall, err = run(base + ["--stsr-report", str(final_report)])
    d = json.loads(final_report.read_text())
    report["final_integrated_devnull"] = {
        "wall_secs": wall, "frames": d["frames"], "end_to_end_fps": d["end_to_end_fps"],
        "stage2_fps": d["stage2_fps"], "preprocess_secs": d["preprocess_secs"],
        "processing_secs": d["processing_secs"], "engine_init_secs": d["engine_init_secs"],
        "reuse_hit_rate": d["reuse_hit_rate"], "canonical_frames": d["canonical_frames"],
        "full_reuse_frames": d["full_reuse_frames"], "warp_frames": d["warp_frames"],
        "compute_frames": d["compute_frames"], "physical_work_fraction": d["physical_work_fraction"],
        "gpu_wait_secs": d["gpu_wait_secs"], "decode_thread_secs": d["decode_thread_secs"],
        "upload_secs": d["upload_secs"], "record_submit_secs": d["record_submit_secs"],
        "frame_archive_copy_secs": d["frame_archive_copy_secs"], "assembler_copy_secs": d["assembler_copy_secs"],
        "writer_secs": d["writer_secs"], "overlap_jobs": d["overlap_jobs"],
        "overlap_cpu_prep_secs": d["overlap_cpu_prep_secs"], "compute_rects": d["compute_rects"],
    }
    t64 = report.get("baseline_tile64", {}).get("fps")
    if t64:
        report["speedup_vs_baseline_tile64_e2e"] = d["end_to_end_fps"] / t64
        report["speedup_vs_baseline_tile64_stage2"] = d["stage2_fps"] / t64
    print(f"final: {d['frames']} frames wall {wall:.3f}s e2e {d['end_to_end_fps']:.4f} fps "
          f"stage2 {d['stage2_fps']:.4f} fps reuse {100 * d['reuse_hit_rate']:.3f}%", flush=True)

    if args.quality:
        ref = work / "reference_baseline.p010"
        test = work / "test_stsr.p010"
        try:
            print("generating per-frame non-reuse P010 reference (lossless, temporary)...", flush=True)
            with ref.open("wb") as f:
                p = sp.run(common + ["--frames", str(args.frames)], stdout=f, stderr=sp.PIPE)
            if p.returncode:
                raise RuntimeError(p.stderr.decode(errors="replace"))
            print("generating STSR P010 test (lossless, temporary)...", flush=True)
            run_with_out = [exe, "--input", args.input, "--model", args.model, "--scale", "2",
                            "--depth", "10", "--p010", "--stsr", "--stsr-block", str(args.block),
                            "--stsr-threshold", str(args.threshold),
                            "--stsr-motion-radius", str(args.motion_radius),
                            "--stsr-warp-interval", str(args.warp_interval),
                            "--stsr-plan-in", str(plan), "--frames", str(args.frames)]
            with test.open("wb") as f:
                p = sp.run(run_with_out, stdout=f, stderr=sp.PIPE)
            if p.returncode:
                raise RuntimeError(p.stderr.decode(errors="replace"))
            verify = Path(__file__).with_name("stsr_verify.py")
            out_json = work / "quality.json"
            out_csv = work / "quality.csv"
            p = sp.run([sys.executable, "-B", str(verify), "--reference", str(ref), "--test", str(test),
                        "--frames", str(args.frames), "--out-json", str(out_json), "--out-csv", str(out_csv)])
            if p.returncode:
                raise RuntimeError("stsr_verify.py failed")
            q = json.loads(out_json.read_text())["summary"]
            report["quality_vs_per_frame_non_reuse"] = q
        finally:
            # The user explicitly requires deleting large lossless test files.
            for f in (ref, test):
                if f.exists():
                    f.unlink()
            print("temporary lossless P010 files deleted", flush=True)

    (work / "bench_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
