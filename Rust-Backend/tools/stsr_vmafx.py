"""Score two raw P010 4K clips with the local 3FUI VMAFx runtime.

Model selection mirrors GPUI-3FUI/src/panels/media/quality.rs::auto_model:
the reference is 3840x2160 SDR at 24000/1001 fps (<48fps), so AUTO selects
`vmaf_v1.0.16_1d5h_2160` (V1, 4K, 1.5H, non-HDR, non-HFR), not the old
vmaf_v0.6.1/vmaf_4k_v0.6.1 libvmaf models.
VMAFx raw input only accepts planar yuv420p10le, so P010 is converted to
temporary planar files with FFmpeg and deleted after scoring.
"""
import argparse
import json
import os
import shutil
import subprocess as sp
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VMAFX = ROOT / "GPUI-3FUI" / "dist" / "3fui-rs" / "tools" / "vmafx" / "vmafx-score.exe"
MODEL = ROOT / "GPUI-3FUI" / "dist" / "3fui-rs" / "tools" / "vmafx" / "models" / "vmaf_v1.0.16" / "vmaf_v1.0.16_1d5h_2160.json"


def convert(src, dst, w, h):
    sp.run([
        "ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo", "-pixel_format", "p010le",
        "-video_size", f"{w}x{h}", "-i", str(src), "-pix_fmt", "yuv420p10le",
        "-f", "rawvideo", "-y", str(dst),
    ], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("test")
    ap.add_argument("--width", type=int, default=3840)
    ap.add_argument("--height", type=int, default=2160)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tmpdir", default=r"D:\stsr_eval")
    args = ap.parse_args()
    if not VMAFX.is_file() or not MODEL.is_file():
        raise SystemExit(f"VMAFx/model missing: {VMAFX} {MODEL}")
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.tmpdir, prefix="vmafx_") as td:
        ref = Path(td) / "ref.yuv"
        dist = Path(td) / "dist.yuv"
        convert(args.reference, ref, args.width, args.height)
        convert(args.test, dist, args.width, args.height)
        raw_json = Path(td) / "vmafx_result.json"
        cmd = [
            str(VMAFX), "score", "--model", str(MODEL), "--pix-fmt", "yuv420p10le",
            "--threads", str(args.threads), "--raw", "--width", str(args.width),
            "--height", str(args.height), "--ref", str(ref), "--dist", str(dist),
            "--json", str(raw_json),
        ]
        p = sp.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise SystemExit((p.stdout + "\n" + p.stderr)[-3000:])
        data = json.loads(raw_json.read_text(encoding="utf-8"))
    frames = data.get("frames", [])
    values = [float(f.get("metrics", {}).get("vmaf", 0.0)) for f in frames]
    pooled = data.get("pooled_metrics", {}).get("vmaf", {})
    result = {
        "scorer": data.get("version"),
        "backend": data.get("backend"),
        "model": Path(data.get("model", "")).name,
        "model_selection": "AUTO: reference 3840x2160 SDR 24000/1001 (<48fps) -> V1 4K 1.5H non-HDR non-HFR",
        "frames": len(values),
        "pooled": pooled,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "below40": sum(v < 40 for v in values),
        "below60": sum(v < 60 for v in values),
        "frame_metrics": [{"frameNum": f.get("frameNum"), "vmaf": f.get("metrics", {}).get("vmaf")} for f in frames],
    }
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ["model", "frames", "pooled", "min", "max", "below40", "below60"]}))


if __name__ == "__main__":
    main()
