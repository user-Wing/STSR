"""Fast PSNR-only comparison of two 10-bit P010 files (2W x 2H 4:2:0).

Default objective matches stsr_verify.py: sample-weighted PSNR over all words
(Y 4WH samples, interleaved CbCr 2WH samples). Also records plane means and per-
frame Y/C PSNR. No SSIM/cv2 dependency so threshold sweeps stay I/O-bound.
"""
import argparse
import json
import math
import sys
import numpy as np


def db(mse):
    # Exact zero MSE is deterministic anchor/full-reuse output; cap at 120 dB
    # so it does not turn the per-frame arithmetic mean into infinity.
    return min(10.0 * math.log10(1023.0 ** 2 / mse), 120.0) if mse > 0 else 120.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("test")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--frames", type=int)
    ap.add_argument("--ref-start", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    W, H = args.width, args.height
    words = W * H * 6
    luma = 4 * W * H
    nb = words * 2
    import os
    nr = os.path.getsize(args.reference) // nb
    if args.test == "-":
        if args.frames is None:
            raise SystemExit("--frames is required when test is stdin")
        nt = args.frames
    else:
        nt = os.path.getsize(args.test) // nb
    n = min(nr - args.ref_start, nt, args.frames if args.frames is not None else 10 ** 12)
    if n <= 0:
        raise SystemExit("no complete frames")
    r = np.memmap(args.reference, dtype="<u2", mode="r", shape=(nr, words))
    t = np.zeros((0, words), dtype="<u2") if args.test == "-" else np.memmap(args.test, dtype="<u2", mode="r", shape=(nt, words))
    frames = []
    sy = sc = 0.0
    ssim_placeholder = None
    for i in range(n):
        ri = (r[args.ref_start + i].astype(np.int32) >> 6)
        if args.test == "-":
            data = sys.stdin.buffer
            buf = bytearray(nb)
            pos = 0
            while pos < nb:
                chunk = data.read(nb - pos)
                if not chunk:
                    raise SystemExit(f"short stdin at frame {i}")
                buf[pos:pos + len(chunk)] = chunk
                pos += len(chunk)
            row = np.frombuffer(buf, dtype="<u2")
        else:
            row = t[i]
        ti = (row.astype(np.int32) >> 6)
        d = ri - ti
        y = d[:luma].astype(np.float32)
        c = d[luma:].astype(np.float32)
        ey = float(np.dot(y, y))
        ec = float(np.dot(c, c))
        my = ey / luma
        mc = ec / (words - luma)
        mo = (ey + ec) / words
        sy += ey
        sc += ec
        frames.append({"frame": i, "psnr_db": db(mo), "psnr_y_db": db(my), "psnr_chroma_db": db(mc), "mse": mo})
        if i + 1 == n or (i + 1) % 120 == 0:
            print(f"{i+1}/{n} overall={db((sy+sc)/(words*n)):.3f}", flush=True)
    nolo = [f["psnr_db"] for f in frames]
    exact = sum(1 for f in frames if f["mse"] == 0.0)
    summary = {
        "frames": n,
        "sample_weighting": "Y 4WH + CbCr 2WH words (equal YUV420 sample weighting)",
        "overall_psnr_db": db((sy + sc) / (words * n)),
        "mean_frame_psnr_db": float(np.mean(nolo)),
        "min_frame_psnr_db": float(np.min(nolo)),
        "max_frame_psnr_db": float(np.max(nolo)),
        "mean_y_psnr_db": float(np.mean([f["psnr_y_db"] for f in frames])),
        "mean_chroma_psnr_db": float(np.mean([f["psnr_chroma_db"] for f in frames])),
        "frames_below_30db": sum(p < 30 for p in nolo),
        "frames_below_40db": sum(p < 40 for p in nolo),
        "exact_zero_mse_frames": exact,
        "ms_y_share": sy / (sy + sc) if sy + sc > 0 else 1.0,
        "ms_chroma_share": sc / (sy + sc) if sy + sc > 0 else 0.0,
        "weighted_mse_chroma_share": sc / (sy + sc) if sy + sc > 0 else 0.0,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "frames": frames}, f)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
