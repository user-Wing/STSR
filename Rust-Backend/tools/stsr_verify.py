"""Compare raw 10-bit P010 RealESR outputs before any lossy encode.

Both files are little-endian P010: 10-bit codes left-aligned in 16-bit words,
2x2 output dimensions from the source, luma plane then interleaved CbCr.
PSNR is sample-weighted over luma+chroma words; SSIM is computed on luma in
the 10-bit code domain with an 11x11 Gaussian window (sigma 1.5).
"""
import argparse
import csv
import json
import math
from pathlib import Path
import cv2
import numpy as np


def ssim_luma(a: np.ndarray, b: np.ndarray) -> float:
    x = a.astype(np.float32) / 1023.0
    y = b.astype(np.float32) / 1023.0
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
    mu_xx = mu_x * mu_x
    mu_yy = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sig_xx = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_xx
    sig_yy = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_yy
    sig_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy
    num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
    den = (mu_xx + mu_yy + c1) * (sig_xx + sig_yy + c2)
    return float(np.mean(num / den))


def psnr(mse: float) -> float:
    return 10.0 * math.log10((1023.0 ** 2) / mse) if mse > 0 else float("inf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--test", required=True, type=Path)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--frames", type=int)
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--out-csv", type=Path)
    args = ap.parse_args()
    W, H = args.width, args.height
    # P010 2x output: 2W*2H luma uint16 (4WH words), then 2W*H
    # interleaved CbCr uint16 (2WH words): total 6WH words = 12WH bytes.
    words = W * H * 6
    ref_size = args.reference.stat().st_size
    test_size = args.test.stat().st_size
    if ref_size % (words * 2) or test_size % (words * 2):
        raise SystemExit("P010 size is not an integer number of frames")
    rf = ref_size // (words * 2)
    tf = test_size // (words * 2)
    n = min(rf, tf)
    if args.frames is not None:
        n = min(n, args.frames)
    if n <= 0:
        raise SystemExit("No complete frames to compare")
    ref = np.memmap(args.reference, dtype="<u2", mode="r", shape=(n, words))
    test = np.memmap(args.test, dtype="<u2", mode="r", shape=(n, words))
    luma_words = (2 * W) * (2 * H)
    rows = []
    total_sse = 0.0
    total_n = 0
    ssims = []
    psnrs = []
    for i in range(n):
        # Codes are high-aligned 10-bit words. Compare decoded word values so
        # unused low bits (always zero for P01010) cannot inflate the metric.
        r = (ref[i].astype(np.int32) >> 6)
        t = (test[i].astype(np.int32) >> 6)
        d = (r - t).astype(np.float64)
        sse = float(np.dot(d, d))
        mse = sse / words
        lp = float(np.dot(d[:luma_words], d[:luma_words])) / luma_words
        cp = float(np.dot(d[luma_words:], d[luma_words:])) / (words - luma_words)
        y_ref = r[:luma_words].astype(np.uint16).reshape(2 * H, 2 * W)
        y_test = t[:luma_words].astype(np.uint16).reshape(2 * H, 2 * W)
        s = ssim_luma(y_ref, y_test)
        row = {
            "frame": i,
            "psnr_db": psnr(mse),
            "psnr_y_db": psnr(lp),
            "psnr_chroma_db": psnr(cp),
            "ssim_y": s,
            "mse": mse,
            "max_abs": int(np.max(np.abs(d))),
        }
        rows.append(row)
        total_sse += sse
        total_n += words
        ssims.append(s)
        psnrs.append(row["psnr_db"])
        if (i + 1) % 32 == 0 or i + 1 == n:
            print(f"{i + 1}/{n} overall={psnr(total_sse / total_n):.3f} dB "
                  f"mean_ssim={np.mean(ssims):.6f}", flush=True)
    summary = {
        "reference": str(args.reference.resolve()),
        "test": str(args.test.resolve()),
        "frames": n,
        "width": 2 * W,
        "height": 2 * H,
        "sample_words_per_frame": words,
        "overall_psnr_db": psnr(total_sse / total_n),
        "mean_frame_psnr_db": float(np.mean(psnrs)),
        "min_frame_psnr_db": float(np.min(psnrs)),
        "max_frame_psnr_db": float(np.max(psnrs)),
        "frames_below_60db": int(sum(1 for p in psnrs if p < 60.0)),
        "mean_ssim_y": float(np.mean(ssims)),
        "min_ssim_y": float(np.min(ssims)),
        "max_ssim_y": float(np.max(ssims)),
        "ssim_method": "luma 10-bit/1023, Gaussian 11x11 sigma=1.5, C1=0.0001, C2=0.0009",
        "psnr_peak": 1023.0,
    }
    print(json.dumps(summary, indent=2))
    if args.out_json:
        args.out_json.write_text(json.dumps({"summary": summary, "frames": rows}, indent=2), encoding="utf-8")
    if args.out_csv:
        with args.out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
