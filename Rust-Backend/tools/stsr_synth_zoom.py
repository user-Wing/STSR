"""Build a synthetic continuous 2x zoom clip from one decoded Liz frame.
Frames are bilinearly resampled from the anchor at forward zoom s(t) = 2^(t/(N-1)).
The final frame maps target input pixel centers to anchor at exactly a=0.500.
Raw source/output is planar YUV444P16LE to match the backend Decoder.
"""
import argparse, subprocess as sp, numpy as np, os, math, time

FF = r'C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\ffmpeg.exe'
SRC = r'F:\Media\4K电影+电视剧\！VCB-Backup\[Airota&VCB-Studio] Liz to Aoi Tori [Ma10p_1080p]\[Airota&VCB-Studio] Liz to Aoi Tori [Ma10p_1080p][x265_flac].mkv'
W, H = 1920, 1080


def load_anchor():
    vf = 'zscale=matrixin=709:matrix=709:range=limited,format=yuv444p16le,setparams=range=limited:colorspace=bt709:color_trc=bt709:color_primaries=bt709'
    cmd = [FF, '-nostdin', '-v', 'error', '-ss', '4424', '-i', SRC, '-frames:v', '1', '-vf', vf,
           '-f', 'rawvideo', '-pix_fmt', 'yuv444p16le', 'pipe:1']
    raw = sp.run(cmd, check=True, capture_output=True).stdout
    assert len(raw) == 3 * W * H * 2, len(raw)
    return np.frombuffer(raw, np.uint16).reshape(3, H, W).astype(np.float32)


def axes(scale):
    # WarpSpec uses width/2,height/2 as the center for input pixels.
    cx, cy = W * 0.5, H * 0.5
    x = np.arange(W, dtype=np.float32) / scale + cx * (1.0 - 1.0 / scale)
    y = np.arange(H, dtype=np.float32) / scale + cy * (1.0 - 1.0 / scale)
    x0 = np.floor(x).astype(np.int32); x1 = np.minimum(x0 + 1, W - 1)
    y0 = np.floor(y).astype(np.int32); y1 = np.minimum(y0 + 1, H - 1)
    wx = (x - x0)[None, :]; wy = (y - y0)[:, None]
    return x0, x1, y0, y1, wx, wy


def sample(plane, axes):
    x0, x1, y0, y1, wx, wy = axes
    tmp = plane[:, x0] * (1.0 - wx) + plane[:, x1] * wx
    return tmp[y0, :] * (1.0 - wy) + tmp[y1, :] * wy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=40)
    ap.add_argument('--out', default=r'D:\stsr_synth\zoom_synth.mkv')
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--normalize-mean', action='store_true')
    args = ap.parse_args()
    anchor = load_anchor()
    n = args.frames
    prev = None; vals = []
    means = []
    enc = None
    if not args.check_only:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        enc = sp.Popen([FF, '-y', '-nostdin', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv444p16le',
                        '-s', f'{W}x{H}', '-r', '24000/1001', '-i', 'pipe:0', '-c:v', 'ffv1', '-level', '3',
                        '-pix_fmt', 'yuv444p16le', '-colorspace', 'bt709', '-color_primaries', 'bt709',
                        '-color_trc', 'bt709', '-color_range', 'tv', args.out], stdin=sp.PIPE)
    for t in range(n):
        # Linear inverse scale (constant pixel displacement across the image)
        # keeps adjacent PSNR nearly uniform so every step stays in the drift band.
        inv = 1.0 - 0.5 * t / max(1, n - 1)
        s = 1.0 / inv
        ax = axes(s)
        if t == 0:
            cur = anchor
        else:
            cur = np.stack([sample(anchor[p], ax) for p in range(3)])
        if args.normalize_mean:
            raw = cur[0]
            delta = float(anchor[0].mean() - raw.mean())
            cur = cur.copy()
            cur[0] += delta
        # simulate uint16 quantization before measuring adjacency
        q = np.clip(np.rint(cur), 0, 65535).astype(np.uint16)
        # Match the STSR window planner's limited-range 64..940 -> 0..1023 luma.
        y = (((q[0] >> 6).astype(np.int32) - 64) * 1023 + 438) / 876.0
        y = np.clip(y, 0, 1023).astype(np.float32)
        means.append(float(y.mean()))
        if prev is not None:
            mse = np.mean((y - prev) ** 2, dtype=np.float64)
            vals.append(10 * math.log10(1023.0 ** 2 / max(mse, 1e-12)))
        prev = y
        if enc is not None:
            enc.stdin.write(q.tobytes())
            if t % 10 == 0:
                print('frame', t, 'scale', round(s, 5), 'adj_psnr', round(vals[-1], 2) if vals else None, flush=True)
    if enc is not None:
        enc.stdin.close(); rc = enc.wait(); print('encoder rc', rc, args.out, os.path.getsize(args.out))
    a = np.array(vals)
    print('frames', n, 'adj min/mean/max', round(a.min(), 2), round(a.mean(), 2), round(a.max(), 2),
          'band[34,46]', round(np.mean((a >= 34) & (a <= 46)), 3))
    md = np.abs(np.diff(means))
    excursion = max(abs(means[-1] - means[0]), float(md.max()) * 2.0) if len(means) > 1 else 0.0
    print('backend_luma_mean_excursion', round(excursion, 3))


if __name__ == '__main__':
    main()
