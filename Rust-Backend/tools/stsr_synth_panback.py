"""Generate a short single-shot synthetic pan-away/pan-back clip.
Every frame is a horizontal cyclic shift of the same decoded anchor frame;
the camera moves right for half the clip and returns to the start position.
Used to exercise non-causal cross-frame references including future roots.
"""
import os, sys, subprocess as sp, numpy as np
from stsr_synth_zoom import load_anchor, FF, W, H
N = int(sys.argv[1]) if len(sys.argv) > 1 else 96
out = sys.argv[2] if len(sys.argv) > 2 else r'D:\stsr_synth\panback.mkv'
step = int(sys.argv[3]) if len(sys.argv) > 3 else 3
os.makedirs(os.path.dirname(out), exist_ok=True)
anchor = load_anchor().astype(np.uint16)
enc = sp.Popen([FF, '-y', '-nostdin', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'yuv444p16le',
                '-s', f'{W}x{H}', '-r', '24000/1001', '-i', 'pipe:0', '-c:v', 'ffv1', '-level', '3',
                '-pix_fmt', 'yuv444p16le', '-colorspace', 'bt709', '-color_primaries', 'bt709',
                '-color_trc', 'bt709', '-color_range', 'tv', out], stdin=sp.PIPE)
for t in range(N):
    dx = step * min(t, N - 1 - t)
    frames = np.roll(anchor, dx, axis=2)
    enc.stdin.write(frames.tobytes())
    if t % 12 == 0:
        print('frame', t, 'shift', dx, flush=True)
enc.stdin.close()
print('rc', enc.wait(), out, os.path.getsize(out))
