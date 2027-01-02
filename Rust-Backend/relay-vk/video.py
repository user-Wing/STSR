"""Offline 1080p BT.709 SDR -> 2160p12 AV1. No Python ML runtime required."""
import argparse
from contextlib import ExitStack
from fractions import Fraction
import json
from pathlib import Path
import subprocess as sp
import sys
import time


def probe(path, seek=0, limit=None):
    cmd = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_packets', '-show_entries',
           'stream=width,height,avg_frame_rate,color_space,color_range,color_transfer,color_primaries,'
           'pix_fmt,nb_read_packets,codec_name:packet=pts_time:format=start_time', '-of', 'json', path]
    data = json.loads(sp.check_output(cmd))
    # B-frame packets can be out of order or carry no display timestamp.
    start = float(data.get('format', {}).get('start_time', 0)) + seek
    pts = sorted(float(p['pts_time']) for p in data.get('packets', []) if 'pts_time' in p)
    pts = [t for t in pts if t + 1e-6 >= start][:limit]
    if not pts or (limit and len(pts) != limit):
        raise ValueError('Not enough timestamped video frames')
    return data['streams'][0], [t - pts[0] for t in pts]


def timing(pts, rate):
    # The raw RGB pipe drops PTS. Restore missing ticks on the original
    # frame grid without synthesizing frames or duplicating network inputs.
    fps = float(Fraction(rate))
    previous = -1
    terms = []
    for n, t in enumerate(pts):
        tick = round(t * fps)
        if tick <= previous or abs(tick / fps - t) > 0.0011:
            raise ValueError('Input does not follow the declared frame-rate grid')
        if tick > previous + 1:
            terms.append(f'+{tick - previous - 1}*gte(N\\,{n})')
        previous = tick
    return ',setpts=PTS' + ''.join(terms) if terms else ''


def run(args):
    if args.seek < 0 or (args.frames is not None and args.frames <= 0):
        raise ValueError('Expected a nonnegative seek and a positive frame count')
    start = time.monotonic()
    src, pts = probe(args.input, args.seek, args.frames)
    if (src['width'], src['height']) != (1920, 1080):
        raise ValueError('This preset expects 1920x1080 input')
    if src['pix_fmt'] not in {'yuv420p', 'yuv420p10le', 'yuv420p12le', 'yuv444p10le', 'yuv444p12le'}:
        raise ValueError('Expected 8/10/12-bit planar SDR YUV input')
    if (src.get('color_space', 'bt709') != 'bt709' or src.get('color_range', 'tv') != 'tv'
            or src.get('color_transfer', 'bt709') != 'bt709' or src.get('color_primaries', 'bt709') != 'bt709'):
        raise ValueError('Expected limited range BT.709 SDR')
    partial = args.output.with_suffix('.partial.mkv')
    if args.output.exists() or partial.exists() or args.output.suffix.lower() != '.mkv':
        raise ValueError('Choose a new .mkv output')
    if args.model == 'relay' and args.scale != 4:
        raise ValueError('RelayVSR supports native 4x only')
    if args.decoder and args.model != 'vovr':
        raise ValueError('--decoder requires VOVR')
    encoder = sp.check_output(['ffmpeg', '-hide_banner', '-h', 'encoder=libsvtav1'], stderr=sp.STDOUT)
    if b'yuv444p12le' not in encoder.split():
        raise RuntimeError('This FFmpeg build lacks 12-bit 4:4:4 libsvtav1 support')
    w, h = 3840 // args.scale, 2160 // args.scale
    rate = src['avg_frame_rate']
    ff = ['ffmpeg', '-hide_banner', '-loglevel', 'warning', '-nostdin', '-nostats']
    decode = [*ff, '-filter_threads', '4', '-threads', '6', '-ss', str(args.seek), '-i', args.input,
              '-map', '0:v:0', '-map_metadata', '-1', '-an', '-sn', '-vf', 'format=yuv444p16le,'
              f'scale={w}:{h}:flags=lanczos+accurate_rnd:in_color_matrix=bt709:out_range=full',
              '-fps_mode', 'passthrough', '-pix_fmt', 'rgb48le', '-threads', '2']
    if args.frames:
        decode.extend(['-frames:v', str(args.frames)])
    decode.extend(['-f', 'rawvideo', 'pipe:1'])
    infer = [args.runner, args.model, args.weights, str(w), str(h), '-', '-']
    if args.model == 'vovr':
        infer.extend([str(args.scale), str(args.tile), str(args.overlap)])
        if args.decoder:
            infer.extend(['--decoder', args.decoder])
    if args.kv8:
        infer.append('--kv8')
    if args.stsr is not None:
        infer.extend(['--stsr', str(args.stsr)])
    encode = [*ff, '-n', '-filter_threads', '4', '-f', 'rawvideo', '-video_size', '3840x2160',
              '-pixel_format', 'gbrp12le', '-framerate', rate, '-i', 'pipe:0',
              '-vf', 'zscale=rangein=full:range=limited:matrixin=gbr:matrix=709:dither=none,'
              'format=yuv444p12le,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709' + timing(pts, rate),
              '-fps_mode', 'passthrough', '-pix_fmt', '+yuv444p12le',
              '-c:v', 'libsvtav1', '-crf', '20', '-preset', str(args.preset), '-svtav1-params', 'lp=2:lookahead=4:hierarchical-levels=3',
              '-bsf:v', 'av1_metadata=color_primaries=1:transfer_characteristics=1:matrix_coefficients=1:color_range=tv',
              partial]
    for cmd in [decode, infer, encode]:
        print(sp.list2cmdline(cmd), file=sys.stderr)
    with ExitStack() as stack:
        children = []

        def spawn(*cmd, **kwargs):
            proc = stack.enter_context(sp.Popen(*cmd, **kwargs))
            children.append(proc)
            return proc

        try:
            source = spawn(decode, stdout=sp.PIPE)
            model = spawn(infer, stdin=source.stdout, stdout=sp.PIPE)
            source.stdout.close()
            sink = spawn(encode, stdin=model.stdout)
            model.stdout.close()
            codes = [p.wait() for p in (sink, model, source)]
            if any(codes):
                raise RuntimeError(f'encoder, runner, decoder exit codes: {codes}')
        finally:
            for proc in reversed(children):
                if proc.poll() is None:
                    proc.terminate()

    info, actual = probe(partial)
    n = int(info['nb_read_packets'])
    expected = dict(codec_name='av1', width=3840, height=2160, pix_fmt='yuv444p12le',
                    color_range='tv', color_space='bt709', color_transfer='bt709', color_primaries='bt709')
    if n != len(pts) or len(actual) != n or not expected.items() <= info.items():
        raise ValueError(f'Output verification failed: {info}')
    drift = max(abs(a - b) for a, b in zip(pts, actual))
    if drift > 0.0011:
        raise ValueError(f'Output timing error: {drift} seconds')
    if args.output.exists():
        raise FileExistsError(args.output)
    partial.rename(args.output)
    elapsed = time.monotonic() - start
    print(json.dumps(dict(frames=n, seconds=elapsed, fps=n / elapsed, stream=info,
                          max_pts_delta_ms=drift * 1000)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=['relay', 'vovr'])
    p.add_argument('weights', type=Path)
    p.add_argument('input', type=Path)
    p.add_argument('output', type=Path)
    local = Path(__file__).with_name('vsr-vk.exe' if sys.platform == 'win32' else 'vsr-vk')
    p.add_argument('--runner', default=str(local) if local.is_file() else 'vsr-vk')
    p.add_argument('--seek', type=float, default=0)
    p.add_argument('--frames', type=int)
    p.add_argument('--scale', type=int, choices=[2, 4], default=4)
    p.add_argument('--tile', type=int, default=512)
    p.add_argument('--overlap', type=int, default=128)
    p.add_argument('--decoder', choices=['lr', 'fc'], help='VOVR release decoder (default lr)')
    p.add_argument('--kv8', action='store_true')
    p.add_argument('--stsr', type=float)
    p.add_argument('--preset', type=int, default=10)
    run(p.parse_args())
