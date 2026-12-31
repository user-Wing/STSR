"""离线检查 LinAlg 或 Vulkan 原始平面。参考为相同 Compact 权重的 PyTorch FP32 卷积。"""
import argparse
import json
from pathlib import Path
import subprocess as sp
import numpy as np
import torch
import torch.nn.functional as F


def reference(pack, rgb, return_rgb=False):
    raw = np.fromfile(pack, "<f4", offset=24)
    layers, c, scale, _, clip = np.fromfile(pack, "<u4", count=5, offset=4).tolist()
    weights = raw[:9*c*c*layers].reshape(layers, 3, 3, c, c)
    params = raw[weights.size:].reshape(layers, 32, c)
    a = rgb.clamp(0, 1) if clip else rgb
    x = a
    for i in range(layers):
        n = scale*scale*3 if i == layers-1 else c
        kernel = weights[i, :, :, :x.shape[1], :n].transpose(3, 2, 0, 1)
        x = F.conv2d(x, torch.tensor(kernel), torch.tensor(params[i, 0, :n]), padding=1)
        if i != layers-1:
            x = F.prelu(x, torch.tensor(params[i, 16]))
    z = F.pixel_shuffle(x, scale) + F.interpolate(a, scale_factor=scale, mode="nearest")
    if scale != 2:
        z = F.interpolate(z, scale_factor=.5, mode="bicubic", align_corners=False)
    if return_rgb:
        return z.numpy()
    r, g, b = z.numpy().transpose(1, 0, 2, 3)
    y = .2126*r+.7152*g+.0722*b
    return np.stack([16+219*y, 128+(224/1.8556)*(b-y), 128+(224/1.5748)*(r-y)], 1)


def verify(args):
    stream = json.loads(sp.check_output(["ffprobe", "-v", "error", "-select_streams", "V:0",
        "-show_entries", "stream=width,height", "-of", "json", args.input]))["streams"][0]
    width, height = stream["width"], stream["height"]
    count = args.frames
    raw = sp.check_output(["ffmpeg", "-loglevel", "error", "-i", args.input, "-map", "0:V:0", "-frames:v", str(count),
        "-vf", "zscale=matrixin=709:matrix=709:range=limited,format=yuv444p16le", "-f", "rawvideo", "-"])
    y, u, v = torch.tensor(np.frombuffer(raw, "<u2").reshape(count, 3, height, width).astype("f4")).unbind(1)
    y, u, v = (y-4096)/56064, (u-32768)/57344, (v-32768)/57344
    rgb = torch.stack([y+1.5748*v, y-.18732427*u-.46812427*v, y+1.8556*u], 1)
    for model in args.packs:
        codes = reference(model, rgb)
        for depth, fmt in [(10, "444"), (12, "444"), (10, "p010"), (12, "y412")]:
            cmd = [args.exe.resolve(), "--input", args.input, "--model", model, "--scale", "2",
                   "--depth", str(depth), "--frames", str(count)]
            if not args.vulkan:
                cmd.append("--linalg")
            if fmt != "444":
                cmd.append("--"+fmt)
            out = sp.check_output(cmd)
            peak = 2**depth-1
            ref = codes.reshape(count, -1)
            if fmt == "444":
                hdr, data = out.split(b"\n", 1)
                if f"C444p{depth}".encode() not in hdr:
                    raise ValueError(hdr)
                obs = np.frombuffer(data, "u1").reshape(count, -1)[:, 6:].view("<u2")
            elif fmt == "y412":
                data = np.frombuffer(out, "<u2").reshape(count, -1, 4)
                if (data%16).any() or (data[:, :, 3] != 65520).any():
                    raise ValueError("Y412 alignment")
                obs = (data[:, :, [1, 0, 2]].transpose(0, 2, 1)>>4).reshape(count, -1)
            else:
                uv = codes[:, 1:].reshape(count, 2, height, 2, width, 2).mean((3, 5)).transpose(0, 2, 3, 1)
                ref = np.concatenate((codes[:, 0].reshape(count, -1), uv.reshape(count, -1)), 1)
                data = np.frombuffer(out, "<u2").reshape(count, -1)
                if (data%64).any():
                    raise ValueError("P010 alignment")
                obs = data>>6
            diff = np.clip(np.rint(ref * (1 << (depth-8))), 0, peak) - obs
            psnr = -10*np.log10(np.mean((diff/peak)**2, axis=1, dtype=np.float64))
            print(model.name, depth, fmt, "PSNR", psnr, "peak", abs(diff).max(), flush=True)
            if not np.all(psnr >= 60):
                raise RuntimeError("PSNR below 60 dB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, default=Path("target/release/enhance.exe"))
    parser.add_argument("--vulkan", action="store_true")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=1)
    parser.add_argument("packs", type=Path, nargs="+")
    torch.set_num_threads(6)
    with torch.inference_mode():
        verify(parser.parse_args())
