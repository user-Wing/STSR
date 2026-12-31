import argparse, math, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, r"C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer\python\backend\src\pytorch")
from InterpolateArchs.RIFE.rife425_heavyIFNET import IFNet as HeavyIFNet
from InterpolateArchs.RIFE.rife425IFNET import IFNet as LightIFNet

VE_MODELS = r"C:\PortableSoft\FFmpegFreeUI ReadyToRun x64\plugin\videoenhancer\models\Frame-Interpolation\RIFE"


def load_model(arch):
    pkl = f"{VE_MODELS}/rife4.26.{'heavy' if arch == 'heavy' else ''}.pkl".replace("4.26..pkl", "4.26.pkl")
    m = (HeavyIFNet() if arch == "heavy" else LightIFNet()).eval()
    w = torch.load(pkl, map_location="cpu", weights_only=True)
    m.load_state_dict({k.removeprefix("module."): v for k, v in w.items() if k.startswith(("module.block", "module.encode."))}, strict=True)
    return m


def run_ref(model, a, b, t=0.5):
    h, w = a.shape[2:]
    div = torch.stack([torch.tensor((w - 1) / 2), torch.tensor((h - 1) / 2)])
    y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    grid = torch.stack((x, y))[None]
    with torch.no_grad():
        return model(a, b, torch.full((1, 1, h, w), t), div, grid, model.encode(a), model.encode(b))


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse == 0 else 10 * math.log10(1.0 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=int, default=256)
    ap.add_argument("--h", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--iters", type=int, default=1)
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--arch", choices=["heavy", "426"], default="heavy")
    ap.add_argument("--out", default=r"D:\rife-reuse\rife_vk_test")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.arch)
    w, h = args.w, args.h
    if args.real:
        # Two real frames from q60_src420_61.yuv (yuv420p10le, 1920x1080), crop w x h.
        raw = np.memmap(r"D:\rife-reuse\q60_src420_61.yuv", dtype="<u2", mode="r")
        fs = 1920 * 1080 * 3 // 2
        def frame(i):
            f = raw[i * fs:(i + 1) * fs].astype(np.float32)
            y = (f[:1920 * 1080].reshape(1080, 1920) - 64.0) / 876.0
            u = (f[1920 * 1080:1920 * 1080 + 960 * 540].reshape(540, 960) - 512.0) / 896.0
            v = (f[1920 * 1080 + 960 * 540:].reshape(540, 960) - 512.0) / 896.0
            # bilinear chroma upsample (align corners false-ish center) simple nearest for test
            u = np.repeat(np.repeat(u, 2, axis=0), 2, axis=1)
            v = np.repeat(np.repeat(v, 2, axis=0), 2, axis=1)
            yy, uu, vv = y[:1080, :1920], u[:1080, :1920], v[:1080, :1920]
            r = yy + 1.5748 * vv
            g = yy - 0.18732427 * uu - 0.46812427 * vv
            b = yy + 1.8556 * uu
            rgb = np.clip(np.stack([r, g, b]), 0, 1)
            return rgb[:, :h, :w]
        a_np = frame(10); b_np = frame(11)
        a = torch.from_numpy(a_np[None]); b = torch.from_numpy(b_np[None])
    else:
        rng = np.random.default_rng(args.seed)
        # smooth random fields + edges, in [0,1]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        a_np = np.stack([0.5 + 0.4 * np.sin(xx / 17 + c) * np.cos(yy / 13 - c) for c in range(3)], axis=-1)
        b_np = np.stack([0.5 + 0.4 * np.sin((xx - 2.3) / 17 + c) * np.cos((yy + 1.1) / 13 - c) for c in range(3)], axis=-1)
        a_np = np.clip(a_np, 0, 1).astype(np.float32); b_np = np.clip(b_np, 0, 1).astype(np.float32)
        a = torch.from_numpy(a_np.transpose(2, 0, 1)[None]); b = torch.from_numpy(b_np.transpose(2, 0, 1)[None])
    # Round inputs to f16 to match Vulkan input, feed the same values to the FP32 reference.
    a16 = torch.from_numpy(a.numpy().astype(np.float16)); b16 = torch.from_numpy(b.numpy().astype(np.float16))
    af = a16.float(); bf = b16.float()
    with torch.no_grad():
        ref = run_ref(model, af, bf, 0.5)[0].numpy().transpose(1, 2, 0)
        ref32 = run_ref(model, a, b, 0.5)[0].numpy().transpose(1, 2, 0)
    # write HWC f16 inputs
    (out / "a.f16").write_bytes(af[0].numpy().transpose(1, 2, 0).astype(np.float16).tobytes())
    (out / "b.f16").write_bytes(bf[0].numpy().transpose(1, 2, 0).astype(np.float16).tobytes())
    exe = r"C:\Private\Open Source Projects\3fui-rs-rife-reuse\Rust-Backend\target\release\examples\rife_vk.exe"
    weights = (r"C:\Private\Open Source Projects\3fui-rs-rife-reuse\Rust-Backend\target\release\cache\weights"
               + (r"\rife-vk-heavy.bin" if args.arch == "heavy" else r"\rife-vk-426.bin"))
    t0 = time.time()
    p = subprocess.run([exe, weights, str(w), str(h), str(w), str(h), str(out / "a.f16"), str(out / "b.f16"), str(out / "out.f16"), str(args.iters), "0.5"], capture_output=True, text=True)
    print(p.stderr)
    if p.returncode != 0:
        raise SystemExit(p.stdout + p.stderr)
    vk = np.frombuffer((out / "out.f16").read_bytes(), dtype="<f2").reshape(h, w, 3).astype(np.float32)
    print("PSNR vs FP32 ref (same f16 inputs):", round(psnr(vk, ref), 3), "dB")
    print("PSNR vs FP32 inputs ref:", round(psnr(vk, ref32), 3), "dB")
    np.save(out / "ref.npy", ref)
    np.save(out / "vk.npy", vk)
    err = np.abs(vk - ref)
    print("max abs err", float(err.max()), "mean abs err", float(err.mean()), "p99", float(np.percentile(err, 99)))


if __name__ == "__main__":
    main()
