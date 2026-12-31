"""用独立 PyTorch FP32 / 原版 GLSL 对照实际 Y4M 出帧。只用于离线验收。"""
import argparse
from pathlib import Path
import subprocess as sp
import tempfile
import math
import numpy as np
import torch
import torch.nn.functional as F


def run(*cmd, cwd=None):
    p = sp.run(list(map(str,cmd)), stdout=sp.PIPE, stderr=sp.PIPE, cwd=cwd)
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors="replace"))
    return p.stdout


def y4m(args, src, file, depth, scale, *opts):
    data = run(args.exe.resolve(), "--input", src, "--model", file,
               "--frames", 1, "--scale", scale, "--depth", depth, *opts)
    hdr, payload = data.split(b"\nFRAME\n",1)
    if f"C444p{depth}".encode() not in hdr:
        raise ValueError(hdr)
    return np.frombuffer(payload,"<u2").reshape(3,128*scale,192*scale)


def to_yuv(frame, depth):
    r,g,b = frame[0]
    l=.2126*r+.7152*g+.0722*b
    x=torch.stack([16+219*l,128+(b-l)*(224/1.8556),128+(r-l)*(224/1.5748)])
    return (x*2**(depth-8)).round().clamp(0,2**depth-1).numpy()


def reference(pth, frame):
    params = torch.load(pth, map_location="cpu", weights_only=True)
    for key in ["params_ema","params","state_dict"]:
        if key in params:
            params = params[key]
            break
    y,u,v = torch.tensor(frame.astype("float32"))
    y,u,v=(y-4096)/56064,(u-32768)/57344,(v-32768)/57344
    a = torch.stack([y+1.5748*v,y-.18732427*u-.46812427*v,y+1.8556*u]).clamp(0,1)[None]
    out=a
    for i in range(0, len(params), 2):
        if f"body.{i}.bias" not in params:
            break
        out=F.conv2d(out,params[f"body.{i}.weight"].float(),params[f"body.{i}.bias"].float(),padding=1)
        if f"body.{i+1}.weight" in params:
            out=F.prelu(out,params[f"body.{i+1}.weight"].float())
    s=math.isqrt(out.shape[1]//3)
    return F.pixel_shuffle(out,s)+F.interpolate(a,scale_factor=s,mode="nearest")


def verify(args,tmp):
    ff=["ffmpeg","-v","error","-noauto_conversion_filters"]
    src=tmp/"source.mkv"
    run(*ff, "-f","lavfi","-i","testsrc2=size=192x128:rate=24,format=yuv444p12le,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=limited",
        "-frames:v","1","-c:v","ffv1","-level","3",src)
    def decoded(vf,*extra,cwd=None):
        raw=run(*ff,*extra,"-i",src,"-vf",vf,"-frames:v",1,"-c:v","rawvideo","-f","rawvideo","-",cwd=cwd)
        return np.frombuffer(raw,"<u2")
    source=decoded("zscale,format=yuv444p16le").reshape(3,128,192)
    failures=[]
    def compare(tag, ref, frame, depth):
        error=frame.astype("float64")-ref
        mse=np.mean(error**2)
        psnr=10*math.log10((2**depth-1)**2/mse) if mse else math.inf
        print(f"{tag} {depth}bit {psnr:.3f} dB peak={np.abs(error).max():.0f}",flush=True)
        if not psnr>=60:
            failures.append(tag)
    glsl=args.shaders/"moesr-50k.glsl"
    ref=decoded("zscale,format=yuv444p16le,hwupload,libplacebo=w=384:h=256:format=yuv444p16le:dithering=none:custom_shader_path=moesr-50k.glsl,hwdownload,format=yuv444p16le,zscale=dither=ordered,format=yuv444p12le",
                "-init_hw_device","vulkan=vk","-filter_hw_device","vk",cwd=glsl.parent).reshape(3,256,384)
    for file in [glsl,glsl.with_suffix(".hlsl")]:
        compare(file.name,ref,y4m(args,src,file,12,2),12)
    pth=args.models/"PTH/realesr-animevideov3.pth"
    native=reference(pth,source)
    for s in [2,3,4]:
        rgb=native if s==4 else F.interpolate(native,size=(128*s,192*s),mode="bicubic",align_corners=False)
        for depth in [10,12,16]:
            expected=to_yuv(rgb,depth)
            compare(f"animevideov3 {s}x",expected,y4m(args,src,pth,depth,s),depth)
        name=f"RealESRGAN-AnimeVideoV3-{s}x"
        file=args.models/"Param-Bin"/name/(name+".param")
        compare(f"ncnn {s}x vs PTH",to_yuv(rgb,12),y4m(args,src,file,12,s),12)
    compare("plain tiled",to_yuv(native,12),y4m(args,src,pth,12,4,"--plain","--tile",112),12)
    if args.all:
        for path in sorted(args.shaders.glob("*.hlsl")):
            if path.stem == "moesr-50k":
                continue
            scale = 1 if "1x" in path.stem else 2
            glsl = y4m(args,src,path.with_suffix(".glsl"),12,scale,"--plain")
            compare(path.name+" vs GLSL",glsl,y4m(args,src,path,12,scale),12)
            if path.stem == "anime4k-mode-a":
                compare("Mode A source vs GLSL",glsl,y4m(args,src,path,12,scale,"--plain"),12)
        for path in sorted((args.models/"PTH").glob("*.pth")):
            if not any(part in path.stem for part in ["Compact","RealESRGAN-General","Refiner","DB-i2"]):
                continue
            out=reference(path,source)
            compare(path.name,to_yuv(out,12),y4m(args,src,path,12,out.shape[-1]//192),12)
    if failures:
        raise SystemExit(f"PSNR <60 dB: {failures}")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--shaders",type=Path,required=True)
    p.add_argument("--exe",type=Path,default=Path("target/release/enhance.exe"))
    p.add_argument("--all",action="store_true")
    torch.set_num_threads(3)
    with tempfile.TemporaryDirectory() as d, torch.inference_mode():
        verify(p.parse_args(),Path(d))
