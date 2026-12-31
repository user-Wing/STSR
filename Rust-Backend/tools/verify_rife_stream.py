"""离线验收 RIFE 4.26 + 2× Compact，对齐原帧与实际插帧。"""
import argparse
from pathlib import Path
import hashlib
import os
import subprocess as sp
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_linalg import reference


def pq_codes(rgb, peak):
    a = np.clip(rgb.astype('f8'), 0., 1.)**2.4
    y = np.einsum('nchw,c->nhw', a, [.2126, .7152, .0722])
    gain = 203 + (peak - 203) * np.maximum(2*y - 1, 0)**2
    # D65 线性原色矩阵与 ST 2084，双精度计算，不用运行时查找表。
    matrix = [[.6274039, .32928304, .04331306], [.06909729, .9195404, .01136231],
              [.01639144, .08801331, .89559525]]
    wide = np.einsum('oc,nchw->onhw', matrix, a)
    l = (wide * gain / 10000)**(2610/16384)
    r, g, b = ((3424 + 2413 * 32 * l)/(4096 + 2392 * 32 * l))**(2523/32)
    lum = .2627*r + .678*g + .0593*b
    return np.stack([16+219*lum, 128+(b-lum)*(224/1.8814), 128+(r-lum)*(224/1.4746)], 1)


def evaluate(exe, src, options, codes, depth, label):
    n, _, h, w = codes.shape
    result = sp.run([exe, '--input', src, '--depth', str(depth), '--frames', str(n), *options],
                    capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors='replace'))
    header, data = result.stdout.split(b'\n', 1)
    assert f'W{w} H{h}'.encode() in header and f'C444p{depth}'.encode() in header
    if '--rife' in options:
        assert b'RIFE DirectML -> Vulkan shared' in result.stderr
        assert f'RIFE generated={n//2} output={n}'.encode() in result.stderr
    obs = np.frombuffer(data,'u1').reshape(n,-1)[:,6:].view('<u2').reshape(codes.shape)
    full = 2**depth-1
    diff = np.clip(np.rint(codes*2**(depth-8)),0,full) - obs.astype('f8')
    with np.errstate(divide='ignore'):
        psnr = -10*np.log10(np.mean((diff/full)**2,axis=(1,2,3)))
    print(label, depth, 'dB', np.round(psnr,3),flush=True)
    return psnr


def main(args):
    sys.path.insert(0,str(args.videoenhancer/'python/backend/src/pytorch'))
    from InterpolateArchs.RIFE.rife425IFNET import IFNet
    rife = args.videoenhancer/'models/Frame-Interpolation/RIFE/rife4.26.pkl'
    model = IFNet().eval()
    weights = torch.load(rife, map_location='cpu', weights_only=True)
    model.load_state_dict({k.removeprefix('module.'):v for k,v in weights.items()
                           if k.startswith(('module.block','module.encode.'))}, strict=True)
    # 项目 runs/source.mkv 为 192x128、24 fps 的连续运动帧，截取前 3 张。
    h,w=128,192
    raw=sp.check_output(['ffmpeg','-v','error','-i',args.input,'-frames:v','3','-vf',
        'zscale=matrixin=709:matrix=709:range=limited,format=yuv444p16le','-f','rawvideo','-'])
    y,u,v=torch.tensor(np.frombuffer(raw,'<u2').reshape(3,3,h,w).astype('f4')).unbind(1)
    y,u,v=(y-4096)/56064,(u-32768)/57344,(v-32768)/57344
    rgb=torch.stack([y+1.5748*v,y-.18732427*u-.46812427*v,y+1.8556*u],1)
    iy,ix=torch.meshgrid(torch.linspace(-1,1,h),torch.linspace(-1,1,w),indexing='ij')
    grid=torch.stack([ix,iy])[None]
    div=torch.tensor([(w-1)*.5,(h-1)*.5])
    originals=rgb.split(1)
    pair=[]
    for a,b in zip(originals,originals[1:]):
        pair.extend([a,model(a,b,torch.full((1,1,h,w),.5),div,grid,model.encode(a),model.encode(b))])
    pair.append(originals[-1])
    scores=[]
    for peak in [400,650,2000]:
        codes=pq_codes(rgb.numpy(),peak)
        for depth in (10,12,16):
            scores.extend(evaluate(args.exe,args.input,['--hdr-peak',str(peak)],codes,depth,f'HDR {peak}'))
    for path in args.models:
        cache = Path(os.environ.get('FUI_WEIGHT_CACHE') or args.exe.resolve().parent / 'cache/weights')
        pack = cache/(hashlib.sha256(path.read_bytes()).hexdigest()+'.compact')
        linear = reference(pack, torch.cat(pair), return_rgb=True)
        r,g,b=linear.transpose(1,0,2,3)
        l=.2126*r+.7152*g+.0722*b
        sdr=np.stack([16+219*l,128+(b-l)*(224/1.8556),128+(r-l)*(224/1.5748)],1)
        for hdr in [False,True]:
            options=['--rife',rife,'--model',path,'--scale','2','--order','rife-first']
            if hdr:
                options.extend(['--hdr-peak','650'])
            for depth in [10,12]:
                values = evaluate(args.exe,args.input,options,pq_codes(linear,650) if hdr else sdr,
                                  depth, path.name+(' PQ' if hdr else ' SDR'))
                print('original min',min(values[0::2]),'interpolated min',min(values[1::2]),flush=True)
                scores.extend(values)
    if not np.all(np.array(scores)>=60):
        raise RuntimeError('PSNR below 60 dB')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--exe',type=Path,required=True)
    parser.add_argument('--input',type=Path,default=Path('runs/source.mkv'))
    parser.add_argument('--videoenhancer',type=Path,required=True)
    parser.add_argument('models',type=Path,nargs='+')
    torch.set_num_threads(3)
    with torch.inference_mode():
        main(parser.parse_args())
