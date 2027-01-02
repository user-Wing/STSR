"""Offline, little-endian FP16 weights for the joint Vulkan runner."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import numpy as np

from pack import HASH


def write_pack(dest, tensors):
    tmp = dest.with_suffix('.tmp')
    manifest = {}
    with tmp.open('wb') as f:
        for key, value in tensors:
            a = np.asarray(value, dtype='<f2', order='C')
            if not np.isfinite(a).all():
                raise ValueError(f'Non-finite or FP16 overflow in {key}')
            if a.ndim >= 2 and key.endswith('.weight') and a.shape[1] > 1:
                # OIHW -> O(HW)I. Folded Wan patch rows are already in C,T,H,W order.
                if a.ndim == 4 and key != 'patch_embedding.weight':
                    a = a.transpose(0, 2, 3, 1)
                n, k = a.shape[0], a.size // a.shape[0]
                a = a.reshape(n, k)
                if k % 16 or n % 16:
                    a = np.pad(a, ((0, -n % 16), (0, -k % 16)))
                a = a.reshape(-1, 16, a.shape[1]).transpose(0, 2, 1).copy()
            f.seek((f.tell() + 255) & ~255)
            manifest[key] = [f.tell(), a.size, list(value.shape)]
            f.write(a.tobytes())
        index = json.dumps(manifest, separators=(',', ':')).encode()
        f.write(index)
        f.write(struct.pack('<Q8s', len(index), b'VSRHALF1'))
    tmp.replace(dest)
    with dest.open('rb') as f:
        print(dest, len(manifest), dest.stat().st_size, hashlib.file_digest(f, 'sha256').hexdigest(), flush=True)


def relay(src):
    with src.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != HASH[src.stem]:
            raise ValueError('Checkpoint hash mismatch')
        f.seek(0)
        n = int.from_bytes(f.read(8), 'little')
        meta = json.loads(f.read(n))
        del meta['__metadata__']
        for key, t in meta.items():
            start, end = t['data_offsets']
            f.seek(8 + n + start)
            b = f.read(end - start)
            if t['dtype'] == 'BF16':
                a = (np.frombuffer(b, '<u2').astype('<u4') << 16).view('<f4')
            else:
                assert t['dtype'] == 'F32'
                a = np.frombuffer(b, '<f4')
            yield key, a.reshape(t['shape'])


if __name__ == '__main__':
    for model in ('flash', 'wan'):
        write_pack(Path(sys.argv[2]) / (model + '.rvh'),
                   relay(Path(sys.argv[1]) / (model + '.safetensors')))
