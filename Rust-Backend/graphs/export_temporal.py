"""Offline FP32 lowering of fixed-size VideoEnhancer / ComfyUI temporal models."""
import argparse
import bisect
import math
import os
import struct
import sys
import weakref
from pathlib import Path

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

NONE = -2147483648
WORDS = 32


def bits(x):
    return struct.unpack("<i", struct.pack("<f", x))[0]


def layout(x):
    return [x.ndim, *x.shape, *x.stride()]


class Address:
    """A logical allocation, or an offset into the same aliased storage."""
    def __init__(self, size, owner=None, offset=0):
        self.size = size
        self.owner = owner or self
        self.offset = offset

    def __add__(self, offset):
        return Address(self.size, self.owner, self.offset + offset)


def dense_permutation(x):
    pitch = 1
    for stride, size in sorted(zip(x.stride(), x.shape)):
        if size > 1:
            if stride != pitch:
                return False
            pitch *= size
    return True


def pack(ops):
    # Use the GPU program's live ranges: Python may hold a multi-GB temporary
    # long after its final GPU consumer. Place the largest tensors first.
    # Independent, equal-weight-size text and video QKV projections may
    # occupy consecutive uploads. Run text first so its input stays live
    # until read and the video projection is adjacent to its row gather.
    for i in range(2, len(ops)):
        a, b, gather = ops[i-2:i+1]
        if (gather[0] == 23 and a[0] == b[0] == 41 and a[27] == b[27] == 7
                and a[7:9] == b[7:9] and isinstance(gather[3], Address)
                and gather[3].owner is a[2].owner
                and isinstance(b[3], Address) and b[3].owner is not a[2].owner
                and isinstance(a[3], Address) and a[3].owner is not b[2].owner):
            ops[i-2], ops[i-1] = b, a
    spans = {}
    for i, row in enumerate(ops):
        for p in row:
            if isinstance(p, Address):
                spans.setdefault(p.owner, [i, i])[1] = i
    # Mark activations and residuals whose convolution result has no other
    # consumers. After physical addresses are reused this proof is lost.
    for i, op in enumerate(ops[1:], 1):
        prev = ops[i-1]
        # A gate can be evaluated while packing the down projection. A row
        # gather after QKV can instead gather the input rows before packing.
        # Retain both original operations for non-cooperative devices.
        if ((prev[0], op[0]) in ((31, 41), (41, 23))
                and isinstance(op[3], Address) and prev[2].owner is op[3].owner
                and prev[2].offset == op[3].offset and spans[prev[2].owner][1] == i):
            if (prev[0] == 31 and op[27] == 7 and prev[1] == op[6] * op[8]
                    and all(isinstance(p, Address) for p in prev[3:5])):
                prev[26] = 1
            elif (op[0] == 23 and prev[27] == 7 and op[1] == prev[1] and op[5] == prev[7]
                  and isinstance(op[4], int) and op[4] < 0):
                op[26] = 1
        # A 3x3 consuming an in-place ReLU can read packed activations
        # directly if this tensor has no later readers.
        if (op[0] == 18 and op[4] == 0 and prev[0] == 40 and prev[1] == op[1]
                and isinstance(op[3], Address) and prev[2].owner is op[2].owner is op[3].owner
                and prev[2].offset == op[2].offset == op[3].offset
                and spans[op[2].owner] == [i-1, i+1]):
            nxt = ops[i+1]
            if (nxt[0] == 40 and isinstance(nxt[4], Address)
                    and nxt[4].owner is op[2].owner and nxt[4].offset == op[2].offset):
                op[30] = 1
        if prev[0] != 40 or prev[1] != op[1] or spans[prev[2].owner][1] != i:
            continue
        if (op[0] == 18 and op[4] in (0, 1) and isinstance(op[3], Address)
                and op[3].owner is prev[2].owner and op[3].offset == prev[2].offset):
            op[31] = 3
        elif (op[0] == 16 and op[5:7] == [0, 0]
              and all(isinstance(p, Address) for p in op[3:5])):
            for j in (3, 4):
                if (op[j].owner is prev[2].owner and op[j].offset == prev[2].offset
                        and op[7-j].owner is not prev[2].owner):
                    op[31] = j
    # A pointwise shader can overwrite one equally sized, last-use input.
    # Only merge complete buffers, never broadcast scalars or tensor views.
    aliases = []
    for i in reversed(range(len(ops))):
        op = ops[i]
        if op[0] not in (16, 18):
            continue
        dst = op[2].owner
        if dst.size != op[1] or spans[dst][0] != i:
            continue
        for src in op[3:5] if op[0] == 16 else op[3:4]:
            if not isinstance(src, Address) or src.owner is dst or src.owner.size != op[1]:
                continue
            if spans[src.owner][1] == i and (op[0] == 18 or op[6] == 0 or op[1] == 1):
                spans[src.owner][1] = spans.pop(dst)[1]
                aliases.append((dst, src.owner))
                break
    occupied = []
    peak = 0
    # Place the longest-lived tensor first on size ties to limit fragmentation.
    order = sorted(spans, key=lambda t: (-t.size, spans[t][0] - spans[t][1]))
    for tensor in order:
        birth, end = spans[tensor]
        position = 0
        for left, right, a, b in occupied:
            if birth <= b and end >= a:
                if position + tensor.size <= left:
                    break
                position = max(position, right)
        tensor.start = position
        bisect.insort(occupied, (position, position+tensor.size, birth, end))
        peak = max(peak, position+tensor.size)
    # Only the transformer runs layer-by-layer across tiles. Its live
    # range bounds the stride between tile workspaces, including aliases
    # and tensors passed straight from the encoder to the decoder.
    linear = [i for i, op in enumerate(ops) if op[0] == 41 and op[27] in (5, 7, 11)]
    if linear:
        first, last = linear[0], linear[-1]
        stride = max(t.start + t.size for t, (begin, end) in spans.items()
                     if begin <= last and end >= first)
        ops[0][6:9] = first, last + 1, stride
    for dst, src in reversed(aliases):
        dst.start = src.start
    for row in ops:
        for i, p in enumerate(row):
            if isinstance(p, Address):
                row[i] = p.owner.start + p.offset
    return peak


class Graph(TorchDispatchMode):
    """Storage aliases share an address. Only constants may be folded offline."""
    def __init__(self, x, file, links=None, *, full_gimm=False):
        super().__init__()
        self.file = file
        self.full_gimm = full_gimm
        self.links = links
        self.linked = 0
        self.inputs = x.numel()
        self.addr = weakref.WeakKeyDictionary()
        self.ops = []
        self.constants = {}
        self.size = 0
        self.blocks = []
        self.emit(1, x.numel(), self.address(x), x.shape[-1], len(x), x.shape[-2])

    def address(self, x):
        s = x.untyped_storage()
        if s not in self.addr:
            self.addr[s] = Address(s.nbytes() // x.element_size())
        return self.addr[s] + x.storage_offset()

    def flush(self, final=False):
        # Linked matrices still need separate upload batches. Keep their
        # shared, resident constant bank at base zero across those batches.
        shared = self.links is not None and not final
        self.blocks.append((len(self.ops), 0 if shared else self.size))
        self.linked = 0
        if not shared:
            self.constants.clear()
            self.size = 0

    def check_block(self):
        last = self.blocks[-1][0] if self.blocks else 0
        if self.linked >= 4 * 1024**2 or len(self.ops) - last >= 96:
            self.flush()

    def matrix(self, x):
        if self.links is not None and x.untyped_storage() not in self.addr:
            location = self.links.find(x)
            if location is not None:
                self.linked += x.numel()
                return 0, location
        return self.read(x), (0, 0, 0)

    def read(self, x):
        if x is None:
            return NONE
        if x.untyped_storage() not in self.addr:
            # Recurrent blocks can materialize the same grid or zero tensor
            # many times with distinct storage. Compare exact packed bytes.
            key = x.detach().float().contiguous().numpy().tobytes()
            if key not in self.constants:
                self.constants[key] = ~self.size
                self.file.write(key)
                self.size += x.numel()
            return self.constants[key]
        p = self.address(x)
        if x.is_contiguous():
            return p
        dst = Address(x.numel())
        self.emit(3, x.numel(), dst, p, *layout(x))
        return dst

    def emit(self, op, n, dst, *args):
        row = [op, n, dst, *args]
        if len(row) > WORDS or not n:
            raise ValueError(row)
        self.ops.append(row + [0] * (WORDS - len(row)))

    def finish(self, y):
        with torch._C._DisableTorchDispatch():
            assert y.untyped_storage() in self.addr
            self.emit(2, y.numel(), 0, self.read(y))
        # Match Temporal::open_with_precision's resident weight limit.
        if (self.links is not None or self.full_gimm) and self.size * 4 > (768 << 20):
            raise ValueError("Shared constant bank exceeds resident weight limit")
        self.flush(final=True)
        self.peak = pack(self.ops)
        if len(self.ops) > 100000 or self.peak >= 2**30:
            raise ValueError(f"Graph too large ({self.peak/262144:.1f} MiB), use a smaller input or fewer frames")
        self.file.write(np.array(self.ops, dtype='<i4').tobytes())
        self.file.write(np.array(self.blocks, dtype='<u4').tobytes())
        self.file.write(struct.pack('<8s5I', b'FUITVK02' if self.links else b'FUITVK01', self.inputs, y.numel(),
                                    self.peak, len(self.ops), len(self.blocks)))
        print(f'{len(self.ops)} dispatches, arena {self.peak / 262144:.1f} MiB, '
              f'weights per submission <= {max(b[1] for b in self.blocks)/262144:.1f} MiB')

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        op = str(func).split('.')[1]
        if op in ('new_ones', 'new_zeros', 'ones_like', 'zeros_like', 'empty_like', 'new_empty'):
            return out
        if op != 'zero_' and not any(isinstance(a, torch.Tensor) and a.untyped_storage() in self.addr
                   for a in tree_leaves(args)):
            return out
        if op in ('view', '_unsafe_view', 'permute', 'slice', 'expand', 'split', 'unsqueeze',
                  'squeeze', 'select', 'detach', 'alias', 't', 'transpose', 'unbind',
                  'split_with_sizes', 'as_strided', 'reshape', 'narrow'):
            assert all(t.untyped_storage() in self.addr for t in tree_leaves(out)), op
            return out
        if self.links is not None:
            self.check_block()
        # Keep room in a 128 MiB storage buffer for one last 36 MiB tensor.
        elif not self.full_gimm and self.size * 4 >= (88 << 20):
            self.flush()
        y = args[0] if op == 'apply_rope1_' else (out[0] if isinstance(out, tuple) else out)
        base = self.address(y)
        if self.links is not None and op in ('mul', 'mul_') and self.scale(op, args, y, base):
            return out
        if (op == 'apply_rope1_' and self.links is not None and y.shape[0] == 1
                and y.ndim == 4 and y.shape[-1] % 2 == 0 and y.stride(-1) == 1
                and y.stride(-2) >= y.shape[-1] and y.stride(1) == y.stride(-2)*y.shape[-2]
                and args[1].numel() == 2*y.shape[1]*y.shape[-1]):
            # Write an even/odd pair in one invocation, leaving the final
            # non-rotary channels untouched.
            self.emit(29, y.numel()//2, base, base, self.read(args[1]),
                      y.shape[-1], y.shape[-2], y.stride(-2))
            return out
        dst = base if y.is_contiguous() and op != 'apply_rope1_' else Address(y.numel())
        self.lower(op, args, y, dst)
        if dst != base:
            self.emit(4, y.numel(), base, dst, *layout(y))
        return out

    def scale(self, op, args, y, dst):
        x, factor = args[:2]
        if not isinstance(factor, torch.Tensor):
            factor = torch.tensor(float(factor))
        # A scalar preserves the physical order of dense, transposed Q/K.
        if (factor.numel() == 1 and not y.is_contiguous() and x.shape == y.shape
                and x.stride() == y.stride() and dense_permutation(y)
                and x.untyped_storage() in self.addr):
            self.emit(16, y.numel(), dst, self.address(x), self.read(factor), 2, 2)
            return True
        # The MLP overwrites the SiLU result immediately with its product.
        prev = self.ops[-1]
        if (op == 'mul_' and prev[0] == 18 and prev[4] == 9 and prev[1] == y.numel()
                and prev[2].owner is dst.owner and prev[2].offset == dst.offset
                and factor.shape == y.shape and y.is_contiguous() and factor.is_contiguous()
                and factor.untyped_storage() in self.addr
                and self.address(factor).owner is not dst.owner):
            prev[0], prev[4] = 31, self.address(factor)
            return True
        return False

    def lower(self, op, args, y, dst):
        r = self.read
        x, *a = args
        n = y.numel()

        def emit(code, *params):
            self.emit(code, n, dst, *params)

        if op == 'rsub':
            return self.lower('sub', (torch.tensor(float(a[0])), x), y, dst)
        if op in ('cat', 'stack'):
            dim = (a[0] if a else 0) % y.ndim
            pitch = math.prod(y.shape[dim:])
            offset = 0
            for t in x:
                width = t.numel() // (n // pitch)
                if width:
                    self.emit(5, t.numel(), dst + offset, r(t), width, pitch)
                    offset += width
        elif op == 'convolution':
            w, b, stride, pad, dilation, transposed, extra, groups = a
            if groups > 1:
                assert groups == x.shape[1] == y.shape[1] and list(w.shape[1:]) == [1, 3, 3]
                assert stride == pad == dilation == [1, 1] and not transposed and b is not None
                emit(35, r(x), r(w), r(b), *reversed(x.shape[-2:]), groups)
                return
            assert groups == 1 and max(dilation) == 1
            if transposed:
                w = w.transpose(0, 1)
            def xyz(s, default=1):
                return [*reversed(s), *([default] * (3-len(s)))]
            weight, link = self.matrix(w)
            emit(40, weight, r(x), r(b), y.shape[1], math.prod(y.shape[2:]), w[0].numel(),
                 y.shape[0], *xyz(x.shape[2:]), *xyz(y.shape[2:]), *xyz(w.shape[2:]),
                 *xyz(stride), *xyz(pad, 0), x.shape[1], int(transposed), *link)
        elif op in ('mm', 'bmm', 'addmm'):
            bias, left, right = (x, *a) if op == 'addmm' else (None, x, a[0])
            m, k = left.shape[-2:]
            weight, link = self.matrix(right)
            emit(41, r(left), weight, r(bias), m, y.shape[-1], k, n//m//y.shape[-1])
            self.ops[-1][27:30] = link
        elif op == 'deform_conv2d':
            w, off, mask, bias, *opts = a
            assert opts == [1, 1, 1, 1, 1, 1, 1, 16, True] and x.shape[0] == 1
            h, width = x.shape[-2:]
            # Stripe the spatial axis. Each output still accumulates all taps
            # in order, without allocating a full 288 MiB im2col at 256x256.
            step = h * width // 8
            k = w[0].numel()
            src, offset, gain = r(x), r(off), r(mask)
            col = Address(k * step)
            for pos in range(0, h * width, step):
                self.emit(30, col.size, col, src, offset, gain, width, h,
                          x.shape[1]//16, pos, step)
                self.emit(42, y.shape[1]*step, dst+pos, r(w), col, r(bias),
                          y.shape[1], step, k, 1, h*width)
        elif op in ('native_layer_norm', 'native_batch_norm', 'native_group_norm', '_softmax', '_safe_softmax'):
            if op == 'native_batch_norm':
                if not a[4]:
                    scale = a[0] * torch.rsqrt(a[3] + a[6])
                    emit(34, r(x), r(scale), r(a[1] - a[2]*scale), math.prod(x.shape[2:]), x.shape[1])
                    return
                assert a[:4] == [None]*4
                emit(50, r(x), math.prod(x.shape[2:]), bits(a[6]), NONE, NONE, 1, 1)
            elif op == 'native_layer_norm':
                emit(50, r(x), math.prod(a[0]), bits(a[3]), r(a[1]), r(a[2]), 1, 1)
            elif op == 'native_group_norm':
                w, b, batch, ch, spatial, groups, eps = a
                emit(50, r(x), n//batch//groups, bits(eps), r(w), r(b), ch, spatial)
            else:
                dim = a[0] % x.ndim
                emit(51, r(x), x.shape[dim], math.prod(x.shape[dim+1:]))
        elif op in ('sum', 'mean', 'linalg_vector_norm'):
            dim, = a[1] if op == 'linalg_vector_norm' else a[0]
            dim %= x.ndim
            emit(6, r(x), x.shape[dim], math.prod(x.shape[dim+1:]),
                 ['sum', 'mean', 'linalg_vector_norm'].index(op))
        elif op == 'upsample_bilinear2d':
            emit(7, r(x), *reversed(x.shape[-2:]), *reversed(y.shape[-2:]), int(a[1]))
        elif op == 'grid_sampler_2d':
            assert a[1] == 0 and a[2] in (0, 1) and a[3]
            emit(8, r(x), r(a[0]), *reversed(x.shape[-2:]), math.prod(y.shape[2:]), x.shape[1], a[2])
        elif op == 'max':
            assert a == [-1] and x.ndim == 2
            emit(6, r(x), x.shape[-1], 1, 3)
        elif op == 'reflection_pad2d':
            assert a[0] == [1, 1, 1, 1]
            emit(32, r(x), x.shape[-1], x.shape[-2])
        elif op == '_prelu_kernel':
            assert a[0].numel() in (1, x.shape[1])
            emit(33, r(x), r(a[0]), math.prod(x.shape[2:]), a[0].numel())
        elif op == 'avg_pool2d':
            assert a[:2] == [[2, 2], [2, 2]] and (len(a) == 2 or a[2] == [0, 0])
            emit(9, r(x), x.shape[-1], x.shape[-2])
        elif op == 'pixel_shuffle':
            emit(10, r(x), x.shape[-1], x.shape[-2], a[0])
        elif op == 'im2col':
            assert a == [[3, 3], [1, 1], [1, 1], [1, 1]]
            emit(11, r(x), x.shape[-1], x.shape[-2])
        elif op == 'roll':
            assert x.ndim == 4 and a[1] == [1, 2]
            emit(12, r(x), *reversed(x.shape[1:]), *a[0])
        elif op == 'flip':
            assert a[0] == [1] and x.shape[1] == 2
            emit(13, r(x), math.prod(x.shape[2:]))
        elif op == 'repeat':
            axis, = [i for i, v in enumerate(a[0]) if v != 1]
            emit(14, r(x), math.prod(x.shape[axis:]), a[0][axis])
        elif op == 'zero_':
            emit(19)
        elif op == 'constant_pad_nd':
            assert len(a) == 1 or a[1] == 0
            if not any(a[0]):
                emit(17, r(x))
            elif len(a[0]) == 6:
                assert a[0][:3] == [0]*3 and a[0][4] == 0
                emit(36, r(x), *x.shape[-3:], *y.shape[-3:-1])
            else:
                assert a[0][::2] == [0, 0]
                emit(36, r(x), *x.shape[-2:], 1, *y.shape[-2:])
        elif op in ('index_select', 'index'):
            if op == 'index':
                idx, = a[0]
            else:
                assert a[0] == 0
                idx = a[1]
            assert idx.ndim == 1 and idx.untyped_storage() not in self.addr
            emit(23, r(x), r(idx), math.prod(x.shape[1:]))
        elif op == 'rms_adaln':
            scale, shift, eps = a
            assert scale.numel() == shift.numel() == x.shape[-1]
            emit(52, r(x), x.shape[-1], bits(eps), r(scale), r(shift))
        elif op == 'apply_rope1_':
            assert x.shape[0] == 1 and a[0].numel() == 2*x.shape[1]*x.shape[-1]
            emit(24, r(x), r(a[0]), x.shape[-1], x.shape[-2])
        elif op == 'index_put_':
            mask, = a[0]
            assert mask.dtype == torch.bool and mask.shape == x.shape
            emit(15, r(x), r(mask), r(a[1]))
        elif op in ('add', 'add_', 'sub', 'mul', 'mul_', 'div', 'gt', 'pow'):
            other = a[0] if isinstance(a[0], torch.Tensor) else torch.tensor(float(a[0]))
            if (self.links is not None and op in ('mul', 'mul_') and x.shape == y.shape
                    and x.ndim >= 2 and other.numel() == x.shape[-1] > 1
                    and other.shape[-1] == x.shape[-1]):
                emit(28, r(x), r(other), x.shape[-1])
                return
            # A shifted window mask repeated in every transformer layer is
            # binary. Store its exact -100/0 values in one bit per element.
            if (op == 'add_' and other.ndim == 3 and n >= 1 << 20
                    and n % 32 == 0 and other.shape == y.shape
                    and other.untyped_storage() not in self.addr):
                mask = other.detach().numpy()
                if np.all((mask == -100) | (mask == 0)):
                    packed = np.packbits(mask != 0, bitorder='little').view('<f4')
                    emit(27, r(x), r(torch.from_numpy(packed)))
                    return
            def broadcast(t):
                if t.shape == y.shape or t.numel() == 1:
                    return r(t)
                p = Address(n)
                self.emit(3, n, p, r(t), *layout(t.contiguous().expand(y.shape)))
                return p
            emit(16, broadcast(x), broadcast(other),
                 ['add', 'sub', 'mul', 'div', 'gt', 'pow'].index(op.rstrip('_')),
                 int(x.numel() == 1) + 2*int(other.numel() == 1))
        elif op == 'copy_':
            emit(17, r(a[0].expand(y.shape)))
        elif op in ('clone', '_to_copy', 'contiguous'):
            if not x.is_contiguous() and x.untyped_storage() in self.addr:
                # Materialise the view directly into the clone.
                emit(3, self.address(x), *layout(x))
            else:
                emit(17, r(x))
        else:
            if op in ('clamp_min', 'clamp') and len(a) == 1:
                op, a = 'clamp', [a[0], float('inf')]
            unary = ['relu', 'leaky_relu', 'neg', 'abs', 'tanh', 'sigmoid', 'exp', 'gelu',
                     'clamp', 'silu', 'rsqrt', 'sqrt', 'reciprocal', 'sin', 'cos']
            if op.rstrip('_') not in unary:
                raise NotImplementedError((op, x.shape, a[1:]))
            emit(18, r(x), unary.index(op.rstrip('_')), *map(bits, a))

    def head_norm(self, x, layer, y):
        self.emit(53, y.numel(), self.address(y), self.address(x), x.shape[2],
                  bits(layer.eps), self.read(layer.weight), x.shape[1], x.stride(0))

    def head_conv(self, x, layer, y):
        assert x.ndim == y.ndim == 5 and x.shape[2] == y.shape[2] == 1
        assert layer.groups == 1 and layer.dilation == (1, 1, 1)
        if self.size + self.linked >= 4 * 1024**2:
            self.flush()
        weight, link = self.matrix(layer.weight)
        assert link[0] == 2
        self.emit(40, y.numel(), self.address(y), weight, self.read(x), self.read(layer.bias),
                  y.shape[1], math.prod(y.shape[2:]), x.shape[1]*9, y.shape[0],
                  *reversed(x.shape[2:]), *reversed(y.shape[2:]), 3, 3, 1,
                  layer.stride[2], layer.stride[1], 1, layer.padding[2], layer.padding[1], 0,
                  x.shape[1], 0, 10, *link[1:])

    def local_match(self, left, right, radius):
        # Materialising [H*W,128,81] twice takes 2.7 GB at 1080p.
        from src.pytorch.InterpolateArchs.GMFSS.gmflow.matching import local_correlation_softmax
        with torch._C._DisableTorchDispatch():
            flow, probability = local_correlation_softmax(left, right, radius)
            flow = flow.contiguous()
            _, c, h, w = left.shape
            assert radius == 4 and left.shape[0] == 2
            n = h*w*81
            scores = Address(n)
            prob = Address(n)
            a, b, out = self.read(left), self.read(right), self.address(flow)
            for i in range(2):
                self.emit(25, n, scores, a+i*c*h*w, b+i*c*h*w, w, h, c)
                self.emit(51, n, prob, scores, 81, 1)
                self.emit(26, 2*w*h, out+i*2*w*h, prob, w, h)
            return flow, probability

    def splat(self, x, flow, metric, strMode):
        from src.pytorch.InterpolateArchs.util.softsplat_torch import softsplat
        assert strMode in ('soft', 'linear-zeroeps') and x.shape[0] == 1
        linear = int(strMode == 'linear-zeroeps')
        with torch._C._DisableTorchDispatch():
            y = softsplat(x, flow, metric, strMode)
            c, h, w = x.shape[1:]
            buf = Address((c+1)*h*w)
            self.emit(19, (c+1)*h*w, buf)
            self.emit(20, (c+1)*h*w, buf, self.read(x), self.read(flow), self.read(metric), w, h, c, linear)
            y = y.contiguous()
            self.emit(21, y.numel(), self.address(y), buf, y.numel(), h*w, linear)
            return y


def basicvsr_x2(path, spynet_from=None):
    """MCFT-Net public REDS x2 adaptation of BasicSR BasicVSR++."""
    from src.basicvsrpp.model import BasicVSRPlusPlus
    net = BasicVSRPlusPlus().eval()
    state = {}
    for key, value in torch.load(path, map_location="cpu", weights_only=True)['params'].items():
        if key.startswith("spynet.basic_module."):
            parts = key.split(".")
            parts[-2] = str(int(parts[-2]) // 2) + ".conv"
            key = ".".join(parts)
        for i in (1, 2):
            key = key.replace(f"upconv{i}.", f"upsample{i}.upsample_conv.")
        state[key] = value
    net.load_state_dict(state, strict=True)
    if spynet_from is not None:
        # Explicit hybrid. Preserve the x2 reconstruction, replacing only
        # optical flow with the pretrained REDS4 network. Never alter the files.
        source = torch.load(spynet_from, map_location="cpu", weights_only=True)["state_dict"]
        prefix = "generator.spynet."
        net.spynet.load_state_dict({k[len(prefix):]: v for k, v in source.items()
                                    if k.startswith(prefix)}, strict=True)

    def restore(x, trace):
        feats = {"spatial": list(net.feat_extract(x).split(1))}
        if len(x) == 1:
            # Single-frame key evaluation, keeping all four reconstruction
            # branches but omitting optical flow and temporal alignment.
            forward = backward = x.new_empty((1, 0, 2, *x.shape[-2:]))
        else:
            forward, backward = net.compute_flow(x[None])
        for stage in (1, 2):
            for direction, flow in (("backward", backward), ("forward", forward)):
                name = f"{direction}_{stage}"
                feats[name] = []
                net.propagate(feats, flow, name)
        # The x2 checkpoint retains the unused second upsampler in its state dict.
        outputs = []
        for i in range(len(x)):
            hr = net.reconstruction(torch.cat([seq[i] for seq in feats.values()], 1))
            hr = net.lrelu(net.upsample1(hr))
            outputs.append(net.conv_last(net.lrelu(net.conv_hr(hr))))
        skip = torch.nn.functional.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return torch.cat(outputs) + skip

    return restore


def load(args):
    sys.path.insert(0, str(args.source.resolve()))
    if args.model == 'basicvsr-x2':
        return basicvsr_x2(args.weights, args.spynet_from)
    if args.model == 'basicvsr':
        from src.basicvsrpp.model import load_basicvsrpp_model
        net = load_basicvsrpp_model(str(args.weights))[0].eval()
        return lambda x, trace: net(x.unsqueeze(0))[0]
    if args.model == 'gimm':
        from gimm_reference import load_gimm
        return load_gimm(args)
    if args.model == 'gmfss':
        from src.pytorch.InterpolateArchs.GMFSS.GMFSS import GMFSS
        net = GMFSS(str(args.weights), width=args.size, height=args.height,
                    dtype=torch.float32, device='cpu', scale=args.flow_scale, max_timestep=0.5)
        for part in (net.flownet, net.metricnet, net.fusionnet, net.feat_ext, net.ifnet):
            if part is not None:
                part.eval()
        def interpolate(x, trace):
            net.reset_cache_after_transition()
            if not trace:
                return net.forward(x[:1], x[1:2], torch.tensor(0.5))
            from unittest.mock import patch
            from src.pytorch.InterpolateArchs.GMFSS.gmflow import gmflow
            from src.pytorch.InterpolateArchs.GMFSS.util import MyPReLU
            net.warp = trace.splat
            # GMFlow can share the encoder and coarse transformer for both
            # directions. The reference path keeps the original two calls.
            forward, pending = net.flownet.forward, []

            def bidirectional(a, b):
                if not pending:
                    pending.extend(forward(a, b, pred_bidir_flow=True).chunk(2))
                return pending.pop(0)

            # The checkpoints use one slope per layer. Lower the hand-written
            # max(x, 0) - a * max(-x, 0) to a single scalar activation.
            original = MyPReLU.forward

            def activate(layer, x):
                if layer.weight.numel() != 1:
                    return original(layer, x)
                with torch._C._DisableTorchDispatch():
                    slope = layer.weight.item()
                return torch.nn.functional.leaky_relu(x, slope)

            with patch.object(MyPReLU, 'forward', activate), \
                    patch.object(gmflow, 'local_correlation_softmax', trace.local_match), \
                    patch.object(net.flownet, 'forward', bidirectional):
                y = net.forward(x[:1], x[1:2], torch.tensor(0.5))
                assert not pending
                return y
        return interpolate
    from seedvr_reference import load_seed
    return load_seed(args.weights, args.seed_fp8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["gimm", "gmfss", "basicvsr", "basicvsr-x2", "seedvr2"])
    parser.add_argument("source", type=Path, help="VideoEnhancer backend or ComfyUI root")
    parser.add_argument("weights", type=Path)
    parser.add_argument("size", type=int, help="input width")
    parser.add_argument("--gimm-source", type=Path, help="GIMM-VFI checkout for the FlowFormer models")
    parser.add_argument("--spynet-from", type=Path,
                        help="BasicVSR++ x2 only. Replace SPyNet with the REDS4 checkpoint flow network.")
    parser.add_argument("--height", type=int, help="GMFSS padded height, defaults to width")
    parser.add_argument("--flow-scale", type=float, choices=[0.5, 1.], default=1.,
                        help="GMFSS only. A half-size motion search changes the model output.")
    parser.add_argument("input", type=Path, help="raw planar RGB float32 [T,3,H,W]")
    parser.add_argument("output", type=Path, help="reference float32")
    parser.add_argument("--export", type=Path, help="write native cache alongside reference")
    parser.add_argument("--seed-fp8", action="store_true",
                        help="Use the row-scaled E4M3FN SeedVR2 checkpoint for both reference and graph")
    args = parser.parse_args()
    if args.seed_fp8 and args.model != "seedvr2":
        parser.error("--seed-fp8 requires SeedVR2")
    if args.spynet_from is not None and args.model != "basicvsr-x2":
        parser.error("--spynet-from is only supported for basicvsr-x2")
    args.height = args.height if args.height is not None else args.size
    if args.model == 'gimm':
        if min(args.size, args.height) < 256 or args.size % 128 or args.height % 128:
            parser.error("GIMM needs dimensions >=256 and divisible by 128")
    elif args.model == 'gmfss':
        pad = int(64 / args.flow_scale)
        if min(args.size, args.height) < 128 or args.size % pad or args.height % pad:
            parser.error(f"GMFSS needs padded dimensions divisible by {pad}")
    elif args.flow_scale != 1:
        parser.error("--flow-scale needs GMFSS")
    elif args.size not in (128, 256) or args.height != args.size:
        parser.error("Super-resolution uses a square 128 or 256 tile")
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    torch.set_num_threads(6)
    with torch.no_grad():
        run = load(args)
        torch.set_float32_matmul_precision("highest")
        x = torch.from_numpy(np.fromfile(args.input, '<f4').reshape(-1, 3, args.height, args.size))
        if args.model.startswith('basicvsr'):
            minimum = 1 if args.model == 'basicvsr-x2' else 2
            if not minimum <= len(x) <= 5:
                parser.error(f"BasicVSR++ expects a window of {minimum} to 5 frames")
        if args.model in ('gmfss', 'gimm') and len(x) != 2:
            parser.error("Interpolation expects a frame pair")
        if args.export:
            links = None
            if args.model == 'seedvr2':
                from seedvr_reference import SeedLinks
                links = SeedLinks(args.weights, args.seed_fp8)
            with args.export.open('wb') as f:
                # Keep recurrent grids in one bank. Splitting a 1080p
                # FlowFormer graph duplicates >480 MiB of identical data.
                full_gimm = args.model == 'gimm' and args.size > 256
                with Graph(x, f, links, full_gimm=full_gimm) as trace:
                    y = run(x, trace)
                trace.finish(y)
        else:
            y = run(x, None)
        if not torch.isfinite(y).all():
            raise ValueError('Non-finite reference')
        print(tuple(y.shape), y.min().item(), y.max().item())
        y.contiguous().numpy().tofile(args.output)


if __name__ == '__main__':
    main()
