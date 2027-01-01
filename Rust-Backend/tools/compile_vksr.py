"""Compile a fixed single-image SR graph to the Vulkan VG01 instruction set.

Offline only. ORT folds shape computations and constant attention masks. Runtime
files contain FP32 tensors and bounded operations, never ONNX or shader code.
"""
import argparse
from collections import Counter
import hashlib
from math import prod, ceil
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
import onnx
from onnx import numpy_helper, helper
import onnxruntime as ort

NONE = 0xffffffff
WEIGHT = 1 << 31


def fixed_graph(path, target):
    model = onnx.load(path)
    graph = model.graph
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError("Expected one image input and output")
    for d, v in zip(graph.input[0].type.tensor_type.shape.dim, (1, 3, 128, 128)):
        if not d.dim_value:
            d.dim_value = v
    for d in graph.output[0].type.tensor_type.shape.dim:
        d.Clear()
    del graph.value_info[:]
    opt = ort.SessionOptions()
    opt.log_severity_level = 3
    opt.intra_op_num_threads = 2
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opt.optimized_model_filepath = str(target)
    ort.InferenceSession(model.SerializeToString(), opt, providers=["CPUExecutionProvider"])


def strides(shape):
    return [prod(shape[i+1:]) for i in range(len(shape))]


def padded(values):
    if len(values) > 8:
        raise ValueError("Tensor rank exceeds 8")
    return [*values, *([0] * (8-len(values)))]


def fbits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def require(cond, what):
    if not cond:
        raise ValueError(f"Unsupported {what}")


class Compiler:
    def __init__(self, graph):
        self.graph = graph
        self.size = {v.name: tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
                     for v in [*graph.input, *graph.output, *graph.value_info]}
        self.const = {v.name: numpy_helper.to_array(v) for v in graph.initializer}
        self.size.update({k: v.shape for k, v in self.const.items()})
        self.weights = bytearray()
        self.offsets = {}
        self.live = {}
        self.base = {"": NONE}
        self.steps = []
        self.peak = 0

    def alloc(self, name, count=None):
        # First fit over currently live activation ranges. Views share a range.
        if count is None:
            count = prod(self.size[name])
        require(count > 0, f"dynamic output {name}")
        pos = 0
        for start, end in sorted(self.live.values()):
            if pos + count <= start:
                break
            pos = max(pos, end)
        end = pos + (count+15)//16*16
        self.live[name] = (pos, end)
        self.peak = max(end, self.peak)
        if name is not None:
            self.base[name] = pos
        return pos

    def weight(self, a):
        # Exporters often repeat identical attention masks at each layer.
        values = np.ascontiguousarray(a, dtype="<f4")
        key = hashlib.sha256(values).digest()
        if key in self.offsets:
            return self.offsets[key]
        address = WEIGHT + len(self.weights)//4
        self.weights.extend(memoryview(values).cast("B"))
        self.offsets[key] = address
        return address

    def addr(self, name):
        if name not in self.base:
            self.base[name] = self.weight(self.const[name])
        return self.base[name]

    def emit(self, kernel, grid, *args):
        if isinstance(grid, int):
            # A flat grid may exceed Vulkan's 65535 workgroup limit per axis.
            x = min(grid, 65535)
            grid = (x, ceil(grid/x), 1)
        require(len(args) <= 32 and 1 <= min(grid) and max(grid) <= 65535, "dispatch")
        words = [kernel, *grid, *args, *([0] * (32-len(args)))]
        self.steps.append(struct.pack("<36I", *(int(i) & 0xffffffff for i in words)))

    def element(self, op, dst, n, src, *args):
        self.emit(0, ceil(n/128), op, dst, n, src, *args)

    def view(self, dst, src, shape, read, write=None):
        self.element(17, dst, prod(shape), src, len(shape), *padded(shape),
                     *padded(read), *padded(strides(shape) if write is None else write))

    def convert(self, node):
        typ, inputs = node.op_type, node.input
        name = node.output[0]
        attr = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        shape = self.size[name]
        x = self.size[inputs[0]]
        a = self.addr(inputs[0])
        n = prod(shape)
        def val(i, default=None):
            if i >= len(inputs) or not inputs[i]:
                return default
            return self.const[inputs[i]]
        def arg(i):
            return self.addr(inputs[i]) if i < len(inputs) else NONE
        if (typ in ("Reshape", "Squeeze", "Unsqueeze", "Identity", "Flatten")
                or (typ == "Cast" and attr["to"] in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16))
                or (typ == "Pad" and not np.any(val(1)))):
            require(n == prod(x), typ)
            self.base[name] = a
            if inputs[0] in self.live:
                self.live[name] = self.live[inputs[0]]
            return
        if typ == "Split":
            axis = attr.get("axis", 0)
            st = strides(x)
            for item in node.output:
                size = self.size[item]
                self.view(self.alloc(item), a, size, st)
                a += size[axis]*st[axis]
            return
        d = self.alloc(name)
        point = {"Add": 2, "Sub": 3, "Mul": 4, "Div": 5, "Pow": 6,
                 "Relu": 7, "LeakyRelu": 8, "PRelu": 9, "Sigmoid": 10,
                 "Tanh": 11, "Softplus": 12, "Sqrt": 13, "Erf": 14,
                 "Clip": 15, "Expand": 16, "Abs": 24, "Neg": 25, "Exp": 26}
        if typ in point:
            op = point[typ]
            binary = op in (2, 3, 4, 5, 6, 9)
            y = self.size[inputs[1]] if binary else shape
            def broadcast(v):
                v = (1,)*(len(shape)-len(v)) + v
                require(all(i == j or i == 1 for i, j in zip(v, shape)), "broadcast")
                return padded([s if k != 1 else 0 for s, k in zip(strides(v), v)])
            rank = 0 if shape == x == y else len(shape)
            lo, hi = attr.get("alpha", .01), 0
            if typ == "Clip":
                lo = np.asarray(val(1, attr.get("min", -np.inf))).item()
                hi = np.asarray(val(2, attr.get("max", np.inf))).item()
            self.element(op, d, n, a, arg(1) if binary else NONE, rank,
                         *padded(shape), *broadcast(x), *broadcast(y), fbits(lo), fbits(hi))
        elif typ == "Transpose":
            self.view(d, a, shape, [strides(x)[i] for i in attr["perm"]])
        elif typ == "Slice":
            st = strides(x)
            for start, axis, step in zip(val(1), val(3, range(len(val(1)))), val(4, [1]*len(val(1)))):
                start, _, step = slice(int(start), None, int(step)).indices(x[axis])
                a += start*st[axis]
                st[axis] *= step
            self.view(d, a, shape, st)
        elif typ == "Concat":
            axis = attr["axis"]
            target = strides(shape)
            for item in inputs:
                size = self.size[item]
                self.view(d, self.addr(item), size, strides(size), target)
                d += size[axis]*target[axis]
        elif typ == "Gather":
            axis = attr.get("axis", 0) % len(x)
            index = val(1)
            require(np.all((-x[axis] <= index) & (index < x[axis])), "index")
            self.element(18, d, n, a, self.weight(index % x[axis]), x[axis],
                         prod(x[axis+1:]), index.size)
        elif typ == "ScatterND":
            # RealPLKSR replaces the first channels of an NCHW tensor.
            idx = val(1).reshape(-1, 2)
            k = len(idx) * prod(x[2:])
            require(x[0] == 1 and np.all(idx[:,0] == 0) and np.array_equal(idx[:,1], np.arange(len(idx)))
                    and k == prod(self.size[inputs[2]]) and k < n, typ)
            self.view(d, arg(2), (k,), [1])
            self.view(d+k, a+k, (n-k,), [1])
        elif typ == "DepthToSpace":
            r = attr["blocksize"]
            _, c, h, w = shape
            require(attr["mode"] == b"CRD" and x[0] == 1, typ)
            self.view(d, a, (c, h//r, r, w//r, r),
                      [r*r*x[2]*x[3], x[3], r*x[2]*x[3], 1, x[2]*x[3]])
        elif typ == "Tile":
            require(all(i == 1 or j == 1 for i,j in zip(x,val(1))), typ)
            self.view(d, a, shape, [s if i != 1 else 0 for i,s in zip(x,strides(x))])
        elif typ == "GridSample" or (typ == "Resize" and attr["mode"] == b"linear"):
            require(len(x) == 4 and x[:2] == shape[:2], typ)
            if typ == "GridSample":
                require(attr["mode"] == b"bilinear" and attr["padding_mode"] == b"border"
                        and not attr.get("align_corners", 0)
                        and self.size[inputs[1]] == (x[0], *shape[2:], 2), typ)
            else:
                require(attr["coordinate_transformation_mode"] == b"half_pixel"
                        and not attr.get("antialias", 0) and len(inputs) > 3 and inputs[3], typ)
            self.element(28, d, n, a, arg(1) if typ == "GridSample" else NONE,
                         x[1], *x[2:], *shape[2:])
        elif typ == "Resize":
            require(attr["mode"] == b"nearest" and attr["nearest_mode"] == b"floor"
                    and attr["coordinate_transformation_mode"] == b"asymmetric"
                    and shape[:2] == x[:2] and shape[2]%x[2] == shape[3]%x[3] == 0, typ)
            self.element(19, d, n, a, *x[2:], *shape[2:])
        elif typ == "Pad" and attr.get("mode") in (b"reflect", b"edge"):
            pads = val(1)
            require(len(x) == 4 and len(pads) == 8 and not pads[[0,1,4,5]].any()
                    and np.all(pads >= 0) and prod(x[2:]) <= 2**24, typ)
            # A single spatial index map is shared by all channels.
            indices = np.arange(prod(x[2:])).reshape(x[2:])
            indices = np.pad(indices, pads.reshape(2,4)[:,2:].T, mode=attr["mode"].decode())
            self.element(18, d, n, a, self.weight(indices), prod(x[2:]), 1, indices.size)
        elif typ == "Pad":
            pads = val(1)
            require(attr.get("mode", b"constant") == b"constant" and len(pads) == 2*len(x), typ)
            self.element(20, d, n, a, len(x), *padded(shape), *padded(x), *padded(pads[:len(x)]),
                         fbits(np.asarray(val(2, 0)).item()))
        elif typ in ("MatMul","Gemm","Einsum"):
            y = self.size[inputs[1]]
            m, k, cols = x[-2], x[-1], shape[-1]
            batch = prod(shape[:-2])
            ta, tb = attr.get("transA",0),attr.get("transB",0)
            if typ == "Einsum":
                eq = attr["equation"].replace(b" ", b"")
                require(eq in (b"bhid,bhjd->bhij", b"bhij,bhjd->bhid"), typ)
                tb = eq == b"bhid,bhjd->bhij"
            require(not ta and attr.get("alpha",1)==attr.get("beta",1)==1, typ)
            require(prod(x[:-2]) in (1,batch) and prod(y[:-2]) in (1,batch) and
                    y[-2:] == ((cols,k) if tb else (k,cols)) and
                    (len(inputs)<3 or val(2).size == cols), typ)
            self.emit(1, (ceil(cols/32), ceil(m/32), batch), 2 if tb else 0,d,n,a,arg(1),arg(2),m,cols,k,
                      0 if prod(x[:-2])==1 else m*k, 0 if prod(y[:-2])==1 else k*cols)
        elif typ in ("MaxPool","AveragePool"):
            kh,kw = attr["kernel_shape"]
            pads = attr.get("pads",[0]*4)
            require(not attr.get("ceil_mode",0) and attr.get("dilations",[1,1]) == [1,1]
                    and attr.get("auto_pad",b"NOTSET") == b"NOTSET" and len(node.output) == 1
                    and (typ == "MaxPool" or not any(pads)), typ)
            self.element(23 if typ == "MaxPool" else 27, d,n,a,NONE,NONE,prod(shape[2:]),
                         *x[2:],shape[3],kh,kw,*pads[:2],*attr.get("strides",[1,1]),1,1,x[1])
        elif typ == "ConvTranspose":
            # Each output parity is a conventional convolution with a flipped
            # subkernel. Interleave the four planes while cropping the padding.
            w = val(1)
            ci, co, kh, kw = w.shape
            pads = attr.get("pads", [0]*4)
            require(len(x) == len(shape) == 4 and x[:2] == (1,ci) and shape[:2] == (1,co)
                    and kh == kw in (2,4) and len(pads) == 4 and min(pads) >= 0
                    and attr.get("group",1) == 1 and attr.get("strides") == [2,2]
                    and attr.get("dilations",[1,1]) == [1,1] and not any(attr.get("output_padding",[]))
                    and attr.get("auto_pad",b"NOTSET") == b"NOTSET" and "output_shape" not in attr
                    and not any(v % 2 for v in shape[2:]), typ)
            r = kh//2
            h, width = x[2:]
            rows, cols = h+r-1, width+r-1
            area = rows*cols
            kernel = w.reshape(ci,co,r,2,r,2).transpose(1,3,5,0,2,4)[...,::-1,::-1]
            bias = self.weight(np.repeat(val(2), 4)) if val(2) is not None else NONE
            tmp = self.alloc(None, 4*co*area)
            self.emit(1,(ceil(area/32),ceil(4*co/32),1),1,tmp,4*co*area,self.weight(kernel),
                      a,bias,4*co,area,ci*r*r,0,0,h,width,cols,r,r,r-1,r-1,1,1)
            oh, ow = shape[2:]
            for dy in range(2):
                for dx in range(2):
                    y, z = pads[0]+dy, pads[1]+dx
                    start = tmp + (2*(y%2)+z%2)*area + y//2*cols + z//2
                    self.view(d+dy*ow+dx, start, (co,oh//2,ow//2),
                              [4*area,cols,1], [oh*ow,2*ow,2])
            del self.live[None]
        elif typ == "Conv":
            y = self.size[inputs[1]]
            g = attr.get("group",1)
            h,w = x[-2:]
            kh,kw = y[-2:]
            dilation = attr.get("dilations",[1,1])
            require(len(x)==4 and attr.get("auto_pad",b"NOTSET")==b"NOTSET", typ)
            pp = [h,w,shape[3],kh,kw,*attr.get("pads",[0,0])[:2],*attr.get("strides",[1,1])]
            m,cols,k = y[0]//g,prod(shape[2:]),prod(y[1:])
            if g == y[0] == x[1]:
                self.element(22,d,n,a,arg(1),arg(2),cols,*pp,*dilation,x[1])
            else:
                require((x[0] == 1 or g == 1) and dilation == [1,1], typ)
                self.emit(1,(ceil(cols/32),ceil(m/32),g*x[0]),1,d,n,arg(1),a,arg(2),
                          m,cols,k,m*k if g>1 else 0,x[1]//g*h*w,*pp)
        elif typ in ("LayerNormalization","InstanceNormalization","Softmax","ReduceMean",
                     "ReduceL2","GlobalAveragePool","ReduceSum","ReduceMax"):
            mode = {"ReduceMean":0,"GlobalAveragePool":0,"Softmax":1,"LayerNormalization":2,
                    "InstanceNormalization":3,"ReduceL2":4,"ReduceSum":5,"ReduceMax":6}[typ]
            if typ.startswith("Reduce"):
                axes = sorted(int(i)%len(x) for i in attr.get("axes",val(1,range(len(x)))))
            elif typ in ("InstanceNormalization","GlobalAveragePool"):
                axes = list(range(2,len(x)))
            else:
                axes = [attr.get("axis",-1)%len(x)]
            require(axes==list(range(axes[0],axes[-1]+1)), typ)
            k,inner = prod(x[i] for i in axes),prod(x[axes[-1]+1:])
            count = prod(x)//k
            self.emit(2,count,mode,d,count,a,k,inner,arg(1) if mode in (2,3) else NONE,
                      arg(2) if mode in (2,3) else NONE,fbits(attr.get('epsilon',1.e-5)),x[1])
        else:
            raise ValueError(f"Unsupported operator {typ}")

    def encode(self, span=b""):
        src, dst = self.graph.input[0], self.graph.output[0]
        require(src.type.tensor_type.elem_type == dst.type.tensor_type.elem_type in (1, 10), "precision")
        x, y = self.size[src.name], self.size[dst.name]
        scale = y[-1]//x[-1]
        require(len(x)==4 and x[:2]==y[:2]==(1,3) and y[2]==scale*x[2]
                and y[3]==scale*x[3] and scale in (1,2,4), "image geometry")
        self.element(0,self.alloc(src.name),prod(x),0)
        refs = Counter(k for node in self.graph.node for k in node.input)
        for node in self.graph.node:
            try:
                self.convert(node)
            except Exception as e:
                raise ValueError(f"{node.op_type} {node.name}: {e}") from e
            for k in node.input:
                refs[k] -= 1
                if refs[k] == 0:
                    self.live.pop(k,None)
        self.element(1,0,prod(y),self.addr(dst.name))
        alignment = 32 if any(n.op_type=="Softmax" for n in self.graph.node) else 1
        if span:
            require(span.startswith(b"SP01") and scale == 2, "native SPAN layout")
            alignment = struct.unpack_from("<I", span, 4)[0]
        header = struct.pack("<4s7I",b"VS01" if span else b"VG01",x[3],x[2],scale,alignment,self.peak,
                             len(self.weights)//4,len(self.steps))
        data = header + b"".join(self.steps) + self.weights + span
        return data + hashlib.sha256(data).digest()


def compile_model(path, dst, folded=None, sr_pack=None):
    with tempfile.TemporaryDirectory() as td:
        native = b""
        if sr_pack is not None:
            # Only sr-pack can match the source digest to a specialized kernel.
            subprocess.run([str(sr_pack), "--out-dir", td, str(path)], check=True)
            native = next(Path(td).iterdir()).read_bytes()
            if native.startswith(b"SR01"):
                with dst.open("xb") as f:
                    f.write(native)
                return
        if folded is None:
            folded = Path(td)/"fixed.onnx"
            fixed_graph(path,folded)
        model = onnx.shape_inference.infer_shapes(onnx.load(folded),data_prop=True)
        compiler = Compiler(model.graph)
        payload = compiler.encode(native)
        print(path.name,len(compiler.steps),"steps",compiler.peak*4//1048576,"MiB",flush=True)
        with dst.open("xb") as f:
            f.write(payload)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--sr-pack",type=Path,help="sr-pack binary for verified 2x Compact or SPAN ONNX")
    args=parser.parse_args()
    compile_model(args.input,args.output,sr_pack=args.sr_pack)
