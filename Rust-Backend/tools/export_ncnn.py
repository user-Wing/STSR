"""离线导出浮点 NCNN 单帧网络，使用原始 .param 和 .bin 建立缓存键。"""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import helper as h, numpy_helper
from prepare import cache, identity


def translate(path, stream):
    rows = path.read_text().splitlines()
    if rows[0].strip() != "7767517" or int(rows[1].split()[0]) != len(rows)-2:
        raise ValueError("invalid NCNN graph")
    nodes, weights, names = [], [], {}

    def constant(value, dtype=np.float32):
        name = f"param{len(weights)}"
        a = np.asarray(value, dtype=dtype)
        if not np.isfinite(a).all():
            raise ValueError("non-finite initializer")
        weights.append(numpy_helper.from_array(a, name))
        return name

    def op(kind, *inputs, **kwargs):
        out = f"node{len(nodes)}"
        nodes.append(h.make_node(kind, inputs, [out], **kwargs))
        return out

    def read(n, dtype="<f4"):
        data = np.fromfile(stream, dtype=dtype, count=n)
        if data.size != n:
            raise ValueError("truncated weights")
        return data

    for line in rows[2:]:
        kind, _, n, m, *args = line.split()
        n, m = int(n), int(m)
        a = [names[i] for i in args[:n]]
        targets = args[n:n+m]
        p = dict(s.split("=") for s in args[n+m:])
        if kind == "Input":
            if names:
                raise ValueError("multiple inputs")
            out = "rgb"
            # Waifu2x 的六层有效卷积及反卷积损失 28 个输出像素。
            if p == {"0": "156", "1": "156", "2": "3"}:
                pad = constant([0,0,7,7,0,0,7,7], np.int64)
                out = op("Pad", out, pad, mode="edge")
        elif kind == "Split":
            out = a[0]
        elif kind == "MemoryData" and p == {"0":"1", "1":"1", "2":"3"}:
            out = constant(read(3).reshape(1,3,1,1))
        elif kind in ("Convolution", "Deconvolution"):
            tag = read(1, "<u4")[0]
            if tag not in (0, 0x01306B47) or p.get("8","0") != "0":
                raise ValueError("only floating-point convolutions supported")
            co, k = int(p["0"]), int(p["1"])
            pad, stride = int(p.get("4",0)), int(p.get("3",1))
            if (p.get("5") != "1" or int(p.get("11",k)) != k or int(p.get("13",stride)) != stride
                    or any(int(p.get(i,1)) != 1 for i in ("2","12"))
                    or any(int(p.get(i,pad)) != pad for i in ("14","15","16"))):
                raise ValueError("unsupported convolution geometry")
            w = read(int(p["6"]), "<f2" if tag else "<f4").reshape(co,-1,k,k)
            stream.seek(-stream.tell() % 4, 1)
            transpose = kind == "Deconvolution"
            out = op("ConvTranspose" if transpose else "Conv", a[0],
                     constant(w.swapaxes(0,1) if transpose else w), constant(read(co)),
                     pads=[pad]*4, strides=[stride]*2)
            act = int(p.get("9",0))
            if act == 2:
                out = op("LeakyRelu", out, alpha=float(p["-23310"].split(",")[1]))
            elif act:
                out = op({1:"Relu",4:"Sigmoid"}[act], out)
        elif kind == "Swish":
            out = op("Mul", a[0], op("Sigmoid", a[0]))
        elif kind == "Sigmoid":
            out = op("Sigmoid", *a)
        elif kind == "Concat":
            out = op("Concat", *a, axis=int(p.get("0",0))+1)
        elif kind == "PixelShuffle" and p.get("1","0") == "0":
            out = op("DepthToSpace", *a, blocksize=int(p["0"]), mode="CRD")
        elif kind == "BinaryOp":
            if p.get("1") == "1":
                a.append(constant(float(p["2"])))
            out = op({0:"Add",1:"Sub",2:"Mul",3:"Div"}[int(p.get("0",0))], *a)
        elif kind == "Eltwise" and p["0"] == "1":
            coeff = [float(x) for x in p["-23301"].split(",")[1:]]
            out = op("Add", *(op("Mul", x, constant(c)) for x,c in zip(a, coeff, strict=True)))
        elif kind == "Interp" and p["0"] == "1":
            scales = constant([1,1,float(p["1"]),float(p["2"])])
            out = op("Resize", *a, "", scales, mode="nearest",
                     nearest_mode="floor", coordinate_transformation_mode="asymmetric")
        elif kind == "Clip":
            out = op("Clip", *a, constant(float(p["0"])), constant(float(p["1"])))
        elif kind == "Reduction" and p.get("0") == "3" and p.get("-23303") == "2,1,2":
            out = op("GlobalAveragePool", *a)
        elif kind == "Padding":
            top,bottom,left,right = (int(p[str(i)]) for i in range(4))
            if max(top,bottom,left,right) < 0:
                # DirectML 对负填充的执行结果有偏差，显式使用裁剪。
                out = op("Slice", *a, constant([-top,-left], np.int64),
                         constant([bottom,right], np.int64), constant([2,3], np.int64))
            else:
                pad = constant([0,0,top,left,0,0,bottom,right], np.int64)
                out = op("Pad", *a, pad, mode={0:"constant",2:"reflect"}[int(p.get("4",0))])
        else:
            raise ValueError(f"unsupported layer: {line}")
        names.update(dict.fromkeys(targets, out))
    if stream.read(1):
        raise ValueError("unconsumed weights")
    graph = h.make_graph(nodes, path.stem,
                         [h.make_tensor_value_info("rgb", onnx.TensorProto.FLOAT, [1,3,128,128])],
                         [h.make_tensor_value_info(out, onnx.TensorProto.FLOAT, [1,3,None,None])], weights)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model)
    return model


def check(exe, path, graph):
    import ncnn
    from verify import run

    ff = ("ffmpeg", "-v", "error", "-noauto_conversion_filters")
    with TemporaryDirectory() as directory:
        source = Path(directory) / "input.mkv"
        run(*ff, "-f", "lavfi", "-i", "testsrc2=size=128x128:rate=24,format=yuv444p12le,"
            "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=limited",
            "-frames:v", 1, "-c:v", "ffv1", "-level", 3, source)
        raw = run(*ff, "-i", source, "-vf", "zscale=matrix=709:range=limited,format=yuv444p16le",
                  "-frames:v", 1, "-c:v", "rawvideo", "-f", "rawvideo", "-")
        frames = {d: run(exe, "--input", source, "--model", graph, "--depth", d, "--frames", 1)
                  for d in (10, 12, 16)}
    y, u, v = np.frombuffer(raw, "<u2").astype(np.float32).reshape(3, 128, 128)
    y, u, v = (y-4096)/56064, (u-32768)/57344, (v-32768)/57344
    rgb = np.stack([y+1.5748*v, y-.18732427*u-.46812427*v, y+1.8556*u])
    net = ncnn.Net()
    net.opt.num_threads = 3
    net.opt.use_int8_inference = False
    net.opt.use_fp16_storage = net.opt.use_fp16_arithmetic = False
    net.opt.use_winograd_convolution = False
    params = []
    for line in path.read_text().splitlines():
        if line.startswith("Input") and "0=156 1=156 2=3" in line:
            rgb = np.pad(rgb, ((0,0),(7,7),(7,7)), mode="edge")
        if line.startswith("Padding") and "0=-" in line:
            # 本机 NCNN 读 CUGAN 负填充会退出，内存中换成相同边界的 Crop。
            top, bottom, left, right = [-int(x.split("=")[1]) for x in line.split()[6:10]]
            line = ("Crop " + " ".join(line.split()[1:6]) +
                    f" -23309=2,{top},{left} -23310=2,-{bottom},-{right} -23311=2,1,2")
            net.opt.use_packing_layout = False
        params.append(line)
    if any(line.startswith("PReLU") for line in params):
        rgb = rgb.clip(0, 1)  # 与 Compact 执行器的输入域一致。
    if net.load_param_mem("\n".join(params)+"\n") or net.load_model(str(path.with_suffix(".bin"))):
        raise ValueError("NCNN reference loading failed")
    with net.create_extractor() as ex:
        if ex.input(net.input_names()[0], ncnn.Mat(rgb).clone()):
            raise ValueError("NCNN input failed")
        status, result = ex.extract(net.output_names()[0])
        if status:
            raise ValueError("NCNN output failed")
        r, g, b = np.asarray(result).copy()
    y = .2126*r + .7152*g + .0722*b
    ref = np.stack([16+219*y, 128+(b-y)*(224/1.8556), 128+(r-y)*(224/1.5748)])
    for depth, data in frames.items():
        header, payload = data.split(b"\nFRAME\n", 1)
        if f"C444p{depth}".encode() not in header:
            raise ValueError(f"expected {depth}-bit Y4M")
        peak = 2**depth - 1
        codes = (ref * 2**(depth-8)).round().clip(0, peak)
        output = np.frombuffer(payload, "<u2").reshape(codes.shape)
        mse = np.mean((codes.astype(np.float64)-output)**2)
        psnr = -10*np.log10(mse/peak**2) if mse else np.inf
        print(path.name, depth, f"{psnr:.3f} dB", flush=True)
        if not psnr >= 60:
            raise ValueError(f"PSNR {psnr:.3f} below 60 dB")


def export(path, exe):
    with path.with_suffix(".bin").open("rb") as stream:
        model = translate(path, stream)
    target = cache() / (identity(path) + ".onnx")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        temp = Path(tmp) / "test.onnx"
        onnx.save(model, temp)
        if exe:
            check(exe, path, temp)
        temp.replace(target)
    print(path.name, "FP32", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--verify", type=Path, metavar="ENHANCE_EXE")
    args = parser.parse_args()
    failed = False
    for source in args.files:
        try:
            param = source.with_suffix(".param")
            if args.verify and (cache() / (identity(param) + ".compact")).is_file():
                check(args.verify, param, param)
            else:
                export(param, args.verify)
        except Exception as e:
            print(source.name, str(e), file=sys.stderr)
            failed = True
    sys.exit(int(failed))
