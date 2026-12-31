"""仅测 AnimeVideoV3 的 18 层网络，常驻显存的 1080p 输入，不含重排、缩放与编解码。"""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import tensorrt as trt
import torch


def build(pack, log):
    data = pack.read_bytes()
    if hashlib.sha256(data).hexdigest() != "2b9ab1ca55ad91f6b838ecff83860943bcd50253223317beedb177610bbf3ff6":
        raise ValueError("Expected AnimeVideoV3 Compact weights")
    raw = np.frombuffer(data, "<f4", offset=24)
    weights = raw[:18*9*64*64].reshape(18, 3, 3, 64, 64)
    params = raw[weights.size:].reshape(18, 32, 64)
    builder = trt.Builder(log)
    net = builder.create_network(0)
    x = net.add_input("rgb", trt.float16, (1, 3, 1080, 1920))
    keep = []
    for i in range(18):
        c = 48 if i == 17 else 64
        w = weights[i, :, :, :3 if i == 0 else 64, :c].transpose(3, 2, 0, 1).copy()
        b = params[i, 0, :c].copy()
        keep.extend([w, b])
        conv = net.add_convolution_nd(x, c, (3, 3), w, b)
        conv.padding_nd = (1, 1)
        x = conv.get_output(0)
        if i != 17:
            slope = params[i, 16].astype(np.float16).reshape(1, c, 1, 1)
            keep.append(slope)
            constant = net.add_constant(slope.shape, slope)
            x = net.add_parametric_relu(x, constant.get_output(0)).get_output(0)
    x.name = "residual"
    net.mark_output(x)
    x.dtype = trt.float16
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1024 << 20)
    config.builder_optimization_level = 3
    return builder.build_serialized_network(net, config)


def bench(pack):
    log = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(log)
    engine = runtime.deserialize_cuda_engine(build(pack, log))
    ctx = engine.create_execution_context()
    stream = torch.cuda.Stream()
    print(trt.__version__, torch.cuda.get_device_name(), "non-default stream", flush=True)
    with torch.cuda.stream(stream):
        torch.manual_seed(0)
        rgb = torch.rand((1, 3, 1080, 1920), device="cuda", dtype=torch.float16)
        out = torch.empty((1, 48, 1080, 1920), device="cuda", dtype=torch.float16)
        ctx.set_tensor_address("rgb", rgb.data_ptr())
        ctx.set_tensor_address("residual", out.data_ptr())
        for n in [8, 24, 24, 24, 24]:
            start = time.perf_counter()
            for _ in range(n):
                if not ctx.execute_async_v3(stream.cuda_stream):
                    raise RuntimeError("TensorRT inference failed")
            stream.synchronize()
            if n == 24:
                print("net only", n, "frames", round(n/(time.perf_counter()-start), 3), "fps", flush=True)
        print("peak", out.abs().max().item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pack", type=Path)
    bench(parser.parse_args().pack)
