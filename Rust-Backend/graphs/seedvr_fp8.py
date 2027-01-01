"""SeedVR2 W8A16 reference. Only the current projection is expanded on CPU."""
import hashlib
import json

import torch

CHECKPOINT = "seedvr2_3b_stsr_fp8_e4m3fn_row"
DIGEST = "1faaebbbeb5db9ba9f3bf47a411fc65ec6c80ed383861b7d1b38e1735e4c344d"


def load(dit, directory):
    from safetensors.torch import load_file
    path = directory / (CHECKPOINT + ".safetensors")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError("Unexpected SeedVR2 E4M3FN checkpoint")
        f.seek(0)
        entries = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        base = f.tell()
    state = load_file(path)
    scales = {k[:-6]: state.pop(k) for k in list(state) if k.endswith(".scale")}
    if len(scales) != 210:
        raise ValueError("Expected 210 E4M3FN projections")
    for name, tensor in state.items():
        if name not in scales and tensor.is_floating_point():
            state[name] = tensor.float()
    dit.load_state_dict(state, assign=True)
    rows = []
    for name, scale in scales.items():
        layer = dit.get_submodule(name.removesuffix(".weight"))
        if (layer.weight.dtype != torch.float8_e4m3fn or layer.weight.ndim != 2
                or scale.dtype != torch.float32 or scale.shape != layer.weight.shape[:1]):
            raise ValueError(f"Invalid E4M3FN row scaling for {name}")
        rows.append((layer, scale, base + entries[name]["data_offsets"][0]))
    return rows


def projection(layer, scale, offset, trace):
    def project(x):
        with torch._C._DisableTorchDispatch():
            y = torch.nn.functional.linear(x, layer.weight.float()) * scale
            if layer.bias is not None:
                y.add_(layer.bias)
            # The first text QKV depends only on the fixed prompt. Fold it
            # using this same quantized checkpoint, just like the CPU path.
            if trace is not None and x.untyped_storage() in trace.addr:
                n, k = layer.weight.shape
                trace.check_block()
                trace.linked += n * k
                trace.emit(41, y.numel(), trace.address(y), trace.read(x), 0,
                           trace.read(layer.bias), x.numel() // k, n, k, 1)
                trace.ops[-1][27:30] = 7, offset % (1 << 30), offset >> 30
            return y
    return project
