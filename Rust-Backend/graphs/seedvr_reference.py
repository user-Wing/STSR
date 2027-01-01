"""Small, deterministic SeedVR2-3B reference using ComfyUI's native model code."""
import torch


def load_seed(directory, fp8=False):
    import comfy.cli_args
    comfy.cli_args.args.cpu = True
    comfy.cli_args.args.use_pytorch_cross_attention = True
    import comfy.ops
    from comfy.ldm.seedvr import model, vae
    from safetensors.torch import load_file

    with torch.device('meta'):
        codec = vae.VideoAutoencoderKLWrapper()
        dit = model.NaDiT(norm_eps=1e-5, num_layers=32, mlp_type='swiglu',
                          vid_out_norm=True, device='meta', dtype=torch.float32,
                          operations=comfy.ops.disable_weight_init)
    codec.load_state_dict(load_file(directory / "seedvr2_ema_vae_fp16.safetensors"), assign=True)
    codec.eval().float()
    if fp8:
        import seedvr_fp8
        projections = seedvr_fp8.load(dit, directory)
    else:
        dit.load_state_dict(load_file(directory / "seedvr2_3b_fp16.safetensors"), assign=True)
        dit.float()
    dit.eval()
    codec.device = torch.device('cpu')

    # A one-frame causal VAE has no earlier frame. All three temporal
    # taps see the same image. Keep the original reference and encode the
    # filter sum as a link, avoiding a repeated volume and its padding.
    conv = vae.InflatedCausalConv3d

    def run(x, trace):
        if fp8:
            for layer, scale, offset in projections:
                layer.forward = seedvr_fp8.projection(layer, scale, offset, trace)
        if trace is None or len(x) != 1:
            return infer(x)
        from unittest.mock import patch
        forward = conv.forward

        def head(layer, inp, memory_state, memory_cache=None):
            if (not torch.is_tensor(inp) or inp.shape[2] != 1 or layer.temporal_padding != 1
                    or layer.kernel_size != (3, 3, 3) or memory_state == vae.MemoryState.ACTIVE):
                return forward(layer, inp, memory_state, memory_cache)
            with torch._C._DisableTorchDispatch():
                result = forward(layer, inp, memory_state, memory_cache).contiguous()
                trace.head_conv(inp, layer, result)
            return result

        # Keep Q/K as views of the same projection instead of copying a
        # full tensor for each broadcast, square and normalization.
        norm = comfy.ops.disable_weight_init.RMSNorm
        normalize = norm.forward

        def heads(layer, x):
            if (x.ndim != 3 or x.shape[2] != 128 or x.stride()[1:] != (x.shape[2], 1)
                    or x.untyped_storage() not in trace.addr or layer.eps is None
                    or layer.weight is None or tuple(layer.normalized_shape) != (x.shape[2],)):
                return normalize(layer, x)
            with torch._C._DisableTorchDispatch():
                result = normalize(layer, x).contiguous()
                trace.head_norm(x, layer, result)
            return result

        with patch.object(conv, 'forward', head), patch.object(norm, 'forward', heads):
            return infer(x)

    def infer(x):
        if len(x) not in (1, 5):
            raise ValueError("Expected one or five frames")
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            pixels = torch.nn.functional.interpolate(x, scale_factor=2, mode='bilinear',
                                                     align_corners=False)
            pixels = pixels.transpose(0, 1).unsqueeze(0) * 2 - 1
            moments = codec._encode(pixels, head_frames=None)
            z = codec.comfy_format_encoded(moments.chunk(2, dim=1)[0])
            cond = torch.cat([z, torch.ones_like(z[:, :1])], 1)
            noise = torch.randn(z.shape, generator=torch.Generator().manual_seed(0))
            velocity = dit(noise, torch.tensor([1000.]), dit.positive_conditioning[None],
                           condition=cond, transformer_options={'cond_or_uncond': [0]})
            restored = codec._decode(codec._unscaled(noise - velocity), tail_frames=None)
            return ((restored[0].transpose(0, 1) + 1) * 0.5).clamp(0, 1)
    return run

class SeedLinks:
    """Reference the original FP16 matrix payloads without storing them per graph."""
    def __init__(self, directory, fp8=False):
        import json
        import numpy as np
        self.matrices = {}
        if fp8:
            from seedvr_fp8 import CHECKPOINT
        self.fp8 = fp8
        dit = CHECKPOINT if fp8 else "seedvr2_3b_fp16"
        for source, name in enumerate((dit, 'seedvr2_ema_vae_fp16'), 1):
            path = directory / (name + '.safetensors')
            with path.open('rb') as f:
                header = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
                start = f.tell()
            data = np.memmap(path, mode='r', dtype='<f2', offset=start)
            for entry in header.values():
                if entry.get('dtype') != 'F16' or len(entry['shape']) < 2:
                    continue
                a, b = entry['data_offsets']
                w = data[a//2:b//2].reshape(entry['shape'])
                self.matrices.setdefault(w.shape, []).append((source, start+a, w))

    def find(self, x):
        import numpy as np
        if x.ndim < 2:
            return None
        # ATen addmm sees a transposed linear weight. Keep the stored order.
        y = x.detach().numpy()
        for transposed in range(2 if x.ndim == 2 else 1):
            value = y.T if transposed else y
            for source, offset, w in self.matrices.get(value.shape, ()):
                if w.flat[0] == value.flat[0] and np.array_equal(
                        w.astype('<f4').view('<u4'), value.view('<u4')):
                    tag = 11 if self.fp8 and source == 1 and transposed else source + 4*transposed
                    return (tag, offset % (1<<30), offset >> 30)
        raise ValueError(f'Matrix {tuple(x.shape)} not found in original SeedVR2 weights')
