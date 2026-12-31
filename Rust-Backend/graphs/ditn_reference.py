"""仅在离线验证时运行。按训练时的 SDPA 计算 ISA，不读取导出器的缩放参数。"""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F


def attention(layer, x):
    q, k, v = layer.qkv(x.flatten(2).transpose(1, 2)).transpose(1, 2).chunk(3, dim=1)
    out = F.scaled_dot_product_attention(F.normalize(q, dim=-1), F.normalize(k, dim=-1), v)
    return layer.project_out(out.reshape_as(x))


path = Path(sys.argv[1])
base = path.parents[2] / "python/backend"
sys.path[:0] = [str(base), str(base / "src/pytorch")]
from src.pytorch.spandrel import ModelLoader

torch.set_num_threads(2)
model = ModelLoader().load_from_file(path).eval().model
layers = [m for m in model.modules() if type(m).__name__ == "ISA"]
if len(layers) != 4:
    raise ValueError("Expected four AniScale2 DITN ISA layers")
for layer in layers:
    layer.forward = attention.__get__(layer)
with torch.inference_mode():
    i = torch.arange(128 * 128).reshape(1, 1, 128, 128)
    rgb = (i * torch.tensor([3, 5, 7]).reshape(1, 3, 1, 1) % 65536).float() / 65535
    sys.stdout.buffer.write(model(rgb).numpy().tobytes())
