"""VOVR-Fast (g02) conversion. PyTorch CPU is used only to read the checkpoints."""
import hashlib
import json
from pathlib import Path
import sys
import torch
from half_pack import write_pack

EXPECTED = {
    'dit_g02_2k_ema.pt': '99faf81bca34ab6351fcce2a60f1d9b2299bdb7d4638a304e5fdeb35df1636fe',
    'tae_bi_ema.pt': 'f7a3d49cb5458a314855eb2f78e90338101aa1f301725276d6724aadd0725414',
    'lrdec_4k_ema.pt': '7aa8adcf73dbaafed17e0e0daba26ba8820a29ba80aeffede48b032c28c09fbb',
    'fcvae_ema.pt': '5a5a7a2d80ca51e2ce84d857b09e1fa3632441926589a88803904c829ba5d6d7',
    'dinov2_vitb14_pretrain.pth': '0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73',
}


def load(src, name):
    path = src / name
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != EXPECTED[name]:
            raise ValueError(name)
    return torch.load(path, map_location='cpu', weights_only=True)


def tensors(src, config):
    args = json.loads(config.read_text())
    assert args['chunk_attn_sizes'] == [2, 2, 2] and args['gan_t'] == args['gan_noise_scale'] == 1
    for suffix in ['mean', 'std']:
        yield 'dit.' + suffix, torch.tensor(args['latents_' + suffix]).numpy()
    for name, prefix in [('tae_bi_ema.pt', 'encoder'), ('lrdec_4k_ema.pt', 'decoder')]:
        ck = load(src, name)
        for key, value in ck['ema'].items():
            if key.startswith('latent_'):
                yield prefix + '.' + key, value.float().numpy()
            elif key.startswith(prefix + '.') or key.startswith('cond.'):
                yield key, value.float().numpy()
    dino = load(src, 'dinov2_vitb14_pretrain.pth')
    pos = dino['pos_embed']
    grid = pos[:, 1:].reshape(1, 37, 37, 768).permute(0, 3, 1, 2)
    grid = torch.nn.functional.interpolate(grid, size=(32, 32), mode='bicubic', antialias=True)
    yield 'dino.pos', torch.cat([dino['cls_token'] + pos[:, :1], grid.flatten(2).transpose(1, 2)], 1).numpy()
    for key, t in dino.items():
        if key.startswith('patch_embed.') or (key.startswith('blocks.') and int(key.split('.')[1]) <= 8):
            if '.qkv.' in key:
                for part, weight in zip('qkv', t.chunk(3)):
                    yield 'dino.' + key.replace('.qkv.', '.' + part + '.'), weight.numpy()
            else:
                yield 'dino.' + key, t.numpy()
    del dino
    sd = load(src, 'dit_g02_2k_ema.pt')['ema']
    for key, value in sd.items():
        if '.lora_' in key:
            continue
        t = value.float()
        if key.endswith('.weight') and key[:-6] + 'lora_up.weight' in sd:
            # Upstream uses alpha=rank without an extra scale.
            t = t + sd[key[:-6] + 'lora_up.weight'].float() @ sd[key[:-6] + 'lora_down.weight'].float()
        yield key, t.numpy()


def fc_decoder(src):
    for key, t in load(src, 'fcvae_ema.pt')['ema'].items():
        if not key.startswith('decoder.'):
            continue
        if t.ndim == 5:
            # O,I,T,H,W -> O,(T*I),H,W. The shader stacks three NHWC neighbours.
            t = t.transpose(1, 2).flatten(1, 2)
        yield key.removeprefix('decoder.'), t.float().numpy()


if __name__ == '__main__':
    torch.set_num_threads(8)
    src, config, dest = map(Path, sys.argv[1:4])
    if sys.argv[4:] == ['--fc-only']:
        write_pack(dest / 'fc.rvh', fc_decoder(src))
    elif len(sys.argv) == 4:
        write_pack(dest / 'vovr.rvh', tensors(src, config))
    else:
        raise SystemExit('Expected SOURCE CONFIG DEST [--fc-only]')
