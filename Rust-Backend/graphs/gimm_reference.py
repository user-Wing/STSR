"""Offline GIMM-VFI midpoint reference and graph export."""
import sys
from unittest.mock import patch

import torch


def load_gimm(args):
    from src.pytorch.InterpolateArchs.GIMM import gimmvfi_r as mod
    state = torch.load(args.weights, map_location='cpu', weights_only=True)
    if any(k.startswith('memory_encoder.') for k in state['flow_estimator']):
        if not args.gimm_source:
            raise ValueError("GIMM-F requires --gimm-source pointing to GIMM-VFI")
        sys.path.insert(0, str(args.gimm_source / 'src/models/generalizable_INR'))
        from flowformer import build_flowformer, get_cfg
        cfg = get_cfg()
        cfg.latentcostformer.pretrain = False
        flow = build_flowformer(cfg)
        # FlowFormer supplies projected context/features and returns the
        # low-resolution flow as a second value. Use its own decoder depth.
        forward = flow.forward

        def estimate(a, b, return_feat, iters):
            (out, _), features, corr = forward(a, b, return_feat=return_feat)
            return out, features, corr

        flow.forward = estimate
        with patch.object(mod, 'RAFT', return_value=flow):
            net = mod.GIMMVFI_R(str(args.weights), width=args.size, height=args.height)
        net.amt_last_cproj = torch.nn.Identity()
        net.amt_second_last_cproj = torch.nn.Identity()
        net.amt_fproj = torch.nn.Identity()
    else:
        net = mod.GIMMVFI_R(str(args.weights), width=args.size, height=args.height)
    net.load_state_dict(state['gimmvfi'], strict=True)
    net.eval()
    coord = net.sample_coord_input(1, (args.height, args.size), [.5], device='cpu', upsample_ratio=.5), None
    step = torch.full((1, 1, 1, 1), .5)

    def interpolate(x, trace):
        frames = x.permute(1, 0, 2, 3).unsqueeze(0)

        def splat(tenIn, tenFlow, tenMetric, strMode):
            return trace.splat(tenIn, tenFlow, tenMetric, strMode)

        with patch.object(mod, 'softsplat', splat if trace else mod.softsplat):
            return net(frames, coord, step, ds_factor=.5)
    return interpolate
