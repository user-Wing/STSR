"""Offline export of xiaom233/HDRTVNet-plus at c77ad33, using the official ensemble."""
import argparse
from pathlib import Path
import sys
import torch

parser = argparse.ArgumentParser()
parser.add_argument("repo", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
sys.path.insert(0, str(args.repo.resolve() / "codes"))
from models.modules.Ensemble_AGCM_LE_arch import Ensemble_AGCM_LE

class HDR(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = Ensemble_AGCM_LE()
        state = torch.load(args.repo / "pretrained_models/Ensemble_AGCM_LE.pth",
                           map_location="cpu", weights_only=True)
        self.net.load_state_dict(state, strict=True)

    def forward(self, image):
        cond = torch.nn.functional.interpolate(image, scale_factor=0.25,
                                               mode="bicubic", align_corners=False)
        return self.net([image, cond])[0].clamp(0, 1)

if __name__ == "__main__":
    model = HDR().eval()
    axes = {2: "height", 3: "width"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, torch.rand(1, 3, 128, 192), args.output,
                      input_names=["sdr"], output_names=["hdr"],
                      dynamic_axes={"sdr": axes, "hdr": axes}, opset_version=17, dynamo=False)
