"""Load the pretrained SegResNet and run full-volume inference."""
from pathlib import Path

import torch
from monai.inferers import sliding_window_inference
from monai.networks.nets import SegResNet

ROI_SIZE = (240, 240, 160)  # from the bundle; 155 slices are zero-padded to 160
OVERLAP = 0.5
THRESHOLD = 0.5


class SlabConv3d(torch.nn.Conv3d):
    """Conv3d computed in slabs along the last axis to limit CPU memory.

    PyTorch's CPU conv3d expands its whole input into a large temporary buffer; for a
    full brain volume that exceeded 20 GB. Each slab is given its true neighbouring
    slices, so the result is the same operation, not an approximation.
    """
    slab = 16

    def forward(self, x):
        k, p, depth = self.kernel_size[2], self.padding[2], x.shape[-1]
        if depth <= self.slab:
            return super().forward(x)
        x = torch.nn.functional.pad(x, (p, p))
        pad = (self.padding[0], self.padding[1], 0)
        return torch.cat([
            torch.nn.functional.conv3d(x[..., i:min(i + self.slab, depth) + k - 1],
                                       self.weight, self.bias, 1, pad)
            for i in range(0, depth, self.slab)], dim=-1)


def use_slab_convolutions(net: torch.nn.Module) -> None:
    """Switch every plain stride-1 zero-padded convolution to SlabConv3d, in place."""
    for m in net.modules():
        if (type(m) is torch.nn.Conv3d and m.stride == (1, 1, 1) and m.dilation == (1, 1, 1)
                and m.groups == 1 and m.padding_mode == "zeros" and not isinstance(m.padding, str)
                and m.kernel_size[2] == 2 * m.padding[2] + 1):
            m.__class__ = SlabConv3d


def load_model(weights: str | Path, device: str = "cpu", slabs: bool | None = None) -> torch.nn.Module:
    """Build the bundle's architecture and load its weights; any mismatch is an error.

    slabs: use low-memory convolutions. Default: only on the CPU.
    """
    net = SegResNet(blocks_down=[1, 2, 2, 4], blocks_up=[1, 1, 1], init_filters=16,
                    in_channels=4, out_channels=3, dropout_prob=0.2)
    state = torch.load(weights, map_location="cpu", weights_only=True)  # no code execution
    net.load_state_dict(state.get("model", state), strict=True)
    if slabs if slabs is not None else device == "cpu":
        use_slab_convolutions(net)
    return net.eval().to(device)


@torch.inference_mode()
def predict_logits(net: torch.nn.Module, image: torch.Tensor) -> torch.Tensor:
    """Take a normalized (4, X, Y, Z) image; return (3, X, Y, Z) float32 logits on the CPU."""
    device = next(net.parameters()).device
    out = sliding_window_inference(image[None].to(device), ROI_SIZE, 1, net, overlap=OVERLAP)
    return out[0].float().cpu()
