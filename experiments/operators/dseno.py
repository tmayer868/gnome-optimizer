"""Shared D-SENO backbone for the Darcy, Airfoil and Pipe benchmarks."""

from torch import nn
from torch.nn import functional as F


class DilatedSEBlock(nn.Module):
    """D-SENO residual block with a full-width squeeze-excitation gate."""

    def __init__(self, width, dilation, second_kernel=5):
        super().__init__()
        if isinstance(dilation, int):
            dilation = (dilation, dilation)
        padding = tuple(d * (second_kernel // 2) for d in dilation)
        self.spatial = nn.Sequential(
            nn.Conv2d(width, width, 3, dilation=dilation, padding=dilation),
            nn.GELU(),
            nn.Conv2d(width, width, second_kernel, dilation=dilation, padding=padding,
                      bias=second_kernel == 3),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(width, width, 1), nn.GELU(),
            nn.Conv2d(width, width, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        features = self.spatial(x)
        weights = self.gate(features.mean(dim=(-2, -1), keepdim=True))
        return F.gelu(x + features * weights)


class DSENO(nn.Module):
    """Chauhan et al., D-SENO (TMLR 2026), scalar field predictor."""

    def __init__(self, width, dilations, *, in_channels=3, second_kernel=5):
        super().__init__()
        self.stem = nn.Conv2d(in_channels, width, 1)
        self.blocks = nn.Sequential(*(DilatedSEBlock(width, d, second_kernel) for d in dilations))
        self.head = nn.Sequential(nn.Conv2d(width, 128, 1), nn.GELU(), nn.Conv2d(128, 1, 1))

    def forward(self, inputs):
        return self.head(self.blocks(self.stem(inputs))).squeeze(1)
