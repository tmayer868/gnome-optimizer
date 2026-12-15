"""Supervised FNO and D-SENO benchmarks on the original Darcy .mat splits."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from experiments.baselines.ssbroyden import ssbroyden_class
from experiments.common.config import ConfigParser
from experiments.operators.dseno import DSENO
from experiments.operators.supervised import (
    NormalizedOperator as NormalizedDarcy,
    build_optimizer, evaluate, refinement_step, resolve_device, train_operator, training_loss,
    validate_training,
)


class SpectralConv(nn.Module):
    def __init__(self, width: int, modes: int):
        super().__init__()
        self.modes = modes
        shape = (width, width, modes, modes, 2)
        self.positive = nn.Parameter(torch.randn(shape) / width**2)
        self.negative = nn.Parameter(torch.randn(shape) / width**2)

    def forward(self, x):
        m = self.modes
        h, w = x.shape[-2:]
        spectrum = torch.fft.rfft2(x)
        if 2 * m > h or m > spectrum.shape[-1]:
            raise ValueError("Fourier modes do not fit the padded grid")
        out = torch.zeros_like(spectrum)
        # Keep optimizer parameters real; only the spectral calculation is complex.
        for rows, weight in ((slice(m), self.positive), (slice(-m, None), self.negative)):
            out[:, :, rows, :m] = torch.einsum(
                "bixy,ioxy->boxy", spectrum[:, :, rows, :m], torch.view_as_complex(weight)
            )
        return torch.fft.irfft2(out, s=(h, w))


class DarcyFNO(nn.Module):
    def __init__(self, width: int, modes: int, layers: int):
        super().__init__()
        self.lift = nn.Conv2d(3, width, 1)
        self.spectral = nn.ModuleList(SpectralConv(width, modes) for _ in range(layers))
        self.local = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(layers))
        self.project = nn.Sequential(nn.Conv2d(width, 2 * width, 1), nn.GELU(),
                                     nn.Conv2d(2 * width, 1, 1))

    def forward(self, coeff):
        h, w = coeff.shape[-2:]
        axes = [torch.linspace(0, 1, n, device=coeff.device, dtype=coeff.dtype)
                for n in (h, w)]
        grid = torch.stack(torch.meshgrid(*axes, indexing="ij"))
        x = self.lift(torch.cat((coeff[:, None], grid.expand(len(coeff), -1, -1, -1)), dim=1))
        x = F.pad(x, (0, 6, 0, 6))
        for i, (spectral, local) in enumerate(zip(self.spectral, self.local)):
            x = spectral(x) + local(x)
            if i + 1 < len(self.spectral):
                x = F.gelu(x)
        return self.project(x[..., :h, :w]).squeeze(1)


class DarcyDSENO(DSENO):
    def forward(self, coeff):
        h, w = coeff.shape[-2:]
        # The reference uses meshgrid's xy convention (column before row).
        x = torch.linspace(0, 1, w, device=coeff.device, dtype=coeff.dtype)
        y = torch.linspace(0, 1, h, device=coeff.device, dtype=coeff.dtype)
        inputs = torch.stack((coeff, x.expand_as(coeff), y[:, None].expand_as(coeff)), dim=1)
        return super().forward(inputs)


def build_model(args):
    if args.arch == "dseno":
        return DarcyDSENO(args.dseno_width, args.dseno_dilations)
    return DarcyFNO(args.width, args.modes, args.layers)


def load_split(path, count, stride, dtype):
    from scipy.io import loadmat

    arrays = loadmat(path, variable_names=("coeff", "sol"))
    if not {"coeff", "sol"} <= arrays.keys():
        raise ValueError(f"{path}: expected 'coeff' and 'sol' arrays")
    coeff, sol = arrays["coeff"], arrays["sol"]
    if coeff.shape != sol.shape or coeff.ndim != 3 or len(coeff) < count:
        raise ValueError(f"{path}: expected matching (examples, height, width) arrays with at least {count} examples")
    if any((n - 1) % stride for n in coeff.shape[-2:]):
        raise ValueError(f"{path}: stride must retain both grid endpoints")
    return tuple(torch.tensor(a[:count, ::stride, ::stride], dtype=dtype) for a in (coeff, sol))


def parse_args(argv=None):
    p = ConfigParser(__file__)
    args = p.parse_args(argv)
    dimensions = ("width", "modes", "layers") if args.arch == "fno" else ("dseno_width",)
    for name in ("stride", "ssbroyden_max_params", *dimensions):
        if getattr(args, name) < 1:
            p.error(f"{name} must be positive")
    if args.arch == "dseno" and min(args.dseno_dilations) < 1:
        p.error("dseno_dilations must be positive")
    if args.normalize is None:
        args.normalize = args.arch == "dseno"
    validate_training(p, args)
    if args.train_mat.resolve() == args.test_mat.resolve():
        p.error("use separate training and test split files")
    hybrid = args.optimizer == "soap+ssbroyden"
    if hybrid:
        if not 0 <= args.soap_steps < args.steps:
            p.error("soap+ssbroyden requires 0 <= soap_steps < steps")
        if args.ssbroyden_lr <= 0 or args.ssbroyden_tolerance_grad <= 0:
            p.error("ssbroyden_lr and ssbroyden_tolerance_grad must be positive")
    return args


def run(args):
    torch.manual_seed(args.seed)
    hybrid = args.optimizer == "soap+ssbroyden"
    dtype = torch.float64 if hybrid else getattr(torch, args.dtype)
    model = build_model(args)
    n_params = sum(p.numel() for p in model.parameters())
    hessian_bytes = 8 * n_params**2 if hybrid else None
    if hybrid:
        if n_params > args.ssbroyden_max_params:
            raise ValueError(f"SSBroyden would store a {hessian_bytes / 2**30:.2f} GiB inverse Hessian "
                             f"for {n_params:,} parameters, before temporaries. Try a smaller "
                             "model or raise ssbroyden_max_params explicitly.")
        ssbroyden_class()
    train = load_split(args.train_mat, args.n_train, args.stride, dtype)
    test = load_split(args.test_mat, args.n_test, args.stride, dtype)
    grid = train[0].shape[-2:]
    if grid != test[0].shape[-2:]:
        raise ValueError("training and test grids must match")
    if args.arch == "fno" and (2 * args.modes > grid[0] + 6 or args.modes > (grid[1] + 6) // 2 + 1):
        raise ValueError("Fourier modes do not fit the padded grid")
    return train_operator(args, "darcy_fno", model, train, test,
                          train_mat=str(args.train_mat), test_mat=str(args.test_mat))


if __name__ == "__main__":
    run(parse_args())
