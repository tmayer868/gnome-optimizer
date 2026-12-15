"""Geo-FNO data and D-SENO models for Airfoil and Pipe."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from experiments.common.config import ConfigParser
from experiments.operators.dseno import DSENO
from experiments.operators.supervised import train_operator, validate_training


@dataclass(frozen=True)
class Geometry:
    name: str
    prefix: str
    shape: tuple[int, int]
    target_channel: int
    grid_extent: int
    second_kernel: int


AIRFOIL = Geometry("airfoil", "NACA_Cylinder", (221, 51), target_channel=4, grid_extent=1, second_kernel=5)
PIPE = Geometry("pipe", "Pipe", (129, 129), target_channel=0, grid_extent=5, second_kernel=3)


class GeometryDSENO(DSENO):
    """Augment physical mesh coordinates with the unnormalized reference grid."""

    def __init__(self, problem, width, dilations):
        super().__init__(width, dilations, in_channels=4, second_kernel=problem.second_kernel)
        # Matches meshgrid(indexing="xy") followed by the reference's transpose.
        axes = [torch.linspace(0, problem.grid_extent, n, dtype=torch.float64) for n in problem.shape]
        self.register_buffer("grid", torch.stack(torch.meshgrid(*axes, indexing="ij")).float())

    def forward(self, mesh):
        grid = self.grid.expand(len(mesh), -1, -1, -1)
        return super().forward(torch.cat((mesh, grid), dim=1))


def load_data(problem, data_dir, n_train, n_test, dtype):
    """Read only the requested examples and target channel from the Geo-FNO arrays."""
    def read(field):
        path = data_dir / f"{problem.prefix}_{field}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. See experiments/operators/README.md for Geo-FNO data.")
        return np.load(path, mmap_mode="r", allow_pickle=False)

    x, y, q = (read(field) for field in ("X", "Y", "Q"))
    count = n_train + n_test
    if x.ndim != 3 or x.shape != y.shape or x.shape[1:] != problem.shape:
        raise ValueError(f"{problem.name}: expected matching X and Y arrays of shape (N, {problem.shape})")
    if (q.ndim != 4 or q.shape[0] != len(x) or q.shape[2:] != problem.shape
            or q.shape[1] <= problem.target_channel):
        raise ValueError(f"{problem.name}: expected matching Q fields with channel {problem.target_channel}")
    if len(x) < count:
        raise ValueError(f"{problem.name}: requested {count} examples but found {len(x)}")

    # Both published splits are contiguous, including Pipe, which uses the
    # last 200 of the first 1,200 examples rather than the end of the file.
    mesh = torch.empty((count, 2, *problem.shape), dtype=dtype)
    target = torch.empty((count, *problem.shape), dtype=dtype)
    mesh[:, 0].numpy()[:] = x[:count]
    mesh[:, 1].numpy()[:] = y[:count]
    target.numpy()[:] = q[:count, problem.target_channel]
    if not torch.isfinite(mesh).all() or not torch.isfinite(target).all():
        raise ValueError(f"{problem.name}: nonfinite coordinates or targets")
    if (target.flatten(1).abs().amax(dim=1) == 0).any():
        raise ValueError(f"{problem.name}: zero target field makes relative L2 undefined")
    return (mesh[:n_train], target[:n_train]), (mesh[n_train:], target[n_train:])


def parse_geometry_args(source, argv):
    parser = ConfigParser(source)
    args = parser.parse_args(argv)
    validate_training(parser, args)
    if args.dseno_width < 1 or min(args.dseno_dilations) < 1:
        parser.error("dseno_width and dseno_dilations must be positive")
    if hasattr(args, "dseno_dilations_y"):
        if len(args.dseno_dilations_y) != len(args.dseno_dilations) or min(args.dseno_dilations_y) < 1:
            parser.error("dseno_dilations_y must have one positive value per block")
    if args.optimizer == "adam" and (args.decay_epochs < 1 or not 0 < args.decay_factor <= 1):
        parser.error("Adam requires decay_epochs >= 1 and decay_factor in (0, 1]")
    return args


def build_model(problem, args):
    dilations = args.dseno_dilations
    if problem == AIRFOIL:
        dilations = list(zip(dilations, args.dseno_dilations_y, strict=True))
    return GeometryDSENO(problem, args.dseno_width, dilations)


def run_geometry(problem, args):
    torch.manual_seed(args.seed)
    train, test = load_data(problem, args.data_dir, args.n_train, args.n_test, getattr(torch, args.dtype))
    model = build_model(problem, args)
    return train_operator(args, f"{problem.name}_dseno", model, train, test, arch="dseno",
                          data_dir=str(args.data_dir), target_channel=problem.target_channel,
                          grid_extent=problem.grid_extent, second_kernel=problem.second_kernel)
