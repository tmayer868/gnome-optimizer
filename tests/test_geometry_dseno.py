import json
import math

import numpy as np
import pytest
import torch

from experiments.operators import airfoil_dseno, pipe_dseno
from experiments.operators.geometry import AIRFOIL, PIPE, build_model, load_data
from experiments.operators.supervised import NormalizedOperator, build_optimizer


@pytest.fixture(params=[(airfoil_dseno, AIRFOIL), (pipe_dseno, PIPE)], ids=["airfoil", "pipe"])
def benchmark(request):
    return request.param


def write_data(path, problem):
    # An extra sample at the end catches accidental use of the file's tail as test data.
    rng = np.random.default_rng(37)
    channels = 5 if problem == AIRFOIL else 3
    mesh = rng.normal(size=(6, 2, *problem.shape))
    fields = rng.normal(size=(6, channels, *problem.shape))
    for name, data in (("X", mesh[:, 0]), ("Y", mesh[:, 1]), ("Q", fields)):
        np.save(path / f"{problem.prefix}_{name}.npy", data)
    return mesh, fields


def test_split_channels_and_normalization(benchmark, tmp_path):
    _, problem = benchmark
    mesh, fields = write_data(tmp_path, problem)
    channel = 4 if problem == AIRFOIL else 0
    train, test = load_data(problem, tmp_path, 4, 1, torch.float64)
    for (coords, target), selection in [(train, slice(4)), (test, slice(4, 5))]:
        np.testing.assert_array_equal(coords.numpy(), mesh[selection])
        np.testing.assert_array_equal(target.numpy(), fields[selection, channel])

    class FirstCoordinate(torch.nn.Module):
        def forward(self, x):
            return x[:, 0]

    model = NormalizedOperator(FirstCoordinate(), train)
    x, y = train
    encoded = (test[0] - x.mean(0)) / (x.std(0) + 1e-5)
    torch.testing.assert_close(model(test[0]), encoded[:, 0] * (y.std(0) + 1e-5) + y.mean(0))


def test_geometry_reference_architecture(benchmark):
    task, problem = benchmark
    args = task.parse_args({})
    assert (args.n_train, args.n_test, args.batch_size, args.steps) == (1000, 200, 20, 25000)
    model = build_model(problem, args)
    if problem == AIRFOIL:
        shape, extent, params, kernel = (221, 51), 1, 1_042_305, 5
        dilations = [(16, 1), (56, 2), (42, 8), (36, 12), (32, 6), (24, 2), (1, 1)]
    else:
        shape, extent, params, kernel = (129, 129), 5, 1_305_953, 3
        dilations = [(d, d) for d in (23, 17, 13, 9, 7, 3, 1)]
    assert sum(p.numel() for p in model.parameters()) == params
    assert model.stem.in_channels == 4
    assert model.grid.shape == (2, *shape)
    axes = [np.linspace(0, extent, n) for n in shape]
    expected = np.stack(np.meshgrid(*axes, indexing="xy")).transpose(0, 2, 1)
    np.testing.assert_allclose(model.grid.numpy(), expected, atol=1e-6)
    for block, dilation in zip(model.blocks, dilations, strict=True):
        first, _, second = block.spatial
        assert first.dilation == second.dilation == dilation
        assert first.kernel_size == (3, 3)
        assert second.kernel_size == (kernel, kernel)
        assert (second.bias is None) == (problem == AIRFOIL)


@pytest.mark.parametrize("optimizer", ["gnome", "soap", "adamw", "adam"])
def test_geometry_training(benchmark, tmp_path, optimizer):
    task, problem = benchmark
    write_data(tmp_path, problem)
    options = dict(data_dir=tmp_path, runs_dir=str(tmp_path / "runs"), device="cpu",
                   n_train=4, n_test=1, batch_size=2, aux_size=1, steps=3, warmup_steps=0,
                   dseno_width=2, dseno_dilations=[1], log_every=0, optimizer=optimizer)
    if problem == AIRFOIL:
        options["dseno_dilations_y"] = [2]
    with open(task.run(task.parse_args(options))) as stream:
        rows = [json.loads(line) for line in stream]
    settings = rows[0]["hyperparameters"]
    assert settings["target_channel"] == problem.target_channel
    assert settings["grid"] == list(problem.shape)
    assert settings["arch"] == "dseno"
    assert rows[-1]["completed"]
    train = [row["metrics"] for row in rows if row["type"] == "train"]
    assert train[0]["loss"] != train[-1]["loss"]
    assert rows[-2]["type"] == "val" and rows[-2]["step"] == 3
    assert math.isfinite(rows[-2]["metrics"]["rel_l2"])
    if optimizer == "adam":
        assert settings["schedule"] == "step" and "warmup_steps" not in settings
        assert train[-1]["loss"] == pytest.approx(train[-1]["rel_l2"])
    else:
        assert "decay_epochs" not in settings
        assert train[-1]["loss"] < train[-1]["rel_l2"]


def test_adam_epoch_schedule():
    args = pipe_dseno.parse_args(dict(optimizer="adam", n_train=5, batch_size=2, decay_epochs=1))
    opt, scheduler = build_optimizer(torch.nn.Linear(1, 1), args)
    assert opt.defaults["weight_decay"] == 1e-4
    for expected in [1e-3, 1e-3, 5e-4]:
        opt.step()
        scheduler.step()
        assert opt.param_groups[0]["lr"] == expected


@pytest.mark.parametrize("options", [
    {"dseno_width": 0}, {"dseno_dilations_y": [1]}, {"dseno_dilations": []},
    {"optimizer": "adam", "decay_epochs": 0}, {"optimizer": "adam", "decay_factor": 1.1},
])
def test_invalid_settings(options):
    with pytest.raises(SystemExit):
        airfoil_dseno.parse_args(options)


def test_invalid_data(tmp_path):
    _, fields = write_data(tmp_path, AIRFOIL)
    with pytest.raises(ValueError, match="requested 7"):
        load_data(AIRFOIL, tmp_path, 5, 2, torch.float32)
    np.save(tmp_path / "NACA_Cylinder_Q.npy", fields[:, :4])
    with pytest.raises(ValueError, match="channel 4"):
        load_data(AIRFOIL, tmp_path, 4, 1, torch.float32)
