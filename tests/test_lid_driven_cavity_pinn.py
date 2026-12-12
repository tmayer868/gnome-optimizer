import math

import numpy as np
import pytest
import torch
from torch import nn

from experiments.pinns import lid_driven_cavity_pinn as cavity


class Manufactured(nn.Module):
    """Divergence-free field whose first derivatives still depend on both inputs."""

    def forward(self, x, y):
        u = torch.sin(x) * torch.cos(y)
        v = -torch.cos(x) * torch.sin(y)
        p = torch.zeros_like(x)
        return torch.cat((u, v, p), dim=1)


def test_smoothed_lid_matches_paper_corners_and_center():
    x = torch.tensor([[0.0], [0.5], [1.0]])
    u = cavity.lid_velocity(x, 50.0)
    assert u[0].abs() < 1e-12
    assert u[2].abs() < 1e-12
    assert u[1].item() == pytest.approx(1 - 1 / math.cosh(25))
    nodes = cavity.lid_nodes(5, "smooth", 50.0)[1]
    assert nodes[0] == pytest.approx(0.0, abs=1e-12)
    assert nodes[2] == pytest.approx(float(cavity.lid_velocity(torch.tensor(0.5), 50.0)))


def test_manufactured_field_has_the_expected_residual():
    torch.manual_seed(0)
    batch = cavity.sample_batch(16, 4, torch.device("cpu"), torch.float64)
    model = Manufactured()
    re = 40.0
    continuity, momentum_x, momentum_y = cavity.ns_residual(model, *batch[0], re)
    x, y = batch[0]
    u = torch.sin(x) * torch.cos(y)
    v = -torch.cos(x) * torch.sin(y)
    assert continuity.abs().max() < 1e-12
    torch.testing.assert_close(momentum_x, torch.sin(x) * torch.cos(x) + 2 * u / re)
    torch.testing.assert_close(momentum_y, torch.sin(y) * torch.cos(y) + 2 * v / re)
    bc_u, bc_v = cavity.bc_residual(model, *batch[1], 50.0)
    assert bc_u.shape == bc_v.shape == (16, 1)
    assert cavity.pressure_gauge(model, batch[0][0]).item() == 0.0
    weights = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    stacked = cavity.stacked_residuals(model, batch, re, 50.0, weights)
    terms = cavity.term_losses(model, batch, re, 50.0)
    assert stacked.square().mean().item() == pytest.approx(sum(terms.values()))
    assert cavity.residual_partition_sizes(batch) == [16, 16, 16, 16, 16, 1]


def test_sampling_keeps_each_wall():
    torch.manual_seed(1)
    (x_pde, y_pde), (x_bc, y_bc) = cavity.sample_batch(7, 3, torch.device("cpu"), torch.float32)
    assert x_pde.shape == (7, 1) and x_bc.shape == (12, 1)
    walls = cavity._walls(((x_bc, y_bc)))
    expected = [(None, 0.0), (1.0, None), (None, 1.0), (0.0, None)]
    for (x, y), (x_fixed, y_fixed) in zip(walls, expected):
        assert x.shape == (3, 1)
        if x_fixed is not None:
            assert torch.equal(x, torch.full_like(x, x_fixed))
        if y_fixed is not None:
            assert torch.equal(y, torch.full_like(y, y_fixed))
    shrunk = cavity.subsample_batch(((x_pde, y_pde), (x_bc, y_bc)), 4, 2)
    assert shrunk[0][0].shape == (4, 1)
    assert shrunk[1][0].shape == (8, 1)
    assert cavity.residual_partition_sizes(shrunk) == [4, 4, 4, 8, 8, 1]


def test_newton_jacobian_matches_finite_differences():
    pytest.importorskip("scipy")
    n, re = 8, 40.0
    lid = cavity.lid_nodes(n, "constant", 50.0)[1]
    state = np.random.default_rng(0).normal(scale=0.01, size=2 * (n - 2) ** 2)
    residual, jac = cavity.cavity_newton_system(state, re, n, lid)
    step = 1e-7
    column = 3
    perturbed = state.copy()
    perturbed[column] += step
    shifted, _ = cavity.cavity_newton_system(perturbed, re, n, lid, with_jacobian=False)
    np.testing.assert_allclose(jac.getcol(column).toarray().ravel(), (shifted - residual) / step,
                               rtol=1e-5, atol=1e-6)


def test_re100_centerline_agrees_with_ghia():
    pytest.importorskip("scipy")
    solved = cavity.solve_cavity(100.0, 33, lid="constant", quiet=True)
    assert solved["u"][-1, 1:-1].min() == pytest.approx(1.0)
    assert solved["u"][0].max() == 0.0
    assert solved["v"][0].max() == 0.0
    error = cavity.ghia_centerline_error(solved["x"], solved["y"], solved["u"], 100)
    assert error < 0.02
    center = solved["u"].shape[0] // 2
    assert solved["u"][center, center] < -0.15


def test_training_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(cavity, "pick_device", lambda: torch.device("cpu"))
    grid = torch.linspace(0, 1, 5, dtype=torch.float64)
    yy, xx = torch.meshgrid(grid, grid, indexing="ij")
    monkeypatch.setattr(cavity, "load_cavity_reference", lambda *args, **kwargs: {
        "x": grid, "y": grid, "u": yy * xx, "v": yy - xx,
    })
    args = cavity.parse_args({
        "optimizer": "gnome", "steps": 2, "hidden": 4, "depth": 3,
        "n_pde": 6, "n_bc": 3, "reference_n": 8, "re": 100.0,
        "log_every": 0, "warmup_steps": 0, "quiet": True, "runs_dir": str(tmp_path),
        "diagnostics_every": 1, "float64": True, "partition_residuals": True,
    })
    path = cavity.train(args)
    import json
    records = [json.loads(line) for line in open(path)]
    assert records[0]["hyperparameters"]["re"] == 100.0
    assert records[0]["hyperparameters"]["partition_residuals"] is True
    assert records[-1]["completed"] and math.isfinite(records[-1]["final_rel_l2"])
    assert list(tmp_path.rglob("*.diag.jsonl"))
