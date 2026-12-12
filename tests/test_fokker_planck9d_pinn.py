"""Nine-spatial-dimensional log Fokker–Planck: solution, residual, and runner."""

import json
import math
from pathlib import Path

import pytest
import torch
from torch import nn

from experiments.pinns import fokker_planck9d_pinn as fp


class Exact(nn.Module):
    def forward(self, t, *spatial):
        return fp.exact_solution(t, *spatial)


def test_exact_solution_satisfies_pde_and_initial_condition():
    torch.manual_seed(0)
    pde, ic = fp.sample_batch(11, 7, torch.device("cpu"), torch.float64)
    model = Exact()
    assert fp.pde_residual(model, *pde).abs().max() < 1e-10
    assert fp.ic_residual(model, *ic).abs().max() < 1e-12
    zeros = torch.zeros_like(ic[0])
    scale = fp.variance(zeros)
    torch.testing.assert_close(scale, torch.ones_like(scale))
    radius = sum(x.square() for x in ic)
    expected = -0.5 * fp.SPATIAL_DIMENSIONS * math.log(2 * math.pi) - 0.5 * radius
    torch.testing.assert_close(fp.exact_solution(zeros, *ic), expected)


def test_variance_endpoints():
    t = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    torch.testing.assert_close(
        fp.variance(t),
        torch.tensor([[1.0], [2 - math.exp(-1)]], dtype=torch.float64),
    )


def test_residual_uses_time_gradient_drift_and_laplacian():
    class Quadratic(nn.Module):
        def forward(self, t, *spatial):
            return t.square() + 0.3 * sum(x.square() for x in spatial) - 0.2 * sum(spatial)

    torch.manual_seed(1)
    pde, _ = fp.sample_batch(9, 3, torch.device("cpu"), torch.float64)
    t, *spatial = pde
    gradient = tuple(0.6 * x - 0.2 for x in spatial)
    expected = (
        2 * t
        - fp.SPATIAL_DIMENSIONS / 2
        - 0.5 * sum(g * x for g, x in zip(gradient, spatial))
        - sum(g.square() for g in gradient)
        - 0.6 * fp.SPATIAL_DIMENSIONS
    )
    torch.testing.assert_close(fp.pde_residual(Quadratic(), *pde), expected)


def test_sampling_covers_the_truncated_cube():
    torch.manual_seed(2)
    pde, ic = fp.sample_batch(4096, 2048, torch.device("cpu"), torch.float64)
    t, *spatial = pde
    assert t.min() < 0.02 and t.max() > 0.98
    for block in (spatial, ic):
        assert len(block) == fp.SPATIAL_DIMENSIONS
        for value in block:
            assert value.min() < fp.X_MIN + 0.2
            assert value.max() > fp.X_MAX - 0.2
            assert ((value >= fp.X_MIN) & (value <= fp.X_MAX)).all()


def test_equal_loss_blocks_backpropagate():
    torch.manual_seed(3)
    batch = fp.sample_batch(8, 5, torch.device("cpu"), torch.float64)
    model = fp.PINN(hidden=4, depth=3).double()
    residual = fp.stacked_residuals(model, batch)
    loss = residual.square().mean()
    assert loss.item() == pytest.approx(sum(fp.term_losses(model, batch).values()))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_eval_is_fixed_uniform_and_leaves_training_rng_alone():
    args = fp.parse_args({})
    assert args.n_eval == 30000 and args.eval_seed == 1234
    torch.manual_seed(17)
    state = torch.random.get_rng_state().clone()
    coords, ref = fp.make_eval_set(4000, torch.device("cpu"), torch.float64, seed=1234)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert len(coords) == 10 and ref.shape == (4000, 1)
    points = torch.cat(coords, dim=1)
    assert points[:, 0].min() < 0.02 and points[:, 0].max() > 0.98
    assert points[:, 1:].min() < fp.X_MIN + 0.15
    assert points[:, 1:].max() > fp.X_MAX - 0.15
    torch.testing.assert_close(ref, Exact()(*coords))
    assert fp.eval_rel_l2(Exact(), coords, ref, batch_size=7) < 1e-12

    offset = Exact()

    def shifted(t, *spatial, _forward=offset.forward):
        return _forward(t, *spatial) + 1

    offset.forward = shifted
    expected = math.sqrt(ref.numel() / ref.square().sum().item())
    assert fp.eval_rel_l2(offset, coords, ref, batch_size=64) == pytest.approx(expected)


@pytest.mark.parametrize("n", [0, -1])
def test_eval_rejects_nonpositive_count(n):
    with pytest.raises(ValueError):
        fp.make_eval_set(n, torch.device("cpu"), torch.float64)


@pytest.mark.parametrize("optimizer", ["gnome", "soap", "adamw"])
def test_training_smoke(tmp_path, monkeypatch, optimizer):
    monkeypatch.setattr(fp, "pick_device", lambda: torch.device("cpu"))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        args = fp.parse_args(dict(
            optimizer=optimizer, dtype="float64", hidden=4, depth=3, steps=2,
            n_pde=6, n_ic=4, n_eval=32, eval_seed=1234,
            log_every=0, warmup_steps=0, quiet=True, runs_dir=str(tmp_path),
            diagnostics_every=1 if optimizer == "gnome" else 0,
        ))
        records = [json.loads(line) for line in Path(fp.train(args)).read_text().splitlines()]
    finally:
        torch.set_num_threads(threads)
    assert records[0]["hyperparameters"]["benchmark"] == "Dangel et al. 2024 log Fokker-Planck (9+1D)"
    assert records[0]["hyperparameters"]["spatial_dimensions"] == 9
    assert records[0]["hyperparameters"]["domain_x"] == [-5.0, 5.0]
    assert records[-1]["completed"]
    assert math.isfinite(records[-1]["final_rel_l2"])


def test_engdw_training_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(fp, "pick_device", lambda: torch.device("cpu"))
    args = fp.parse_args(dict(
        optimizer="engdw", hidden=3, depth=2, steps=1,
        n_pde=3, n_ic=2, n_eval=8, log_every=0,
        engdw_chunk=2, engdw_line_search=False, engdw_damping=1e-3,
        quiet=True, runs_dir=str(tmp_path),
    ))
    records = [json.loads(line) for line in Path(fp.train(args)).read_text().splitlines()]
    assert records[0]["hyperparameters"]["dtype"] == "float64"
    assert records[-1]["completed"] and math.isfinite(records[-1]["final_rel_l2"])


@pytest.mark.parametrize("overrides", [
    {"n_pde": 0}, {"n_ic": 0}, {"steps": 0}, {"depth": 1}, {"n_eval": 0},
    {"aux_frac": 0}, {"cosine_decay": 1.1},
    {"optimizer": "soap", "diagnostics_every": 1},
])
def test_invalid_config(overrides):
    with pytest.raises(SystemExit):
        fp.parse_args(overrides)
