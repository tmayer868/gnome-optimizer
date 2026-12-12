"""Checks for the Kuramoto–Sivashinsky residual, periodicity, and ETDRK4 reference."""

import math

import numpy as np
import pytest
import torch

from experiments.pinns.ks_pinn import (
    InitialTarget,
    KSProblem,
    REGIMES,
    analytic_initial_condition,
    bc_residual,
    build_model,
    differentiate,
    evaluate_series,
    evaluation_field,
    hat_at_time,
    ks_reference,
    pde_residual,
    problem_from_args,
    spectral_rhs,
    stacked_residuals,
    _dealias_mask,
    _wave_numbers,
)
from gnome import Gnome


def _problem(regime="regular", **overrides):
    preset = dict(REGIMES[regime])
    preset.update(regime=regime, t_start=0.0, t_end=0.2)
    preset.update(overrides)
    return KSProblem(**preset)


class _Polynomial(torch.nn.Module):
    def forward(self, t, x):
        return t * x**4


def test_residual_keeps_the_fourth_derivative_and_the_time_derivative():
    problem = _problem(alpha=5.0, beta=0.5, gamma=0.005)
    model = _Polynomial()
    t = torch.tensor([[0.4]], dtype=torch.float64)
    x = torch.tensor([[0.3]], dtype=torch.float64)
    u, u_t, spatial = differentiate(model, t, x, order=4)
    u_x, u_xx, u_xxx, u_xxxx = spatial
    assert torch.allclose(u, t * x**4)
    assert torch.allclose(u_t, x**4)
    assert torch.allclose(u_x, t * 4 * x**3)
    assert torch.allclose(u_xx, t * 12 * x**2)
    assert torch.allclose(u_xxx, t * 24 * x)
    assert torch.allclose(u_xxxx, t * 24)
    expected = (
        x**4
        + problem.alpha * (t * x**4) * (t * 4 * x**3)
        + problem.beta * (t * 12 * x**2)
        + problem.gamma * (t * 24)
    )
    assert torch.allclose(pde_residual(model, t, x, problem), expected)
    without_fourth = expected - problem.gamma * (t * 24)
    assert not torch.allclose(pde_residual(model, t, x, problem), without_fourth)


@pytest.mark.parametrize("embedding", ["periodic", "fourier"])
def test_periodic_embedding_matches_value_and_three_derivatives(embedding):
    problem = _problem()
    torch.manual_seed(0)
    model = build_model(problem, "mlp", 8, 3, embedding, 4, 1.0).double()
    t = torch.linspace(0.1, 0.4, 5, dtype=torch.float64).reshape(-1, 1)
    left = torch.full_like(t, problem.x_min)
    right = torch.full_like(t, problem.x_max)
    u_left, _, left_d = differentiate(model, t, left, order=3)
    u_right, _, right_d = differentiate(model, t, right, order=3)
    assert torch.allclose(u_left, u_right, atol=1e-10, rtol=1e-10)
    for order in range(3):
        assert torch.allclose(left_d[order], right_d[order], atol=1e-8, rtol=1e-8)
    assert bc_residual(model, t, problem).abs().max() < 1e-8


def test_analytic_initial_conditions_and_regime_horizon():
    x = torch.tensor([[0.5]], dtype=torch.float64)
    assert torch.allclose(analytic_initial_condition(x, "regular"), -torch.sin(math.pi * x))
    chaotic_x = torch.tensor([[0.7]], dtype=torch.float64)
    expected = torch.cos(chaotic_x) * (1 + torch.sin(chaotic_x))
    assert torch.allclose(analytic_initial_condition(chaotic_x, "chaotic"), expected)

    from argparse import Namespace
    args = Namespace(
        regime="chaotic", alpha=None, beta=None, gamma=None, x_min=None, x_max=None,
        t_start=0.5, t_end=0.75,
    )
    problem = problem_from_args(args)
    assert problem.alpha == 100 / 16
    assert problem.beta == 100 / 16**2
    assert math.isclose(problem.gamma, 100 / 16**4)
    assert problem.t_start == 0.5 and problem.t_end == 0.75
    assert problem.x_min == 0.0 and math.isclose(problem.x_max, 2 * math.pi)
    args.alpha = 3.0
    args.t_end = 0.6
    overridden = problem_from_args(args)
    assert overridden.alpha == 3.0 and overridden.t_end == 0.6
    assert overridden.beta == problem.beta


def test_spectral_rhs_matches_the_manufactured_initial_tendency():
    problem = _problem(alpha=5.0, beta=0.5, gamma=0.005, t_end=0.05)
    modes = 32
    x = problem.x_min + problem.length * torch.arange(modes, dtype=torch.float64) / modes
    state = analytic_initial_condition(x, "regular").numpy()
    wave = _wave_numbers(modes, problem.length)
    tendency = torch.fft.ifft(torch.from_numpy(spectral_rhs(
        np.fft.fft(state), wave, problem.alpha, problem.beta,
        problem.gamma, _dealias_mask(modes),
    ))).real
    pi = math.pi
    exact = (
        -problem.alpha * (pi / 2) * torch.sin(2 * pi * x)
        + (problem.beta * pi**2 - problem.gamma * pi**4) * (-torch.sin(pi * x))
    )
    assert torch.allclose(tendency, exact, atol=1e-10, rtol=1e-10)


def test_linear_reference_matches_the_exact_exponential():
    problem = _problem(alpha=0.0, beta=0.5, gamma=0.005, t_end=0.2)
    reference = ks_reference(problem, modes=32, dt=1e-3, n_times=5, use_cache=False)
    rate = problem.beta * math.pi**2 - problem.gamma * math.pi**4
    initial = analytic_initial_condition(reference.x, "regular")
    for index, time in enumerate(reference.t.tolist()):
        expected = initial * math.exp(rate * time)
        assert torch.allclose(reference.u[index], expected, atol=1e-8, rtol=1e-8)


def test_reference_converges_under_spatial_and_temporal_refinement():
    problem = _problem(t_end=0.05)
    coarse = ks_reference(problem, modes=32, dt=5e-4, n_times=6, use_cache=False)
    fine = ks_reference(problem, modes=64, dt=1.25e-4, n_times=11, use_cache=False)
    rows = []
    for time in coarse.t.tolist():
        hat = hat_at_time(fine.t, fine.u, time)
        rows.append(evaluate_series(
            hat, coarse.x.reshape(-1, 1), problem.x_min, problem.length,
        ).reshape(-1))
    projected = torch.stack(rows)
    difference = projected[1:] - coarse.u[1:]
    relative = difference.pow(2).sum().sqrt() / coarse.u[1:].pow(2).sum().sqrt()
    assert float(relative) < 1e-4
    initial = analytic_initial_condition(coarse.x, "regular")
    assert torch.allclose(coarse.u[0], initial, atol=1e-12, rtol=1e-12)


def test_nonzero_start_uses_the_reference_and_keeps_the_spinup(tmp_path):
    preset = REGIMES["chaotic"]
    problem = KSProblem(
        regime="chaotic", t_start=0.05, t_end=0.1, **preset,
    )
    reference = ks_reference(
        problem, modes=32, dt=2.5e-4, n_times=5,
        cache_path=str(tmp_path / "chaotic.pt"),
    )
    assert float(reference.t[0]) == 0.0
    assert torch.allclose(
        reference.u[0], analytic_initial_condition(reference.x, "chaotic"),
        atol=1e-12, rtol=1e-12,
    )
    target = InitialTarget(problem, reference)
    query = reference.x.reshape(-1, 1)
    expected = evaluate_series(
        hat_at_time(reference.t, reference.u, problem.t_start),
        query, problem.x_min, problem.length,
    )
    assert torch.allclose(target(query), expected, atol=1e-12, rtol=1e-12)
    assert not torch.allclose(target(query), analytic_initial_condition(query, "chaotic"))
    times, _x, field = evaluation_field(reference, problem, n_times=3)
    assert float(times[0]) == problem.t_start and float(times[-1]) == problem.t_end
    assert torch.allclose(field[0], target(query).reshape(-1), atol=1e-12, rtol=1e-12)
    reloaded = ks_reference(
        problem, modes=32, dt=2.5e-4, n_times=5,
        cache_path=str(tmp_path / "chaotic.pt"),
    )
    assert torch.equal(reloaded.u, reference.u)


def test_etdrk4_matches_an_independent_runge_kutta_step():
    """The stiff linear part is exact; this checks the nonlinear ETDRK4 stages."""
    problem = _problem(t_end=0.02)
    modes = 16
    reference = ks_reference(problem, modes=modes, dt=5e-5, n_times=3, use_cache=False)
    wave = _wave_numbers(modes, problem.length)
    dealias = _dealias_mask(modes)
    step = 5e-5
    hat = np.fft.fft(reference.u[0].numpy())

    def rhs(state_hat):
        return spectral_rhs(
            state_hat, wave, problem.alpha, problem.beta, problem.gamma, dealias,
        )

    steps = int(round(problem.t_end / step))
    for _ in range(steps):
        k1 = rhs(hat)
        k2 = rhs(hat + 0.5 * step * k1)
        k3 = rhs(hat + 0.5 * step * k2)
        k4 = rhs(hat + step * k3)
        hat = hat + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    integrated = torch.from_numpy(np.fft.ifft(hat).real.copy())
    difference = integrated - reference.u[-1]
    relative = difference.pow(2).sum().sqrt() / reference.u[-1].pow(2).sum().sqrt()
    assert float(relative) < 1e-6


def test_figures_write_the_five_requested_images(tmp_path):
    pytest.importorskip("matplotlib")
    from experiments.pinns.ks_pinn import save_figures

    t = torch.linspace(0.0, 0.2, 4, dtype=torch.float64)
    x = torch.linspace(-1.0, 1.0, 8, dtype=torch.float64)[:-1]
    reference = analytic_initial_condition(x, "regular").expand(4, -1).clone()
    prediction = reference + 0.01
    per_time = torch.full((4,), 0.01, dtype=torch.float64)
    history = {
        "step": [1, 2], "loss": [0.2, 0.1], "pde": [0.1, 0.05],
        "ic": [0.1, 0.05], "rel_l2": [0.2, 0.1],
    }
    stem = str(tmp_path / "run")
    save_figures(stem, t, x, reference, prediction, per_time, history)
    for name in ("reference", "prediction", "absolute_error", "rel_l2_time", "convergence"):
        assert (tmp_path / f"run_{name}.png").is_file()


def test_parameter_gradients_and_gnome_curvature_are_finite():
    problem = _problem(t_end=0.1)
    torch.manual_seed(0)
    model = build_model(problem, "mlp", 4, 2, "periodic", 4, 1.0).double()
    t = torch.rand(4, 1, dtype=torch.float64)
    x = torch.rand(4, 1, dtype=torch.float64) * problem.length + problem.x_min
    loss = pde_residual(model, t, x, problem).square().mean()
    loss.backward()
    assert math.isfinite(float(loss.detach()))
    assert any(parameter.grad is not None for parameter in model.parameters())
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()

    model.zero_grad()
    reference = ks_reference(problem, modes=16, dt=1e-3, n_times=3, use_cache=False)
    target = InitialTarget(problem, reference)
    batch = (t, x, x[:3], t[:2])

    def closure():
        residual = stacked_residuals(model, batch, problem, target, (1.0, 1.0, 1.0), "periodic")
        return residual, torch.zeros_like(residual)

    opt = Gnome(
        model.parameters(), lr=0.01, weight_decay=0.0, betas=(0.9, 0.99),
        shampoo_beta=0.99, eps=1e-12, precondition_frequency=1,
        trust_radius=0.1, loss="mse", precondition_1d=True,
    )
    first = opt.step(closure, closure)
    second = opt.step(closure, closure)
    assert math.isfinite(float(first)) and math.isfinite(float(second))
    damping = [record["lam"] for record in opt.get_diagnostics()]
    assert damping and all(value is not None and math.isfinite(value) for value in damping)
    for parameter in model.parameters():
        assert torch.isfinite(parameter).all()
