"""Kuramoto–Sivashinsky PINN: one window, periodic in space.

PDE:  u_t + alpha u u_x + beta u_xx + gamma u_xxxx = 0
IC:   analytical at t = 0, or the Fourier reference when t_start > 0
BC:   period L = x_max - x_min in u, u_x, u_xx, and u_xxx

The network maps ``(t, x)`` to a scalar ``u``. With the default periodic
embedding the spatial features are ``[cos(z), sin(z)]`` for
``z = 2π(x - x_min) / L``, so the solution and its spatial derivatives are
periodic and no boundary loss is added. ``embedding='none'`` keeps a soft
periodic penalty through the third derivative. There is no causal weight,
temporal decomposition, or curriculum: the loss is one PDE residual plus the
initial condition on ``[t_start, t_end]``.

``regime`` selects the Wang, Sankaran, and Perdikaris benchmarks
(arXiv:2203.07404):

* ``regular`` — alpha=5, beta=0.5, gamma=0.005, x in [-1, 1],
  ``u(0, x) = -sin(πx)``.
* ``chaotic`` — alpha=100/16, beta=100/16², gamma=100/16⁴, x in [0, 2π],
  ``u(0, x) = cos(x)(1 + sin(x))``.

``t_start`` and ``t_end`` are independent of those coefficients. Experiment A
uses the regular regime with ``t_start=0`` and ``t_end`` in
{0.1, 0.25, 0.5, 0.75, 1}. Experiment B uses the chaotic regime the same way.
Experiment C starts from the reference at ``t_start=0.5`` and uses horizons
0.1, 0.25, and 0.5, i.e. ``t_end`` in {0.6, 0.75, 1}.

The reference is a float64 Fourier pseudospectral ETDRK4 solve from physical
time 0, cached under ``experiments/reference_solutions``. It is the evaluation
trajectory and, when ``t_start > 0``, the initial condition. It is not used
as interior supervised data.

Usage:

    # Edit experiments/configs/pinns/ks_pinn.py, then:
    uv run --extra experiments -m experiments.pinns.ks_pinn
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.autograd as autograd
import torch.nn as nn

from gnome import Gnome, JsonlDiagnostics, stack_residuals
from experiments.baselines import SOAP
from experiments.common import (
    DIVERGED_EXIT,
    MLP,
    ModifiedMLP,
    RunLogger,
    cosine_scheduler,
    current_lr,
    diverged,
    pick_device,
)
from experiments.common import pinn_options as pinn
from experiments.reference_solutions import reference_path


EXPERIMENT = "ks_pinn"

REGIMES = {
    "regular": {
        "alpha": 5.0,
        "beta": 0.5,
        "gamma": 0.005,
        "x_min": -1.0,
        "x_max": 1.0,
    },
    "chaotic": {
        "alpha": 100.0 / 16.0,
        "beta": 100.0 / 16.0**2,
        "gamma": 100.0 / 16.0**4,
        "x_min": 0.0,
        "x_max": 2.0 * math.pi,
    },
}


@dataclass(frozen=True)
class KSProblem:
    """Coefficients, spatial interval, and training time window."""

    regime: str
    alpha: float
    beta: float
    gamma: float
    x_min: float
    x_max: float
    t_start: float
    t_end: float

    @property
    def length(self) -> float:
        return self.x_max - self.x_min


@dataclass(frozen=True)
class KSReference:
    """Periodic Fourier trajectory on ``[0, t_end]`` without a repeated endpoint."""

    t: torch.Tensor
    x: torch.Tensor
    u: torch.Tensor


def problem_from_args(args: argparse.Namespace) -> KSProblem:
    """Resolve regime presets. Explicit coefficients override the preset."""
    if args.regime not in REGIMES:
        raise ValueError(
            f"regime must be one of {sorted(REGIMES)}; got {args.regime!r}"
        )
    preset = REGIMES[args.regime]

    def pick(name: str) -> float:
        chosen = getattr(args, name)
        return float(preset[name] if chosen is None else chosen)

    problem = KSProblem(
        regime=args.regime,
        alpha=pick("alpha"),
        beta=pick("beta"),
        gamma=pick("gamma"),
        x_min=pick("x_min"),
        x_max=pick("x_max"),
        t_start=float(args.t_start),
        t_end=float(args.t_end),
    )
    if not math.isfinite(problem.t_start) or problem.t_start < 0.0:
        raise ValueError(f"t_start must be finite and >= 0; got {problem.t_start}")
    if not math.isfinite(problem.t_end) or problem.t_end <= problem.t_start:
        raise ValueError(
            f"t_end must be finite and greater than t_start; got {problem.t_end}"
        )
    if not math.isfinite(problem.x_min) or not math.isfinite(problem.x_max):
        raise ValueError("x_min and x_max must be finite")
    if problem.x_max <= problem.x_min:
        raise ValueError(
            f"x_max must be greater than x_min; got [{problem.x_min}, {problem.x_max}]"
        )
    if not math.isfinite(problem.alpha) or not math.isfinite(problem.beta):
        raise ValueError("alpha and beta must be finite")
    if not math.isfinite(problem.gamma) or problem.gamma <= 0.0:
        raise ValueError(
            f"gamma must be finite and positive so the fourth-order term "
            f"stays in the residual; got {problem.gamma}"
        )
    return problem


def analytic_initial_condition(x: torch.Tensor, regime: str) -> torch.Tensor:
    """Closed-form initial value at physical time 0."""
    if regime == "regular":
        return -torch.sin(math.pi * x)
    if regime == "chaotic":
        return torch.cos(x) * (1.0 + torch.sin(x))
    raise ValueError(f"unknown regime: {regime!r}")


def _analytic_initial_numpy(x: np.ndarray, regime: str) -> np.ndarray:
    if regime == "regular":
        return -np.sin(np.pi * x)
    if regime == "chaotic":
        return np.cos(x) * (1.0 + np.sin(x))
    raise ValueError(f"unknown regime: {regime!r}")


def enforces_periodicity(embedding: str) -> bool:
    """Periodic and Fourier embeddings both use one exact spatial period."""
    return embedding != "none"


# ========================= Models =========================

def build_embedding(problem: KSProblem, embed: str, embed_dim: int, embed_scale: float) -> nn.Module:
    """Map ``(t, x)`` through one exact period of length ``x_max - x_min``."""
    return pinn.build_embedding(
        embed, 2, spatial_dims=(1,), length=problem.length, periodic=True,
        embed_dim=embed_dim, embed_scale=embed_scale,
    )


def build_model(problem: KSProblem, arch: str, hidden: int, depth: int,
                embed: str, embed_dim: int, embed_scale: float) -> nn.Module:
    """``(t, x) → u``. ``depth`` counts affine layers for both architectures."""
    embedding = build_embedding(problem, embed, embed_dim, embed_scale)
    if arch == "mlp":
        return MLP(embedding, hidden=hidden, depth=depth)
    if arch == "modified":
        return ModifiedMLP(embedding, hidden=hidden, depth=depth)
    raise ValueError(f"unknown arch: {arch}")


# ========================= Residuals =========================

def differentiate(model: nn.Module, t: torch.Tensor, x: torch.Tensor, order: int):
    """Return ``u``, ``u_t``, and spatial derivatives ``u_x`` through order ``order``.

    Every derivative is built with ``create_graph=True``, so parameter
    gradients and Gauss–Newton curvature both see the full differential order.
    """
    if order < 1:
        raise ValueError(f"order must be >= 1; got {order}")
    t = t.reshape(-1, 1).clone().requires_grad_(True)
    x = x.reshape(-1, 1).clone().requires_grad_(True)
    u = model(t, x)
    u_t = autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
    spatial = u
    derivatives = []
    for _ in range(order):
        spatial = autograd.grad(
            spatial, x, torch.ones_like(spatial), create_graph=True,
        )[0]
        derivatives.append(spatial)
    return u, u_t, derivatives


def pde_residual(model: nn.Module, t: torch.Tensor, x: torch.Tensor,
                 problem: KSProblem) -> torch.Tensor:
    """``u_t + alpha u u_x + beta u_xx + gamma u_xxxx``."""
    u, u_t, spatial = differentiate(model, t, x, order=4)
    u_x, u_xx, _u_xxx, u_xxxx = spatial
    return (
        u_t
        + problem.alpha * u * u_x
        + problem.beta * u_xx
        + problem.gamma * u_xxxx
    )


class InitialTarget:
    """Initial value at ``t_start``. Analytical at time 0, Fourier otherwise."""

    def __init__(self, problem: KSProblem, reference: KSReference):
        self.problem = problem
        self.analytic = problem.t_start == 0.0
        self.u_hat = None
        if not self.analytic:
            self.u_hat = hat_at_time(reference.t, reference.u, problem.t_start)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.analytic:
            return analytic_initial_condition(x, self.problem.regime)
        return evaluate_series(
            self.u_hat, x, self.problem.x_min, self.problem.length,
        )


def ic_residual(model: nn.Module, x: torch.Tensor, t_start: float,
                target: InitialTarget) -> torch.Tensor:
    """``u(t_start, x) - u_reference(t_start, x)``."""
    t0 = torch.full_like(x, float(t_start))
    return model(t0, x) - target(x)


def bc_residual(model: nn.Module, t: torch.Tensor, problem: KSProblem) -> torch.Tensor:
    """Periodic mismatch of ``u``, ``u_x``, ``u_xx``, and ``u_xxx``."""
    u_left, _, left = differentiate(
        model, t, torch.full_like(t, problem.x_min), order=3,
    )
    u_right, _, right = differentiate(
        model, t, torch.full_like(t, problem.x_max), order=3,
    )
    pieces = [u_left - u_right, *(left[i] - right[i] for i in range(3))]
    return torch.cat(pieces, dim=0)


def use_boundary_loss(embedding: str) -> bool:
    return not enforces_periodicity(embedding)


def residual_blocks(model, batch, problem, target, embedding):
    t_pde, x_pde, x_ic, t_bc = batch
    blocks = [
        pde_residual(model, t_pde, x_pde, problem),
        ic_residual(model, x_ic, problem.t_start, target),
    ]
    if use_boundary_loss(embedding):
        blocks.append(bc_residual(model, t_bc, problem))
    return blocks


def stacked_residuals(model, batch, problem, target, weights, embedding) -> torch.Tensor:
    """PDE and IC blocks, plus the soft periodic block when the embedding is raw."""
    blocks = residual_blocks(model, batch, problem, target, embedding)
    active = list(weights) if use_boundary_loss(embedding) else list(weights)[:2]
    return stack_residuals(blocks, weights=active)


def residual_partition_sizes(batch, embedding) -> list[int]:
    t_pde, _x_pde, x_ic, t_bc = batch
    sizes = [t_pde.numel(), x_ic.numel()]
    if use_boundary_loss(embedding):
        sizes.append(4 * t_bc.numel())
    return sizes


def term_losses(model, batch, problem, target, embedding) -> dict[str, float]:
    """Unweighted mean squares of each residual block."""
    blocks = residual_blocks(model, batch, problem, target, embedding)
    names = ["pde", "ic"] + (["bc"] if use_boundary_loss(embedding) else [])
    return {name: block.pow(2).mean().item() for name, block in zip(names, blocks)}


# ========================= Sampling =========================

def sample_batch(problem: KSProblem, n_pde: int, n_ic: int, n_bc: int,
                 device: torch.device):
    """Uniform collocation on ``[t_start, t_end] × [x_min, x_max)``."""
    span_t = problem.t_end - problem.t_start
    t_pde = problem.t_start + span_t * torch.rand(n_pde, 1, device=device)
    x_pde = problem.x_min + problem.length * torch.rand(n_pde, 1, device=device)
    x_ic = problem.x_min + problem.length * torch.rand(n_ic, 1, device=device)
    t_bc = problem.t_start + span_t * torch.rand(max(n_bc, 1), 1, device=device)
    return t_pde, x_pde, x_ic, t_bc


# ========================= Reference solution =========================

def _tag(value: float) -> str:
    return f"{float(value):.12g}".replace("-", "m").replace(".", "p").replace("+", "")


def reference_cache_path(problem: KSProblem, modes: int, dt: float, n_times: int) -> str:
    """Parameter-specific cache name. ``t_start`` is not part of the trajectory."""
    filename = (
        f"ks_v1_{problem.regime}"
        f"_a{_tag(problem.alpha)}_b{_tag(problem.beta)}_g{_tag(problem.gamma)}"
        f"_x{_tag(problem.x_min)}_{_tag(problem.x_max)}"
        f"_T{_tag(problem.t_end)}_m{modes}_dt{_tag(dt)}_nt{n_times}.pt"
    )
    return reference_path(filename)


def _wave_numbers(modes: int, length: float) -> np.ndarray:
    return 2.0 * np.pi * np.fft.fftfreq(modes, d=length / modes)


def _dealias_mask(modes: int) -> np.ndarray:
    index = np.arange(modes)
    signed = np.where(index <= modes // 2, index, index - modes)
    return np.abs(signed) <= modes // 3


def spectral_rhs(state_hat: np.ndarray, wave_number: np.ndarray, alpha: float,
                 beta: float, gamma: float, dealias: np.ndarray) -> np.ndarray:
    """Fourier form ``(beta k² - gamma k⁴) û - (i alpha k / 2) FFT(u²)``.

    The quadratic product is dealiased with the two-thirds rule. The linear
    symbol is the Fourier multiplier of ``-beta u_xx - gamma u_xxxx``.
    """
    linear = (beta * wave_number**2 - gamma * wave_number**4) * state_hat
    filtered = state_hat * dealias
    state = np.fft.ifft(filtered).real
    product = -0.5j * alpha * wave_number * np.fft.fft(state * state)
    return linear + product * dealias


def _etdrk4_coefficients(linear: np.ndarray, step_size: float):
    """Kassam–Trefethen contour coefficients for ``du/dt = L u + N(u)``."""
    z = step_size * linear
    contour_points = 64
    roots = np.exp(2j * np.pi * (np.arange(contour_points) + 0.5) / contour_points)
    lr = z[:, None] + roots[None, :]
    exp_lr = np.exp(lr)
    q = step_size * np.mean((np.exp(lr / 2.0) - 1.0) / lr, axis=1)
    f1 = step_size * np.mean(
        (-4.0 - lr + exp_lr * (4.0 - 3.0 * lr + lr**2)) / lr**3, axis=1,
    )
    f2 = step_size * np.mean(
        (2.0 + lr + exp_lr * (-2.0 + lr)) / lr**3, axis=1,
    )
    f3 = step_size * np.mean(
        (-4.0 - 3.0 * lr - lr**2 + exp_lr * (4.0 - lr)) / lr**3, axis=1,
    )
    return np.exp(z), np.exp(z / 2.0), q, f1, f2, f3


def ks_reference(
    problem: KSProblem,
    *,
    modes: int,
    dt: float,
    n_times: int,
    cache_path: str | None = None,
    use_cache: bool = True,
) -> KSReference:
    """Integrate the periodic KS equation from physical time 0 with ETDRK4.

    ``modes`` is the number of unique periodic points. ``dt`` is the requested
    step; the stored times are ``n_times`` uniform samples on ``[0, t_end]``,
    and each output interval uses the smallest integer step count whose step
    is at most ``dt``. The cache is reused when the stored parameters match.
    """
    if modes < 8:
        raise ValueError(f"modes must be an integer >= 8; got {modes}")
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be finite and positive; got {dt}")
    if n_times < 2:
        raise ValueError(f"n_times must be >= 2; got {n_times}")
    if cache_path is None:
        cache_path = reference_cache_path(problem, modes, dt, n_times)
    if use_cache and os.path.isfile(cache_path):
        loaded = _load_cached_reference(cache_path, problem, modes, dt, n_times)
        if loaded is not None:
            return loaded

    length = problem.length
    output_dt = problem.t_end / (n_times - 1)
    substeps = max(1, math.ceil(output_dt / dt - 1e-12))
    step_size = output_dt / substeps
    x = problem.x_min + length * np.arange(modes, dtype=np.float64) / modes
    wave_number = _wave_numbers(modes, length)
    dealias = _dealias_mask(modes)
    linear = problem.beta * wave_number**2 - problem.gamma * wave_number**4
    exp_step, exp_half, q_coef, f1, f2, f3 = _etdrk4_coefficients(linear, step_size)

    state = _analytic_initial_numpy(x, problem.regime).astype(np.float64, copy=False)
    state_hat = np.fft.fft(state)
    stored = np.empty((n_times, modes), dtype=np.float64)
    stored[0] = state
    for index in range(1, n_times):
        for _ in range(substeps):
            nonlinear_v = spectral_rhs(
                state_hat, wave_number, problem.alpha, problem.beta,
                problem.gamma, dealias,
            ) - linear * state_hat
            a = exp_half * state_hat + q_coef * nonlinear_v
            nonlinear_a = spectral_rhs(
                a, wave_number, problem.alpha, problem.beta, problem.gamma, dealias,
            ) - linear * a
            b = exp_half * state_hat + q_coef * nonlinear_a
            nonlinear_b = spectral_rhs(
                b, wave_number, problem.alpha, problem.beta, problem.gamma, dealias,
            ) - linear * b
            c = exp_half * a + q_coef * (2.0 * nonlinear_b - nonlinear_v)
            nonlinear_c = spectral_rhs(
                c, wave_number, problem.alpha, problem.beta, problem.gamma, dealias,
            ) - linear * c
            state_hat = (
                exp_step * state_hat
                + f1 * nonlinear_v
                + 2.0 * f2 * (nonlinear_a + nonlinear_b)
                + f3 * nonlinear_c
            )
        stored[index] = np.fft.ifft(state_hat).real
        if not np.isfinite(stored[index]).all():
            raise RuntimeError(
                "KS reference left the finite range. Reduce reference_dt or "
                "raise reference_modes."
            )

    times = np.linspace(0.0, problem.t_end, n_times, dtype=np.float64)
    result = KSReference(
        t=torch.from_numpy(times),
        x=torch.from_numpy(x.copy()),
        u=torch.from_numpy(stored.copy()),
    )
    if use_cache:
        _save_reference(cache_path, result, problem, modes, dt, n_times, step_size, substeps)
    return result


def _save_reference(path, reference, problem, modes, dt, n_times, step_size, substeps):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary = f"{path}.tmp"
    torch.save(
        {
            "version": torch.tensor(1),
            "t": reference.t,
            "x": reference.x,
            "u": reference.u,
            "alpha": torch.tensor(problem.alpha, dtype=torch.float64),
            "beta": torch.tensor(problem.beta, dtype=torch.float64),
            "gamma": torch.tensor(problem.gamma, dtype=torch.float64),
            "x_min": torch.tensor(problem.x_min, dtype=torch.float64),
            "x_max": torch.tensor(problem.x_max, dtype=torch.float64),
            "t_end": torch.tensor(problem.t_end, dtype=torch.float64),
            "modes": torch.tensor(modes),
            "requested_dt": torch.tensor(dt, dtype=torch.float64),
            "n_times": torch.tensor(n_times),
            "step_size": torch.tensor(step_size, dtype=torch.float64),
            "substeps": torch.tensor(substeps),
        },
        temporary,
    )
    os.replace(temporary, path)


def _load_cached_reference(path, problem, modes, dt, n_times):
    blob = torch.load(path, weights_only=True)
    expected = {
        "alpha": problem.alpha,
        "beta": problem.beta,
        "gamma": problem.gamma,
        "x_min": problem.x_min,
        "x_max": problem.x_max,
        "t_end": problem.t_end,
        "modes": modes,
        "requested_dt": dt,
        "n_times": n_times,
    }
    for key, value in expected.items():
        stored = blob.get(key)
        if stored is None or float(stored.detach().cpu().item()) != float(value):
            return None
    reference = KSReference(t=blob["t"], x=blob["x"], u=blob["u"])
    if (
        reference.t.dtype != torch.float64
        or reference.u.dtype != torch.float64
        or reference.t.shape != (n_times,)
        or reference.u.shape != (n_times, modes)
        or reference.x.shape != (modes,)
    ):
        return None
    return reference


def hat_at_time(t_grid: torch.Tensor, field: torch.Tensor, t_query: float) -> torch.Tensor:
    """Fourier coefficients at ``t_query``, linearly blended between frames."""
    times = t_grid.detach().to(dtype=torch.float64, device="cpu")
    values = field.detach().to(dtype=torch.float64, device="cpu")
    query = float(t_query)
    if query <= float(times[0]):
        return torch.fft.fft(values[0])
    if query >= float(times[-1]):
        return torch.fft.fft(values[-1])
    index = int(torch.searchsorted(times, torch.tensor(query)).item())
    span = float(times[index] - times[index - 1])
    if span == 0.0 or abs(query - float(times[index])) <= 1e-12 * max(1.0, abs(query)):
        return torch.fft.fft(values[min(index, values.shape[0] - 1)])
    if abs(query - float(times[index - 1])) <= 1e-12 * max(1.0, abs(query)):
        return torch.fft.fft(values[index - 1])
    weight = (query - float(times[index - 1])) / span
    left = torch.fft.fft(values[index - 1])
    right = torch.fft.fft(values[index])
    return (1.0 - weight) * left + weight * right


def evaluate_series(u_hat: torch.Tensor, x: torch.Tensor, x_min: float,
                    length: float) -> torch.Tensor:
    """Evaluate a periodic Fourier series at arbitrary ``x`` in float64."""
    flat = x.reshape(-1).to(dtype=torch.float64)
    modes = int(u_hat.numel())
    frequency = torch.fft.fftfreq(modes, d=length / modes, device=flat.device, dtype=torch.float64)
    wavenumber = (2.0 * math.pi) * frequency
    hat = u_hat.reshape(-1).to(device=flat.device, dtype=torch.complex128)
    phase = torch.exp(1j * (flat - x_min).unsqueeze(1) * wavenumber.unsqueeze(0))
    values = (phase * hat.unsqueeze(0)).sum(dim=1).real / modes
    return values.to(dtype=x.dtype).reshape_as(x)


def evaluation_field(reference: KSReference, problem: KSProblem, n_times: int | None = None):
    """Reference samples on the training window ``[t_start, t_end]``."""
    count = int(reference.t.numel() if n_times is None else n_times)
    times = torch.linspace(problem.t_start, problem.t_end, count, dtype=torch.float64)
    frames = [
        torch.fft.ifft(hat_at_time(reference.t, reference.u, float(t_query))).real
        for t_query in times.tolist()
    ]
    return times, reference.x, torch.stack(frames, dim=0)


# ========================= Evaluation and figures =========================

def predict_grid(model: nn.Module, t_ref: torch.Tensor, x_ref: torch.Tensor,
                 device: torch.device, batch_size: int = 8192) -> torch.Tensor:
    """Model values on the reference grid, returned as float64 on CPU."""
    nt, nx = t_ref.numel(), x_ref.numel()
    tt, xx = torch.meshgrid(t_ref, x_ref, indexing="ij")
    model_dtype = next(
        (parameter.dtype for parameter in model.parameters() if parameter.is_floating_point()),
        torch.get_default_dtype(),
    )
    t_flat = tt.reshape(-1, 1).to(device=device, dtype=model_dtype)
    x_flat = xx.reshape(-1, 1).to(device=device, dtype=model_dtype)
    was_training = model.training
    model.eval()
    columns = []
    with torch.no_grad():
        for start in range(0, t_flat.shape[0], batch_size):
            columns.append(
                model(t_flat[start:start + batch_size], x_flat[start:start + batch_size])
                .detach().cpu().to(dtype=torch.float64)
            )
    if was_training:
        model.train()
    return torch.cat(columns).reshape(nt, nx)


def relative_errors(prediction: torch.Tensor, reference: torch.Tensor):
    """Global relative L2, the spatial relative L2 at each time, and the terminal value."""
    prediction = prediction.to(dtype=torch.float64)
    reference = reference.to(dtype=torch.float64)
    error = prediction - reference
    per_time_num = error.pow(2).sum(dim=1).sqrt()
    per_time_den = reference.pow(2).sum(dim=1).sqrt().clamp_min(1e-30)
    per_time = per_time_num / per_time_den
    global_error = error.pow(2).sum().sqrt() / reference.pow(2).sum().sqrt().clamp_min(1e-30)
    return float(global_error), per_time, float(per_time[-1])


def save_figures(stem: str, t_ref: torch.Tensor, x_ref: torch.Tensor,
                 reference: torch.Tensor, prediction: torch.Tensor,
                 per_time: torch.Tensor, history: dict[str, list[float]]) -> None:
    """Write the five space-time and convergence figures next to the run log."""
    try:
        import matplotlib
        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"[{EXPERIMENT}] matplotlib is unavailable; skipping figures", flush=True)
        return

    t = t_ref.numpy()
    x = x_ref.numpy()
    # The solver grid omits the repeated endpoint. Close it for the images.
    spacing = float(x_ref[1] - x_ref[0]) if x_ref.numel() > 1 else 1.0
    x_plot = np.concatenate([x, x[:1] + x_ref.numel() * spacing])
    def close(field):
        array = field.numpy()
        return np.concatenate([array, array[:, :1]], axis=1)

    panels = (
        ("reference", close(reference), "Reference"),
        ("prediction", close(prediction), "PINN prediction"),
        ("absolute_error", np.abs(close(prediction) - close(reference)), "Absolute error"),
    )
    for name, field, title in panels:
        figure, axis = plt.subplots(figsize=(7.0, 3.6))
        image = axis.pcolormesh(x_plot, t, field, shading="auto")
        axis.set_xlabel("x")
        axis.set_ylabel("t")
        axis.set_title(title)
        figure.colorbar(image, ax=axis)
        figure.tight_layout()
        figure.savefig(f"{stem}_{name}.png", dpi=140)
        plt.close(figure)

    figure, axis = plt.subplots(figsize=(6.0, 3.4))
    axis.semilogy(t, per_time.numpy())
    axis.set_xlabel("t")
    axis.set_ylabel("relative L2")
    axis.set_title("Spatial relative L2 versus time")
    figure.tight_layout()
    figure.savefig(f"{stem}_rel_l2_time.png", dpi=140)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(6.0, 3.4))
    if history["step"]:
        axis.semilogy(history["step"], history["loss"], label="train loss")
        axis.semilogy(history["step"], history["pde"], label="PDE")
        axis.semilogy(history["step"], history["ic"], label="IC")
        axis.semilogy(history["step"], history["rel_l2"], label="relative L2")
        axis.legend()
    axis.set_xlabel("step")
    axis.set_title("Training convergence")
    figure.tight_layout()
    figure.savefig(f"{stem}_convergence.png", dpi=140)
    plt.close(figure)


# ========================= Optimizer and training =========================

def build_optimizer(name, params, lr, weight_decay, warmup, total_steps,
                    cosine_decay, eps=1e-6, beta1=0.9, beta2=0.99, trust_region=1.0):
    if name == "gnome":
        cfg = dict(
            lr=lr, weight_decay=weight_decay, betas=(beta1, beta2),
            shampoo_beta=beta2, eps=eps, precondition_frequency=20,
            trust_radius=(trust_region if trust_region > 0 else None),
            loss="mse", precondition_1d=True,
        )
        opt = Gnome(params, **cfg)
    elif name == "soap":
        cfg = dict(
            lr=lr, weight_decay=weight_decay, betas=(beta1, beta2),
            shampoo_beta=beta2, eps=1e-8, precondition_frequency=20,
            precondition_1d=True,
        )
        opt = SOAP(params, **cfg)
    elif name == "adamw":
        cfg = dict(lr=lr, weight_decay=weight_decay, betas=(0.9, 0.999), eps=1e-8)
        opt = torch.optim.AdamW(params, **cfg)
    else:
        raise ValueError(f"unknown optimizer: {name}")
    scheduler = cosine_scheduler(opt, warmup, total_steps, cosine_decay)
    cfg["warmup"] = warmup
    cfg["cosine_decay_floor"] = cosine_decay
    return opt, cfg, scheduler


def parse_args(argv=None) -> argparse.Namespace:
    from experiments.common.config import ConfigParser
    parser = ConfigParser(__file__)
    args = parser.parse_args(argv)
    try:
        problem_from_args(args)
    except ValueError as error:
        parser.error(str(error))
    if args.reference_modes < 8:
        parser.error(f"reference_modes must be >= 8; got {args.reference_modes}")
    if not math.isfinite(args.reference_dt) or args.reference_dt <= 0.0:
        parser.error(f"reference_dt must be positive; got {args.reference_dt}")
    if args.reference_n_t < 2:
        parser.error(f"reference_n_t must be >= 2; got {args.reference_n_t}")
    if any(weight < 0.0 for weight in args.weights):
        parser.error("weights must be non-negative")
    if args.embedding == "none" and args.n_bc < 1:
        parser.error("n_bc must be >= 1 when embedding is none")
    return args


@pinn.preserve_default_dtype
def train(args: argparse.Namespace) -> str:
    double = args.float64 or args.optimizer in ("engdw", "soap+ssbroyden")
    torch.set_default_dtype(torch.float64 if double else torch.float32)
    return _train(args)


def _train(args: argparse.Namespace) -> str:
    problem = problem_from_args(args)
    device = pick_device()
    if device.type == "mps" and torch.get_default_dtype() == torch.float64:
        device = torch.device("cpu")
    torch.manual_seed(args.seed)
    model = build_model(
        problem, args.arch, args.hidden, args.depth, args.embedding,
        args.embed_dim, args.embed_scale,
    ).to(device)
    cache_path = reference_cache_path(
        problem, args.reference_modes, args.reference_dt, args.reference_n_t,
    )
    reference_was_cached = os.path.isfile(cache_path)
    if not args.quiet:
        action = "loading cached" if reference_was_cached else "generating"
        print(
            f"[{EXPERIMENT}] {args.optimizer} | {problem.regime} | "
            f"t=[{problem.t_start:g}, {problem.t_end:g}] | "
            f"x=[{problem.x_min:g}, {problem.x_max:g}]\n"
            f"  alpha={problem.alpha:.6g} beta={problem.beta:.6g} "
            f"gamma={problem.gamma:.6g} | embed={args.embedding} | "
            f"{action} Fourier reference...",
            flush=True,
        )
    reference_started = time.perf_counter()
    reference = ks_reference(
        problem, modes=args.reference_modes, dt=args.reference_dt,
        n_times=args.reference_n_t, cache_path=cache_path,
    )
    t_eval, x_eval, u_eval = evaluation_field(reference, problem)
    target = InitialTarget(problem, reference)
    if not args.quiet:
        print(
            f"  reference {tuple(reference.u.shape)} in "
            f"{time.perf_counter() - reference_started:.2f}s | "
            f"eval {tuple(u_eval.shape)}",
            flush=True,
        )

    def residual_fn(model, batch):
        return stacked_residuals(
            model, batch, problem, target, args.weights, args.embedding,
        )

    if args.optimizer in ("soap+ssbroyden", "engdw"):
        opt, opt_cfg, scheduler = pinn.build_extra_optimizer(
            model, args, residual_fn, precondition_frequency=20,
        )
    else:
        opt, opt_cfg, scheduler = build_optimizer(
            args.optimizer, model.parameters(), args.lr, args.weight_decay,
            warmup=args.warmup_steps, total_steps=args.steps,
            cosine_decay=args.cosine_decay, eps=args.eps,
            beta1=args.beta1, beta2=args.beta2, trust_region=args.trust_region,
        )

    n_pde_aux = max(4, int(args.n_pde * args.aux_frac))
    n_ic_aux = max(2, int(args.n_ic * args.aux_frac))
    n_bc_aux = max(2, int(args.n_bc * args.aux_frac))
    run = RunLogger(
        experiment=EXPERIMENT,
        optimizer=args.optimizer,
        seed=args.seed,
        hyperparameters={
            **pinn.metadata(args),
            "diagnostics_every": args.diagnostics_every,
            "optimizer": args.optimizer,
            "regime": problem.regime,
            "alpha": problem.alpha,
            "beta": problem.beta,
            "gamma": problem.gamma,
            "x_domain": (problem.x_min, problem.x_max),
            "t_domain": (problem.t_start, problem.t_end),
            "weights": list(args.weights),
            "periodic_embedding": enforces_periodicity(args.embedding),
            "boundary_loss": use_boundary_loss(args.embedding),
            "partition_residuals": (
                args.optimizer == "gnome" and args.partition_residuals
            ),
            "arch": args.arch,
            "embed": args.embedding,
            "steps": args.steps,
            "hidden": args.hidden,
            "depth": args.depth,
            "n_pde": args.n_pde,
            "n_ic": args.n_ic,
            "n_bc": args.n_bc,
            "n_params": sum(parameter.numel() for parameter in model.parameters()),
            "reference_method": "Fourier ETDRK4",
            "reference_path": cache_path,
            "reference_modes": args.reference_modes,
            "reference_dt": args.reference_dt,
            "reference_n_t": args.reference_n_t,
            "device": str(device),
            "dtype": str(torch.get_default_dtype()),
            **{f"opt.{key}": value for key, value in opt_cfg.items()},
        },
        runs_dir=args.runs_dir,
    )
    diag = None
    if args.diagnostics_every > 0:
        if args.optimizer != "gnome":
            raise SystemExit(
                f"--diagnostics-every is Gnome-only; --optimizer {args.optimizer} "
                "exposes no diagnostics hook."
            )
        diag_params = (
            None if not args.diagnostics_params
            else [int(item) for item in args.diagnostics_params.split(",")]
        )
        diag = JsonlDiagnostics(
            os.path.join(os.path.dirname(run.path) or ".", f"{run.run_id}.diag.jsonl"),
            params=diag_params,
        )

    sampler = pinn.BatchSampler(
        args, lambda: sample_batch(problem, args.n_pde, args.n_ic, args.n_bc, device),
    )
    window: list[float] = []
    history = {"step": [], "loss": [], "pde": [], "ic": [], "rel_l2": []}
    last_avg = last_rel = last_terminal = float("nan")
    last_terms = {"pde": float("nan"), "ic": float("nan")}
    last_curve: list[float] = []
    best_avg = best_rel = float("inf")
    loop_started = time.perf_counter()
    hybrid = args.optimizer == "soap+ssbroyden"

    for step in range(args.steps):
        quasi_newton = hybrid and step >= args.soap_steps
        if hybrid and step == args.soap_steps:
            opt = pinn.build_ssbroyden_phase(model, args)
            scheduler = None
            run.log("optimizer", step=step, optimizer="ssbroyden")
        main_batch = sampler.batch(step)
        if args.optimizer == "gnome":
            aux_batch = (
                pinn.subsample_txc(main_batch, n_pde_aux, n_ic_aux, n_bc_aux)
                if sampler.fixed_batch is not None
                else sample_batch(problem, n_pde_aux, n_ic_aux, n_bc_aux, device)
            )

            def main_closure(batch=main_batch):
                residual = residual_fn(model, batch)
                return residual, torch.zeros_like(residual)

            def aux_closure(batch=aux_batch):
                residual = residual_fn(model, batch)
                return residual, torch.zeros_like(residual)

            loss = opt.step(
                main_closure, aux_closure,
                surrogate_partition_sizes=(
                    residual_partition_sizes(aux_batch, args.embedding)
                    if args.partition_residuals else None
                ),
            )
        elif args.optimizer == "engdw":
            loss = opt.step(main_batch)
        elif quasi_newton:
            loss = pinn.refinement_step(opt, model, main_batch, residual_fn)
        else:
            opt.zero_grad()
            loss = residual_fn(model, main_batch).square().mean()
            loss.backward()
            opt.step()

        if (
            diag is not None and args.optimizer == "gnome"
            and (step + 1) % args.diagnostics_every == 0
        ):
            for record in opt.get_diagnostics(params=diag.params):
                diag(record)
        if scheduler is not None:
            scheduler.step()

        loss_val = float(loss.detach().item()) if torch.is_tensor(loss) else float(loss)
        if diverged(loss_val):
            if diag is not None:
                diag.close()
            run.finish(completed=False, diverged=True, diverged_step=step)
            print(f"[{EXPERIMENT}] diverged at step {step} — stopping.", flush=True)
            raise SystemExit(DIVERGED_EXIT)
        run.log_train(step, loss=loss_val, lr=current_lr(opt), **pinn.phase_metrics(args, step))
        window.append(loss_val)

        logged = (args.log_every and (step + 1) % args.log_every == 0) or step + 1 == args.steps
        logged = logged or (hybrid and step + 1 == args.soap_steps)
        if logged:
            terms = term_losses(
                model,
                sample_batch(problem, args.n_pde, args.n_ic, args.n_bc, device),
                problem, target, args.embedding,
            )
            prediction = predict_grid(model, t_eval, x_eval, device)
            rel, curve, terminal = relative_errors(prediction, u_eval)
            last_avg = sum(window) / len(window)
            last_terms = terms
            last_rel, last_terminal = rel, terminal
            last_curve = [float(value) for value in curve.tolist()]
            best_avg = min(best_avg, last_avg)
            best_rel = min(best_rel, rel)
            history["step"].append(step + 1)
            history["loss"].append(last_avg)
            history["pde"].append(terms["pde"])
            history["ic"].append(terms["ic"])
            history["rel_l2"].append(rel)
            run.log_val(
                step + 1, loss=last_avg, lr=current_lr(opt), rel_l2=rel,
                rel_l2_terminal=terminal, rel_l2_t=last_curve, **terms,
            )
            if not args.quiet:
                elapsed = (time.perf_counter() - loop_started) / (step + 1) * 1000
                bc_text = f"  bc={terms['bc']:.3e}" if "bc" in terms else ""
                print(
                    f"  step {step + 1:6d}/{args.steps}  avg_train={last_avg:.4e}  "
                    f"pde={terms['pde']:.3e}  ic={terms['ic']:.3e}{bc_text}  "
                    f"rel_l2={rel:.3e}  rel_l2_T={terminal:.3e}  {elapsed:.1f} ms/step",
                    flush=True,
                )
            window.clear()

    if diag is not None:
        diag.close()
    train_seconds = time.perf_counter() - loop_started
    summary = dict(
        final_dtype=str(next(model.parameters()).dtype),
        final_device=str(device),
        final_avg_train=last_avg,
        best_avg_train=best_avg,
        final_pde=last_terms["pde"],
        final_ic=last_terms["ic"],
        final_rel_l2=last_rel,
        best_rel_l2=best_rel,
        final_rel_l2_terminal=last_terminal,
        rel_l2_t=last_curve,
        train_seconds=train_seconds,
    )
    if "bc" in last_terms:
        summary["final_bc"] = last_terms["bc"]
    path = run.finish(completed=True, **summary)
    if args.plots and not args.quiet:
        prediction = predict_grid(model, t_eval, x_eval, device)
        _rel, curve, _terminal = relative_errors(prediction, u_eval)
        save_figures(
            os.path.splitext(path)[0], t_eval, x_eval, u_eval, prediction, curve, history,
        )
    if not args.quiet:
        print(f"[{EXPERIMENT}] saved → {path}")
        print(
            f"  final pde={last_terms['pde']:.3e}  ic={last_terms['ic']:.3e}  "
            f"rel_l2={last_rel:.3e}  rel_l2_T={last_terminal:.3e}  "
            f"train={train_seconds:.1f}s",
            flush=True,
        )
    return path


def main():
    train(parse_args())


if __name__ == "__main__":
    main()
