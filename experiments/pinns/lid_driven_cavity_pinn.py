"""Steady lid-driven cavity: AdamW vs SOAP vs Gnome vs ENGD-W.

Wang et al., arXiv:2502.00604, Table 3 / Appendix G.6. Incompressible
Navier-Stokes on the unit square at Reynolds number 5000::

    (u · ∇) u + ∇p - (1/Re) Δu = 0,    ∇ · u = 0,    (x, y) ∈ (0, 1)²

The top wall moves with the paper's smoothed lid,

    u(x, 1) = 1 - cosh(C₀ (x - 1/2)) / cosh(C₀ / 2),    v(x, 1) = 0,

C₀ = 50, which is exactly no-slip at the two top corners. The other three
walls are no-slip. Relative L2 is the velocity magnitude √(u² + v²) on the
reference grid. Pressure is fixed only up to a constant, so the loss pins
p(0, 0) = 0 and the reported error ignores pressure.

The reference is a vorticity-streamfunction Newton solve with central
differences and Thom wall vorticity, cached under
``experiments/reference_solutions``. It is regenerated when ``re``,
``reference_n``, or ``lid_c0`` changes. Ghia, Ghia & Shin (JCP 1982) is the
check for the classical discontinuous lid; the training reference uses the
smoothed lid above, so those centerline numbers are not the training target.

This runner follows the other PINNs: resampled collocation, static block
weights, a tanh MLP, shared warmup/cosine schedules, and JSONL logs. It does
not use the paper's PirateNet, random weight factorization, or gradient-norm
loss balancing. Sampling counts, width, and depth are local defaults. ENGD-W
uses float64 and a dense sample-space solve; keep ``n_pde`` and ``n_bc``
small for that optimizer.

Usage (edit the mirrored CONFIG, then run)::

    uv run --extra experiments -m experiments.pinns.lid_driven_cavity_pinn
"""
from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.autograd as autograd
import torch.nn as nn

from gnome import Gnome, JsonlDiagnostics, stack_residuals
from experiments.baselines import SOAP
from experiments.common import (
    DIVERGED_EXIT,
    diverged,
    RunLogger,
    cosine_scheduler,
    current_lr,
    pick_device,
)
from experiments.common import MLP as _SharedMLP, ConcatEmbedding
from experiments.common import pinn_options as pinn
from experiments.reference_solutions import reference_path


EXPERIMENT = "lid_driven_cavity_pinn"
RE_DEFAULT = 5000.0
LID_C0_DEFAULT = 50.0
REFERENCE_N_DEFAULT = 129
# Ghia, Ghia & Shin (1982), Table I. y = k/128 on their 129-point grid.
# The classical benchmark drives the lid at unit speed and leaves the corners
# discontinuous. Re=3200's published -0.86636 entry is a known typo and is omitted.
GHIA_U_Y = np.array(
    [128, 125, 124, 123, 122, 109, 94, 79, 64, 58, 36, 22, 13, 9, 8, 7, 0],
    dtype=np.float64,
) / 128.0
GHIA_U = {
    100: np.array([
        1.0, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641,
        -0.20581, -0.21090, -0.15662, -0.10150, -0.06434, -0.04775, -0.04192,
        -0.03717, 0.0,
    ]),
    5000: np.array([
        1.0, 0.48223, 0.46120, 0.45992, 0.46036, 0.33556, 0.20087, 0.08183,
        -0.03039, -0.07404, -0.22855, -0.33050, -0.40435, -0.43643, -0.42901,
        -0.41165, 0.0,
    ]),
}
BLOCK_NAMES = ("continuity", "momentum_x", "momentum_y", "bc_u", "bc_v", "gauge")


# ========================= Lid and reference solver =========================

def lid_velocity(x, c0: float = LID_C0_DEFAULT):
    """Smoothed unit lid. Corners are exactly zero because cosh is even."""
    if isinstance(x, torch.Tensor):
        return 1 - torch.cosh(c0 * (x - 0.5)) / math.cosh(0.5 * c0)
    return 1 - np.cosh(c0 * (x - 0.5)) / math.cosh(0.5 * c0)


def lid_nodes(n: int, lid: str, lid_c0: float) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(x, u_lid)`` on ``n`` nodes. ``constant`` is the Ghia lid."""
    x = np.linspace(0.0, 1.0, n)
    if lid == "constant":
        u = np.ones(n)
        u[0] = u[-1] = 0.0
        return x, u
    if lid == "smooth":
        return x, np.asarray(lid_velocity(x, lid_c0), dtype=np.float64)
    raise ValueError(f"unknown lid: {lid}")


def _reynolds_path(re: float) -> list[float]:
    """Increase Re in modest factors so the fine-grid Newton step stays in range."""
    anchors = (10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0, 1000.0,
               1600.0, 2500.0, 4000.0, 5000.0, 7500.0, 10000.0)
    path = [step for step in anchors if step < re]
    path.append(float(re))
    unique = []
    for step in path:
        if not unique or step > unique[-1] * (1 + 1e-9):
            unique.append(float(step))
    return unique


def cavity_newton_system(state, re: float, n: int, lid_u, with_jacobian: bool = True):
    """Steady vorticity-streamfunction residual, and its sparse Jacobian.

    Unknowns are interior ψ then interior ω, row-major in y. Walls are ψ = 0.
    Thom's formula supplies wall vorticity, including the moving lid. The
    discrete equations are ∇²ψ + ω = 0 and (u·∇)ω - (1/Re) ∇²ω = 0.
    """
    import scipy.sparse

    m = n - 2
    mm = m * m
    h = 1.0 / (n - 1)
    nu = 1.0 / re
    psi = state[:mm]
    omega = state[mm:]
    residual = np.empty(2 * mm)
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    def loc(i: int, j: int) -> int:
        return (j - 1) * m + (i - 1)

    def psi_terms(i: int, j: int):
        if i <= 0 or j <= 0 or i >= n - 1 or j >= n - 1:
            return 0.0, ()
        k = loc(i, j)
        return float(psi[k]), ((k, 1.0),)

    def omega_terms(i: int, j: int):
        if 1 <= i <= n - 2 and 1 <= j <= n - 2:
            k = loc(i, j)
            return float(omega[k]), ((mm + k, 1.0),)
        if j == 0 and 1 <= i <= n - 2:
            k = loc(i, 1)
            return -2.0 * psi[k] / h**2, ((k, -2.0 / h**2),)
        if j == n - 1 and 1 <= i <= n - 2:
            k = loc(i, n - 2)
            return -2.0 * psi[k] / h**2 - 2.0 * lid_u[i] / h, ((k, -2.0 / h**2),)
        if i == 0 and 1 <= j <= n - 2:
            k = loc(1, j)
            return -2.0 * psi[k] / h**2, ((k, -2.0 / h**2),)
        if i == n - 1 and 1 <= j <= n - 2:
            k = loc(n - 2, j)
            return -2.0 * psi[k] / h**2, ((k, -2.0 / h**2),)
        return 0.0, ()

    def accumulate(row: int, pieces):
        if not with_jacobian:
            return
        acc: dict[int, float] = {}
        for scale, terms in pieces:
            for col, deriv in terms:
                acc[col] = acc.get(col, 0.0) + scale * deriv
        for col, deriv in acc.items():
            if deriv != 0.0:
                rows.append(row)
                cols.append(col)
                data.append(deriv)

    for j in range(1, n - 1):
        for i in range(1, n - 1):
            k = loc(i, j)
            pe, pe_d = psi_terms(i + 1, j)
            pw, pw_d = psi_terms(i - 1, j)
            pn, pn_d = psi_terms(i, j + 1)
            ps, ps_d = psi_terms(i, j - 1)
            lap = (pe + pw + pn + ps - 4.0 * psi[k]) / h**2
            residual[k] = lap + omega[k]
            accumulate(k, [
                (1.0 / h**2, pe_d), (1.0 / h**2, pw_d),
                (1.0 / h**2, pn_d), (1.0 / h**2, ps_d),
                (-4.0 / h**2, ((k, 1.0),)),
                (1.0, ((mm + k, 1.0),)),
            ])

            oe, oe_d = omega_terms(i + 1, j)
            ow, ow_d = omega_terms(i - 1, j)
            on, on_d = omega_terms(i, j + 1)
            os_, os_d = omega_terms(i, j - 1)
            ox = (oe - ow) / (2.0 * h)
            oy = (on - os_) / (2.0 * h)
            lap_o = (oe + ow + on + os_ - 4.0 * omega[k]) / h**2
            u = (pn - ps) / (2.0 * h)
            v = -(pe - pw) / (2.0 * h)
            row = mm + k
            residual[row] = u * ox + v * oy - nu * lap_o
            accumulate(row, [
                (ox / (2.0 * h), pn_d), (-ox / (2.0 * h), ps_d),
                (-oy / (2.0 * h), pe_d), (oy / (2.0 * h), pw_d),
                (u / (2.0 * h), oe_d), (-u / (2.0 * h), ow_d),
                (v / (2.0 * h), on_d), (-v / (2.0 * h), os_d),
                (-nu / h**2, oe_d), (-nu / h**2, ow_d),
                (-nu / h**2, on_d), (-nu / h**2, os_d),
                (4.0 * nu / h**2, ((mm + k, 1.0),)),
            ])

    if not with_jacobian:
        return residual, None
    matrix = scipy.sparse.coo_matrix(
        (data, (rows, cols)), shape=(2 * mm, 2 * mm),
    ).tocsc()
    return residual, matrix


def _newton(state, re: float, n: int, lid_u, tol: float, quiet: bool, max_iter: int = 40):
    import scipy.sparse.linalg

    for it in range(max_iter):
        residual, jac = cavity_newton_system(state, re, n, lid_u)
        norm = float(np.linalg.norm(residual, ord=np.inf))
        if not quiet:
            print(f"  [{EXPERIMENT}] reference Re={re:g} iter={it} ||F||∞={norm:.3e}", flush=True)
        if norm < tol:
            return state
        base = float(np.linalg.norm(residual))
        delta = scipy.sparse.linalg.spsolve(jac, -residual)
        if not np.all(np.isfinite(delta)):
            raise RuntimeError(f"lid-driven cavity Newton produced a non-finite step at Re={re:g}")
        # The wall vorticity makes ||F||∞ spike under a full step even when the
        # L2 residual decreases, so the line search follows the L2 norm.
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01):
            trial = state + alpha * delta
            trial_residual, _ = cavity_newton_system(trial, re, n, lid_u, with_jacobian=False)
            if float(np.linalg.norm(trial_residual)) < base:
                state = trial
                accepted = True
                break
        if not accepted:
            raise RuntimeError(
                f"lid-driven cavity Newton stalled at Re={re:g} with ||F||∞={norm:.3e}"
            )
    residual, _ = cavity_newton_system(state, re, n, lid_u, with_jacobian=False)
    norm = float(np.linalg.norm(residual, ord=np.inf))
    raise RuntimeError(
        f"lid-driven cavity Newton did not reach {tol:g} at Re={re:g}; ||F||∞={norm:.3e}"
    )


def _velocity_field(psi_vec, n: int, lid_u):
    h = 1.0 / (n - 1)
    m = n - 2
    psi = np.zeros((n, n))
    psi[1:-1, 1:-1] = np.asarray(psi_vec).reshape(m, m)
    u = np.zeros((n, n))
    v = np.zeros((n, n))
    u[-1] = lid_u
    u[1:-1, 1:-1] = (psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2.0 * h)
    v[1:-1, 1:-1] = -(psi[1:-1, 2:] - psi[1:-1, :-2]) / (2.0 * h)
    return psi, u, v


def solve_cavity(re: float, n: int, *, lid: str = "smooth", lid_c0: float = LID_C0_DEFAULT,
                 tol: float = 1e-8, quiet: bool = True) -> dict:
    """Solve the steady cavity. ``u`` and ``v`` are shaped ``(n, n)``, y then x."""
    if n < 8:
        raise ValueError("reference_n must be at least 8")
    x, lid_u = lid_nodes(n, lid, lid_c0)
    mm = (n - 2) ** 2
    state = np.zeros(2 * mm)
    for reynolds in _reynolds_path(re):
        state = _newton(state, reynolds, n, lid_u, tol, quiet)
    _, u, v = _velocity_field(state[:mm], n, lid_u)
    return {
        "x": x, "y": x.copy(), "u": u, "v": v,
        "re": float(re), "lid": lid, "lid_c0": None if lid == "constant" else float(lid_c0),
        "residual_inf": tol,
    }


def ghia_centerline_error(x, y, u, re: int) -> float:
    """Max-abs error of vertical-centerline u against Ghia Table I."""
    if re not in GHIA_U:
        raise KeyError(f"no Ghia u table for Re={re}")
    i = int(np.argmin(np.abs(np.asarray(x) - 0.5)))
    order = np.argsort(GHIA_U_Y)
    predicted = np.interp(GHIA_U_Y[order], np.asarray(y), np.asarray(u)[:, i])
    return float(np.max(np.abs(predicted - GHIA_U[re][order])))


def reference_cache_path(re: float, n: int, lid_c0: float) -> str:
    return reference_path(f"lid_driven_cavity_v1_re{re:.6g}_n{n}_c0{lid_c0:.6g}.pt")


def load_cavity_reference(re: float, n: int, lid_c0: float, quiet: bool = False) -> dict:
    """Load the smoothed-lid reference, generating and caching it on first use."""
    path = reference_cache_path(re, n, lid_c0)
    if os.path.isfile(path):
        return torch.load(path, map_location="cpu", weights_only=False)
    if not quiet:
        print(
            f"[{EXPERIMENT}] generating Re={re:g} reference on a {n}×{n} grid "
            f"(smoothed lid C0={lid_c0:g}) → {path}",
            flush=True,
        )
    solved = solve_cavity(re, n, lid="smooth", lid_c0=lid_c0, quiet=quiet)
    payload = {
        "x": torch.tensor(solved["x"], dtype=torch.float64),
        "y": torch.tensor(solved["y"], dtype=torch.float64),
        "u": torch.tensor(solved["u"], dtype=torch.float64),
        "v": torch.tensor(solved["v"], dtype=torch.float64),
        "re": float(re),
        "lid_c0": float(lid_c0),
        "n": int(n),
        "solver": "vorticity-streamfunction Newton, central differences, Thom BC",
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = path + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)
    return payload


# ========================= Model and residuals =========================

class PINN(_SharedMLP):
    """Tanh MLP mapping (x, y) to (u, v, p). Depth counts every linear layer."""

    def __init__(self, hidden: int = 128, depth: int = 6, embedding: nn.Module | None = None):
        super().__init__(
            embedding if embedding is not None else ConcatEmbedding(2),
            hidden=hidden, depth=depth, out_features=3,
        )


def ns_residual(model: nn.Module, x: torch.Tensor, y: torch.Tensor, re: float):
    """Continuity and both momentum residuals at interior collocation points."""
    x = x.clone().requires_grad_(True)
    y = y.clone().requires_grad_(True)
    uvp = model(x, y)
    u, v, p = uvp[:, 0:1], uvp[:, 1:2], uvp[:, 2:3]
    u_x, u_y = autograd.grad(u, [x, y], torch.ones_like(u), create_graph=True)
    v_x, v_y = autograd.grad(v, [x, y], torch.ones_like(v), create_graph=True)
    p_x, p_y = autograd.grad(p, [x, y], torch.ones_like(p), create_graph=True)
    u_xx = autograd.grad(u_x, x, torch.ones_like(u_x), create_graph=True)[0]
    u_yy = autograd.grad(u_y, y, torch.ones_like(u_y), create_graph=True)[0]
    v_xx = autograd.grad(v_x, x, torch.ones_like(v_x), create_graph=True)[0]
    v_yy = autograd.grad(v_y, y, torch.ones_like(v_y), create_graph=True)[0]
    nu = 1.0 / re
    continuity = u_x + v_y
    momentum_x = u * u_x + v * u_y + p_x - nu * (u_xx + u_yy)
    momentum_y = u * v_x + v * v_y + p_y - nu * (v_xx + v_yy)
    return continuity, momentum_x, momentum_y


def bc_residual(model: nn.Module, x: torch.Tensor, y: torch.Tensor, lid_c0: float):
    """Velocity residuals. The lid is the wall y = 1; every other wall is no-slip."""
    pred = model(x, y)
    on_lid = y == 1
    u_target = torch.where(on_lid, lid_velocity(x, lid_c0), torch.zeros_like(x))
    return pred[:, 0:1] - u_target, pred[:, 1:2]


def pressure_gauge(model: nn.Module, like: torch.Tensor) -> torch.Tensor:
    """Pin the additive pressure constant at the origin."""
    origin = torch.zeros(1, 1, device=like.device, dtype=like.dtype)
    return model(origin, origin)[:, 2:3]


def sample_batch(n_pde: int, n_bc: int, device: torch.device, dtype: torch.dtype):
    """Interior points, then ``n_bc`` points on each wall: bottom, right, top, left."""
    kw = dict(device=device, dtype=dtype)
    x_pde = torch.rand(n_pde, 1, **kw)
    y_pde = torch.rand(n_pde, 1, **kw)
    along = torch.rand(n_bc, 1, **kw)
    zero = torch.zeros(n_bc, 1, **kw)
    one = torch.ones(n_bc, 1, **kw)
    x_bc = torch.cat((along, one, along, zero), 0)
    y_bc = torch.cat((zero, along, one, along), 0)
    return (x_pde, y_pde), (x_bc, y_bc)


def _walls(bc):
    x, y = bc
    count = x.shape[0] // 4
    return [tuple(part[i * count:(i + 1) * count] for part in bc) for i in range(4)]


def subsample_batch(batch, n_pde: int, n_bc: int):
    """Subsample the interior and each wall separately, without mixing walls."""
    pde = pinn.subsample_block(batch[0], n_pde)
    walls = [pinn.subsample_block(wall, n_bc) for wall in _walls(batch[1])]
    bc = tuple(torch.cat(parts, 0) for parts in zip(*walls))
    return pde, bc


def residual_blocks(model, batch, re: float, lid_c0: float):
    pde, bc = batch
    continuity, momentum_x, momentum_y = ns_residual(model, *pde, re)
    bc_u, bc_v = bc_residual(model, *bc, lid_c0)
    return [continuity, momentum_x, momentum_y, bc_u, bc_v, pressure_gauge(model, pde[0])]


def residual_partition_sizes(batch) -> list[int]:
    """Element counts in stacking order, including the single pressure gauge."""
    n_pde = batch[0][0].shape[0]
    n_bc = batch[1][0].shape[0]
    return [n_pde, n_pde, n_pde, n_bc, n_bc, 1]


def stacked_residuals(model, batch, re: float, lid_c0: float, weights) -> torch.Tensor:
    return stack_residuals(residual_blocks(model, batch, re, lid_c0), weights=list(weights))


def term_losses(model, batch, re: float, lid_c0: float) -> dict[str, float]:
    """Unweighted per-block MSEs. The gauge block is the squared pressure at the origin."""
    blocks = residual_blocks(model, batch, re, lid_c0)
    return {name: block.pow(2).mean().item() for name, block in zip(BLOCK_NAMES, blocks)}


# ========================= Evaluation =========================

def eval_rel_l2(model: nn.Module, ref: dict, batch_size: int = 8192) -> dict[str, float]:
    """Relative L2 of u, v, and speed against a reference grid. Pressure is not scored."""
    param = next(model.parameters())
    x = ref["x"].to(device=param.device, dtype=param.dtype)
    y = ref["y"].to(device=param.device, dtype=param.dtype)
    u_ref = ref["u"].to(device=param.device, dtype=param.dtype)
    v_ref = ref["v"].to(device=param.device, dtype=param.dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    coords = (xx.reshape(-1, 1), yy.reshape(-1, 1))
    was_training = model.training
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, coords[0].shape[0], batch_size):
            sl = slice(start, start + batch_size)
            predictions.append(model(coords[0][sl], coords[1][sl]))
    if was_training:
        model.train()
    pred = torch.cat(predictions).reshape(*u_ref.shape, 3)
    u, v = pred[..., 0], pred[..., 1]

    def rel(a, b):
        denom = b.pow(2).sum().sqrt()
        return float((a - b).pow(2).sum().sqrt() / denom)

    speed, speed_ref = (u.square() + v.square()).sqrt(), (u_ref.square() + v_ref.square()).sqrt()
    return {"rel_l2": rel(speed, speed_ref), "rel_l2_u": rel(u, u_ref), "rel_l2_v": rel(v, v_ref)}


# ========================= Optimizer factory =========================

def build_optimizer(
    name: str, params, lr: float, weight_decay: float,
    warmup: int, total_steps: int, cosine_decay: float, eps: float = 1e-6,
    beta1: float = 0.9, beta2: float = 0.99, trust_region: float = 1.0,
):
    """Construct the optimizer and the shared warmup plus cosine schedule."""
    if name == "gnome":
        cfg = dict(
            lr=lr, weight_decay=weight_decay,
            betas=(beta1, beta2), shampoo_beta=beta2, eps=eps,
            precondition_frequency=10,
            trust_radius=(trust_region if trust_region > 0 else None),
            loss="mse", precondition_1d=True,
        )
        opt = Gnome(params, **cfg)
    elif name == "soap":
        cfg = dict(
            lr=lr, weight_decay=weight_decay,
            betas=(beta1, beta2), shampoo_beta=beta2, eps=1e-8,
            precondition_frequency=10, precondition_1d=True,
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


# ========================= CLI / training =========================

def parse_args(argv=None) -> argparse.Namespace:
    from experiments.common.config import ConfigParser
    parser = ConfigParser(__file__)
    args = parser.parse_args(argv)
    for name in ("steps", "n_pde", "n_bc", "hidden", "reference_n"):
        if getattr(args, name) < 1:
            parser.error(f"{name} must be positive")
    if args.reference_n < 8:
        parser.error("reference_n must be at least 8")
    if args.depth < 2:
        parser.error("depth must be at least 2")
    if not math.isfinite(args.re) or args.re <= 0:
        parser.error("re must be finite and positive")
    if not math.isfinite(args.lid_c0) or args.lid_c0 <= 0:
        parser.error("lid_c0 must be finite and positive")
    if any(weight < 0 for weight in args.weights):
        parser.error("weights must be non-negative")
    for name in ("log_every", "diagnostics_every", "warmup_steps"):
        if getattr(args, name) < 0:
            parser.error(f"{name} must be nonnegative")
    if not 0 < args.aux_frac <= 1:
        parser.error("aux_frac must be in (0, 1]")
    if not 0 <= args.cosine_decay <= 1:
        parser.error("cosine_decay must be in [0, 1]")
    return args


@pinn.preserve_default_dtype
def train(args: argparse.Namespace) -> str:
    hybrid = args.optimizer == "soap+ssbroyden"
    torch.manual_seed(args.seed)
    device = pick_device()
    dtype = torch.float64 if args.float64 or hybrid or args.optimizer == "engdw" else torch.float32
    if device.type == "mps" and dtype is torch.float64:
        device = torch.device("cpu")
        if not args.quiet:
            print(f"[{EXPERIMENT}] float64 requested; MPS has no float64 — using CPU.", flush=True)
    dtype_name = str(dtype).removeprefix("torch.")

    embedding = pinn.build_embedding(
        args.embedding, 2, spatial_dims=(0, 1), length=1.0,
        embed_dim=args.embed_dim, embed_scale=args.embed_scale,
    )
    model = PINN(hidden=args.hidden, depth=args.depth, embedding=embedding).to(device=device, dtype=dtype)
    residual_fn = lambda model, batch: stacked_residuals(
        model, batch, args.re, args.lid_c0, args.weights,
    )
    if args.optimizer in ("soap+ssbroyden", "engdw"):
        opt, opt_cfg, scheduler = pinn.build_extra_optimizer(model, args, residual_fn)
    else:
        opt, opt_cfg, scheduler = build_optimizer(
            args.optimizer, model.parameters(), args.lr, args.weight_decay,
            warmup=args.warmup_steps, total_steps=args.steps,
            cosine_decay=args.cosine_decay, eps=args.eps,
            beta1=args.beta1, beta2=args.beta2, trust_region=args.trust_region,
        )

    n_pde_aux = max(8, int(args.n_pde * args.aux_frac))
    n_bc_aux = max(2, int(args.n_bc * args.aux_frac))
    if args.optimizer != "gnome":
        n_pde_aux = n_bc_aux = 0
    n_params = sum(p.numel() for p in model.parameters())
    reference = load_cavity_reference(args.re, args.reference_n, args.lid_c0, quiet=args.quiet)

    hyperparameters = {
        **pinn.metadata(args),
        "diagnostics_every": args.diagnostics_every,
        "optimizer": args.optimizer,
        "partition_residuals": args.optimizer == "gnome" and args.partition_residuals,
        "weights": list(args.weights),
        "weight_names": list(BLOCK_NAMES),
        "steps": args.steps,
        "dtype": dtype_name,
        "hidden": args.hidden,
        "depth": args.depth,
        "n_pde": args.n_pde,
        "n_bc_per_wall": args.n_bc,
        "n_pde_aux": n_pde_aux,
        "n_bc_aux_per_wall": n_bc_aux,
        "n_params": n_params,
        "re": args.re,
        "lid_c0": args.lid_c0,
        "reference_n": args.reference_n,
        "reference_solver": "vorticity-streamfunction Newton, central differences, Thom BC",
        "benchmark": "Wang et al. 2025 lid-driven cavity, Re=5000",
        "device": str(device),
        **{f"opt.{k}": v for k, v in opt_cfg.items()},
    }
    run = RunLogger(
        experiment=EXPERIMENT, optimizer=args.optimizer, seed=args.seed,
        hyperparameters=hyperparameters, runs_dir=args.runs_dir,
    )
    diag = None
    if args.diagnostics_every > 0:
        diag_params = (
            None if not args.diagnostics_params
            else [int(part) for part in args.diagnostics_params.split(",")]
        )
        diag_path = os.path.join(os.path.dirname(run.path) or ".", f"{run.run_id}.diag.jsonl")
        diag = JsonlDiagnostics(diag_path, params=diag_params)

    if not args.quiet:
        print(
            f"[{EXPERIMENT}] {args.optimizer} | Re={args.re:g} | C0={args.lid_c0:g} | "
            f"params={n_params:,} | dtype={dtype_name} | device={device}\n"
            f"  N_pde={args.n_pde} N_bc/wall={args.n_bc} | "
            f"aux={n_pde_aux}/{n_bc_aux} | steps={args.steps}",
            flush=True,
        )
    t_start = time.perf_counter()
    window: list[float] = []
    last_avg = last_rel = float("nan")
    last_terms = {name: float("nan") for name in BLOCK_NAMES}
    best_avg = best_rel = float("inf")
    draw = lambda: sample_batch(args.n_pde, args.n_bc, device, dtype)
    sampler = pinn.BatchSampler(args, draw)

    for step in range(args.steps):
        quasi_newton = hybrid and step >= args.soap_steps
        if hybrid and step == args.soap_steps:
            opt = pinn.build_ssbroyden_phase(model, args)
            scheduler = None
            run.log("optimizer", step=step, optimizer="ssbroyden")
        main_batch = sampler.batch(step)
        if args.optimizer == "gnome":
            aux_batch = (
                subsample_batch(main_batch, n_pde_aux, n_bc_aux)
                if sampler.fixed_batch is not None
                else sample_batch(n_pde_aux, n_bc_aux, device, dtype)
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
                    residual_partition_sizes(aux_batch) if args.partition_residuals else None
                ),
            )
        elif args.optimizer == "engdw":
            loss = opt.step(main_batch)
        elif quasi_newton:
            loss = pinn.refinement_step(opt, model, main_batch, residual_fn)
        else:
            opt.zero_grad()
            residual = residual_fn(model, main_batch)
            loss = residual.square().sum() / residual.shape[0]
            loss.backward()
            opt.step()

        if diag is not None and args.optimizer == "gnome" and (step + 1) % args.diagnostics_every == 0:
            for record in opt.get_diagnostics(params=diag.params):
                diag(record)
        applied_lr = current_lr(opt)
        if scheduler is not None:
            scheduler.step()
        loss_val = float(loss.detach().item()) if torch.is_tensor(loss) else float(loss)
        if diverged(loss_val):
            if diag is not None:
                diag.close()
            run.finish(completed=False, diverged=True, diverged_step=step)
            print(f"[{EXPERIMENT}] diverged at step {step} — stopping.", flush=True)
            raise SystemExit(DIVERGED_EXIT)
        run.log_train(step, loss=loss_val, lr=applied_lr, **pinn.phase_metrics(args, step))
        window.append(loss_val)

        logged = (
            step + 1 == args.steps
            or (hybrid and step + 1 == args.soap_steps)
            or (args.log_every and (step + 1) % args.log_every == 0)
        )
        if logged:
            terms = term_losses(model, sample_batch(args.n_pde, args.n_bc, device, dtype), args.re, args.lid_c0)
            scores = eval_rel_l2(model, reference)
            last_avg = sum(window) / len(window)
            last_terms = terms
            last_rel = scores["rel_l2"]
            best_avg = min(best_avg, last_avg)
            best_rel = min(best_rel, last_rel)
            run.log_val(step + 1, loss=last_avg, lr=current_lr(opt), **terms, **scores)
            if not args.quiet:
                ms_per = (time.perf_counter() - t_start) / (step + 1) * 1000
                print(
                    f"  step {step + 1:6d}/{args.steps}  avg_train={last_avg:.4e}  "
                    f"cont={terms['continuity']:.3e}  mx={terms['momentum_x']:.3e}  "
                    f"my={terms['momentum_y']:.3e}  bc_u={terms['bc_u']:.3e}  "
                    f"rel_l2={last_rel:.3e}  {ms_per:.1f} ms/step",
                    flush=True,
                )
            window.clear()

    if diag is not None:
        diag.close()
    path = run.finish(
        completed=True,
        final_avg_train=last_avg, best_avg_train=best_avg,
        final_rel_l2=last_rel, best_rel_l2=best_rel,
        **{f"final_{name}": last_terms[name] for name in BLOCK_NAMES},
    )
    print(f"[{EXPERIMENT}] saved → {path}")
    print(f"  final avg_train={last_avg:.4e}  best={best_avg:.4e}")
    print(f"  final rel_l2={last_rel:.3e}  best rel_l2={best_rel:.3e}")
    return path


def main():
    train(parse_args())


if __name__ == "__main__":
    main()
