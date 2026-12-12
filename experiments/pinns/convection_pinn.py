"""1D convection PINN: AdamW vs SOAP vs Gnome vs ENGD-W — the canonical PINN failure.

PDE:  u_t + β·u_x = 0,    x ∈ [0, 2π],  t ∈ [0, 1]
IC:   u(0, x) = sin(x)
BC:   u(t, 0) = u(t, 2π)    (periodic)

Exact solution ``u(t, x) = sin(x - βt)`` — pure translation at speed β, no
diffusion, no shock, no stiffness in the usual sense. A first-order linear PDE
in one space dimension: the cheapest problem in this suite by a wide margin,
one first derivative in each of t and x per collocation point.

**Why it is here.** Krishnapriyan et al. (2021) made this the canonical PINN
failure mode: the PDE is trivial, but past ``β ≈ 20`` a standard tanh MLP
trained with Adam does not solve it at all — it converges happily to a wrong
answer. The failure is in the optimization, not the approximation: a network
of this size *can* represent ``sin(x - βt)`` to several digits, and the loss
landscape simply stops being navigable by first-order methods as β grows.
That makes it the sharpest possible test of an optimizer claim. Every other
benchmark here asks "how many digits"; this one asks "does it work at all",
and the standard recipe visibly answers no.

Published relative L2 for β = 30-40 (Rathore et al. 2024, *Challenges in
Training PINNs: A Loss Landscape Perspective*):

    Adam            5.96e-2
    L-BFGS          8.26e-3
    Adam + L-BFGS   4.19e-3
    NNCG            1.94e-3

**Do not quote our numbers against that table without matching the setup
first.** This file implements the standard Krishnapriyan problem — domain, IC,
periodic BC and analytic solution are all fixed by the paper — but the
architecture, collocation sampling and step budget follow *this repo's*
conventions (random uniform sampling, the shared ``MLP``/``ModifiedMLP``
trunks) rather than being copied from Rathore. Those choices move the number.
The table is here as an order-of-magnitude sanity anchor: "first-order methods
land around 1e-2, second-order methods around 1e-3". A run that reports 1e-1 is
failing the way the paper describes; a run that reports 1e-4 has beaten
everything in the table and deserves a hard look for a bug before it is
believed. See ``--beta`` for the one knob that matters most.

Two or three residual blocks depending on ``embedding``: PDE (collocation),
IC, and — unless the periodic embedding makes it exact — the periodic BC.
Stacked through ``gnome.stack_residuals`` so the multi-block MSE rides
Gnome's single-MSE surrogate as the per-block independent Rademacher GGN
estimator.

ENGD-W uses the shared dense Woodbury solver, float64 on CPU/CUDA, and
no weight decay or learning-rate schedule. Its residuals are normalized by
sqrt(block size), preserving the sum of block MSEs. Use small sample counts:
the dense sample Gram has n_pde + n_ic (+ n_bc) rows. ``--engdw-chunk`` limits
Jacobian differentiation workspace, not the full Jacobian or Gram storage.
Set ``fixed_dataset=True`` in the config to reuse training points with any
optimizer. Gnome draws fresh auxiliary subsets; validation samples fresh points.
``engdw_fixed`` remains an ENGD-W-only compatibility alias.
Set ``fix_after=N`` to resample for N steps, then reuse PDE/IC/BC points.
``None`` preserves default sampling; ``fixed_dataset=True`` overrides the delay.
SS-Broyden hybrids freeze no later than their optimizer handoff.

Usage:

    # Edit experiments/configs/pinns/convection_pinn.py: optimizer='gnome', beta=40.0
    uv run -m experiments.pinns.convection_pinn
    # Edit experiments/configs/pinns/convection_pinn.py: optimizer='adamw', beta=40.0
    uv run -m experiments.pinns.convection_pinn
    # Edit experiments/configs/pinns/convection_pinn.py: optimizer='engdw', beta=40.0, n_pde=128, n_ic=32, n_bc=32, steps=1000
    # In CONFIG["optimizers"]['engdw']: engdw_line_search=True
    uv run -m experiments.pinns.convection_pinn
    # Edit experiments/configs/pinns/convection_pinn.py: optimizer='gnome', beta=40.0, embedding='periodic', arch='modified'
    uv run -m experiments.pinns.convection_pinn
    # Edit experiments/configs/pinns/convection_pinn.py: optimizer='gnome', arch='fused-modified', fuse_every=2, depth=6
    uv run -m experiments.pinns.convection_pinn
"""

from __future__ import annotations

import argparse
import math
import os
import time

import torch
import torch.autograd as autograd
import torch.nn as nn
from torch.func import functional_call, jacrev, vmap

from experiments.baselines.ssbroyden import (
    build_soap_phase, build_ssbroyden_phase,
    validate_ssbroyden, warm_start_steps,
)
from experiments.common.sampling import sample_aux_from_batch
from gnome import Gnome, JsonlDiagnostics, stack_residuals
from experiments.baselines import ENGDW, SOAP
from experiments.common import (
    DIVERGED_EXIT,
    ConcatEmbedding,
    FusedMLP,
    FusedModifiedMLP,
    MLP,
    ModifiedMLP,
    diverged,
    RunLogger,
    cosine_scheduler,
    current_lr,
    pick_device,
    PeriodicEmbedding,
)


from experiments.common import pinn_options as pinn

EXPERIMENT = "convection_pinn"

T_MIN, T_MAX = 0.0, 1.0
X_MIN, X_MAX = 0.0, 2.0 * math.pi


# ========================= Models =========================


def build_embedding(name: str, embed_dim: int = 32, embed_scale: float = 1.0) -> nn.Module:
    return pinn.build_embedding(name, 2, spatial_dims=(1,), length=X_MAX - X_MIN,
                                periodic=True, embed_dim=embed_dim, embed_scale=embed_scale)


def build_model(arch: str, embed: nn.Module, hidden: int, depth: int,
                fuse_every: int = 0, init_bound: float = 1.0) -> nn.Module:
    """``(t, x) → u``. The input embedding is whatever ``embedding`` selects.

    ``fused`` and ``fused-modified`` are the same function classes as ``mlp``
    and ``modified`` respectively — they differ only in how the weights are
    grouped into parameter tensors, which is what Gnome preconditions over.
    ``--fuse-every 1`` is the control for both.
    """
    if arch == "mlp":
        return MLP(embed, hidden=hidden, depth=depth, init_bound=init_bound)
    if arch == "modified":
        return ModifiedMLP(embed, hidden=hidden, depth=depth, init_bound=init_bound)
    if arch == "fused":
        return FusedMLP(embed, hidden=hidden, depth=depth,
                        fuse_every=fuse_every, init_bound=init_bound)
    if arch == "fused-modified":
        return FusedModifiedMLP(embed, hidden=hidden, depth=depth,
                                fuse_every=fuse_every, init_bound=init_bound)
    raise ValueError(f"unknown arch: {arch}")


# ========================= Residuals =========================

def pde_residual(
    model: nn.Module, t: torch.Tensor, x: torch.Tensor, beta: float
) -> torch.Tensor:
    """Convection residual ``u_t + β·u_x`` at (t, x).

    First order in both variables, so one backward pass each — no
    ``u_xx``, which is why this benchmark is so much cheaper per step than
    the diffusion problems in this suite.
    """
    t = t.clone().requires_grad_(True)
    x = x.clone().requires_grad_(True)
    u = model(t, x)
    u_t = autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
    u_x = autograd.grad(u, x, torch.ones_like(u), create_graph=True)[0]
    return u_t + beta * u_x


def ic_residual(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """IC residual: ``u(0, x) - sin(x)``."""
    t0 = torch.zeros_like(x)
    return model(t0, x) - torch.sin(x)


def bc_residual(model: nn.Module, t: torch.Tensor) -> torch.Tensor:
    """Periodic BC residual ``u(t, 0) - u(t, 2π)``.

    C⁰ only: the PDE is first order, so matching ``u`` across the endpoints
    is the whole boundary condition — unlike the second-order problems here,
    which also need ``u_x`` to match. Only used with ``embedding none``; the
    periodic embedding makes this identically zero.
    """
    x_l = torch.full_like(t, X_MIN)
    x_r = torch.full_like(t, X_MAX)
    return model(t, x_l) - model(t, x_r)


# ========================= Sampling =========================

def sample_batch(
    n_pde: int, n_ic: int, n_bc: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent uniform draws for collocation / IC / BC point sets."""
    t_pde = torch.rand(n_pde, 1, device=device) * (T_MAX - T_MIN) + T_MIN
    x_pde = torch.rand(n_pde, 1, device=device) * (X_MAX - X_MIN) + X_MIN
    x_ic = torch.rand(n_ic, 1, device=device) * (X_MAX - X_MIN) + X_MIN
    t_bc = torch.rand(n_bc, 1, device=device) * (T_MAX - T_MIN) + T_MIN
    return t_pde, x_pde, x_ic, t_bc


def residual_partition_sizes(batch, use_bc: bool = True) -> list[int]:
    """Element counts of the PDE, IC, and optional BC residual blocks."""
    t_pde, _x_pde, x_ic, t_bc = batch
    sizes = [t_pde.numel(), x_ic.numel()]
    if use_bc:
        sizes.append(t_bc.numel())
    return sizes


def stacked_residuals(
    model: nn.Module, batch, beta: float, use_bc: bool = True,
    weights=(1.0, 1.0, 1.0),
) -> torch.Tensor:
    """Stack PDE, IC, and optional periodic-BC blocks with loss weights."""
    t_pde, x_pde, x_ic, t_bc = batch
    blocks = [
        pde_residual(model, t_pde, x_pde, beta),
        ic_residual(model, x_ic),
    ]
    if use_bc:
        blocks.append(bc_residual(model, t_bc))
    return stack_residuals(blocks, weights=weights[:len(blocks)])


def term_losses(model: nn.Module, batch, beta: float) -> dict[str, float]:
    """Per-block MSE for diagnostic logging.

    ``bc`` is always reported, even under ``embedding periodic`` where it is
    not part of the loss — there it is the check that the embedding is doing
    its job, and should sit at float32 round-off.
    """
    t_pde, x_pde, x_ic, t_bc = batch
    return {
        "pde": pde_residual(model, t_pde, x_pde, beta).pow(2).mean().item(),
        "ic": ic_residual(model, x_ic).pow(2).mean().item(),
        "bc": bc_residual(model, t_bc).pow(2).mean().item(),
    }


# ========================= Reference solution + eval =========================

def convection_reference(
    beta: float, nt: int = 101, nx: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Analytic reference ``u(t, x) = sin(x - βt)`` on a uniform grid.

    No solver and no cached data file — the method of characteristics gives
    the solution in closed form, which is part of why this problem isolates
    the optimizer so cleanly. The x grid excludes the duplicate right
    endpoint (``2π ≡ 0``) so periodic points are not double-counted.
    """
    t = torch.linspace(T_MIN, T_MAX, nt)
    x = torch.linspace(X_MIN, X_MAX, nx + 1)[:-1]
    tt, xx = torch.meshgrid(t, x, indexing="ij")
    u = torch.sin(xx - beta * tt)
    return t, x, u


def eval_rel_l2(
    model: nn.Module,
    t_ref: torch.Tensor, x_ref: torch.Tensor, u_ref: torch.Tensor,
    device: torch.device, batch_size: int = 8192,
) -> float:
    """Relative L2 against the analytic reference on its grid."""
    nt, nx = u_ref.shape
    tt, xx = torch.meshgrid(t_ref, x_ref, indexing="ij")
    t_flat = tt.reshape(-1, 1).to(device)
    x_flat = xx.reshape(-1, 1).to(device)
    was_training = model.training
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, t_flat.shape[0], batch_size):
            preds.append(
                model(t_flat[i:i + batch_size], x_flat[i:i + batch_size]).cpu()
            )
    if was_training:
        model.train()
    u_pred = torch.cat(preds).reshape(nt, nx)
    num = (u_pred - u_ref).pow(2).sum().sqrt()
    den = u_ref.pow(2).sum().sqrt()
    return float(num / den)


# ========================= Optimizer factory =========================

def make_engdw_functions(
    model: nn.Module, beta: float, use_bc: bool = True, chunk_size: int | None = 32,
    weights=(1.0, 1.0, 1.0),
):
    """Return the normalized ENGD-W residual and its per-sample Jacobian.

    Its squared norm equals ``stacked_residuals(...).square().mean()``.
    ENGD-W uses half this value as its energy; damping therefore belongs to
    J.T @ J for this normalization, independently of total batch size.

    torch.func input differentiation allows jacrev to differentiate through
    both u_t and u_x in the convection residual u_t + beta * u_x.
    """
    def u_single(params, tx):
        return functional_call(
            model, params, (tx[0:1].reshape(1, 1), tx[1:2].reshape(1, 1))
        ).squeeze()

    du = jacrev(u_single, argnums=1)

    def pde_single(params, tx):
        derivatives = du(params, tx)
        return derivatives[0] + beta * derivatives[1]

    def ic_single(params, x):
        tx = torch.cat((torch.zeros_like(x), x))
        return u_single(params, tx) - torch.sin(x).squeeze()

    def bc_single(params, t):
        left = torch.cat((t, torch.full_like(t, X_MIN)))
        right = torch.cat((t, torch.full_like(t, X_MAX)))
        return u_single(params, left) - u_single(params, right)

    def residual(params, batch):
        t_pde, x_pde, x_ic, t_bc = batch
        r_pde = vmap(pde_single, in_dims=(None, 0))(
            params, torch.cat((t_pde, x_pde), dim=1)
        )
        u_ic = functional_call(model, params, (torch.zeros_like(x_ic), x_ic))
        blocks = [r_pde, (u_ic - torch.sin(x_ic)).reshape(-1)]
        if use_bc:
            u_l = functional_call(model, params, (t_bc, torch.full_like(t_bc, X_MIN)))
            u_r = functional_call(model, params, (t_bc, torch.full_like(t_bc, X_MAX)))
            blocks.append((u_l - u_r).reshape(-1))
        return torch.cat([r * math.sqrt(w / r.numel()) for r, w in zip(blocks, weights)]).unsqueeze(1)

    def jacobian(params, batch):
        t_pde, x_pde, x_ic, t_bc = batch
        blocks = [(pde_single, torch.cat((t_pde, x_pde), dim=1)),
                  (ic_single, x_ic)]
        if use_bc:
            blocks.append((bc_single, t_bc))
        # Samples are independent. vmap(jacrev(one residual)) computes only
        # the necessary N parameter gradients, rather than differentiating
        # a batched forward N times with mostly-zero cotangents.
        jacobians = []
        for (fn, points), weight in zip(blocks, weights):
            block = vmap(jacrev(fn), in_dims=(None, 0), chunk_size=chunk_size)(
                params, points
            )
            jacobians.append({k: v * math.sqrt(weight / len(points)) for k, v in block.items()})
        return {k: torch.cat([block[k] for block in jacobians]) for k in params}

    return residual, jacobian


def build_optimizer(
    name: str, params, lr: float, weight_decay: float,
    warmup: int, total_steps: int, cosine_decay: float, eps: float = 1e-6,
    beta1: float = 0.9, beta2: float = 0.99,
    trust_region: float = 1.0,
    basis_transport: str = "overlap",
):
    """Construct the optimizer and its LR schedule.

    Returns ``(optimizer, config, scheduler)``. Every optimizer gets the same
    linear-warmup + cosine-decay schedule; ``cosine_decay`` is the final-lr
    fraction (0.0 -> decay to zero, 1.0 -> warmup then constant).
    """
    if name == "gnome":
        cfg = dict(
            lr=lr, weight_decay=weight_decay,
            betas=(beta1, beta2), shampoo_beta=beta2, eps=eps,
            precondition_frequency=10,
            basis_transport=basis_transport,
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
        cfg = dict(
            lr=lr, weight_decay=weight_decay,
            betas=(0.9, 0.999), eps=1e-8,
        )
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
    p = ConfigParser(__file__)
    args = p.parse_args(argv)
    if any(w < 0 for w in args.weights):
        p.error("weights must be non-negative")
    if min(args.n_pde, args.n_ic, args.n_bc, args.steps) < 1:
        p.error("sample counts and steps must be positive")
    if args.fix_after is not None and not 0 <= args.fix_after < args.steps:
        p.error("fix_after must satisfy 0 <= fix_after < steps, or be None")
    if (args.optimizer == "gnome" and (args.fixed_dataset or args.fix_after is not None)
            and not 0 < args.aux_frac <= 1):
        p.error("fixed_dataset or fix_after requires aux_frac in (0,1] for Gnome")
    if args.optimizer == "soap+ssbroyden":
        try:
            validate_ssbroyden(args)
        except ValueError as error:
            p.error(str(error))
    return args


@pinn.preserve_default_dtype
def train(args: argparse.Namespace) -> str:
    hybrid = args.optimizer == "soap+ssbroyden"
    warm_start = args.optimizer.split("+")[0]
    is_gnome = warm_start == "gnome"
    phase_steps = warm_start_steps(args) if hybrid else args.steps
    if hybrid:
        validate_ssbroyden(args)
    if args.engdw_fixed and args.optimizer != "engdw":
        raise SystemExit("--engdw-fixed requires --optimizer engdw")
    fixed_dataset = args.fixed_dataset or args.engdw_fixed
    fixed_from_step = 0 if fixed_dataset else args.fix_after
    if hybrid:
        # Quasi-Newton curvature pairs require the same objective across steps.
        fixed_from_step = (phase_steps if fixed_from_step is None
                           else min(fixed_from_step, phase_steps))
    sampling = ("fixed" if fixed_from_step == 0 else
                "resample_then_fixed" if args.fix_after is not None else
                f"resample_{warm_start}_then_fixed" if hybrid else "resample_each_step")
    if args.optimizer == "engdw":
        if not math.isfinite(args.engdw_momentum) or not 0 <= args.engdw_momentum < 1:
            raise SystemExit("--engdw-momentum must be finite and in [0, 1)")
        if not math.isfinite(args.engdw_damping) or args.engdw_damping <= 0:
            raise SystemExit("--engdw-damping must be finite and positive")
        if args.engdw_chunk < 1:
            raise SystemExit("--engdw-chunk must be positive")
        if not math.isfinite(args.lr) or args.lr < 0:
            raise SystemExit("--lr must be finite and non-negative")
        if min(args.n_pde, args.n_ic, args.n_bc, args.steps) < 1:
            raise SystemExit("sample counts and --steps must be positive")
        if args.diagnostics_every > 0:
            raise SystemExit("--diagnostics-every is Gnome-only")

    # float64 must come before any tensor/model construction so params,
    # samples and the reference grid are all double. Explicit --float64
    # retains the CPU behavior; ENGD-W also allows CUDA, falling back from MPS.
    if args.float64 and not hybrid:
        torch.set_default_dtype(torch.float64)
        device = torch.device("cpu")
    elif args.optimizer == "engdw" or hybrid:
        torch.set_default_dtype(torch.float64)
        device = pick_device()
        if device.type == "mps":
            device = torch.device("cpu")
    else:
        device = pick_device()
    torch.manual_seed(args.seed)

    use_bc = args.embedding not in ("periodic", "fourier")
    model = build_model(
        args.arch, build_embedding(args.embedding, args.embed_dim, args.embed_scale),
        args.hidden, args.depth, args.fuse_every,
        init_bound=args.init_bound,
    ).to(device)
    if args.optimizer == "engdw":
        residual_fn, jacobian_fn = make_engdw_functions(
            model, args.beta, use_bc, chunk_size=args.engdw_chunk, weights=args.weights,
        )
        opt = ENGDW(
            model, residual_fn, jacobian_fn=jacobian_fn,
            lr=args.lr, damping=args.engdw_damping,
            momentum=args.engdw_momentum,
            line_search=args.engdw_line_search, chunk_size=args.engdw_chunk,
        )
        opt_cfg = dict(
            lr=args.lr, damping=args.engdw_damping,
            momentum=args.engdw_momentum,
            line_search=args.engdw_line_search,
            ls_grid=opt.ls_grid if args.engdw_line_search else None,
            chunk_size=args.engdw_chunk, weight_decay=0.0, schedule="none",
            jacobian="vmap(jacrev(single_residual))",
            energy="0.5 * sum(block MSEs)", residual_scaling="1/sqrt(N_block)",
        )
        scheduler = None
    elif hybrid:
        opt, opt_cfg, scheduler = build_soap_phase(model, args)
    else:
        opt, opt_cfg, scheduler = build_optimizer(
            args.optimizer, model.parameters(), args.lr, args.weight_decay,
            warmup=args.warmup_steps, total_steps=args.steps,
            cosine_decay=args.cosine_decay, eps=args.eps,
            beta1=args.beta1, beta2=args.beta2,
            trust_region=args.trust_region,
            basis_transport=args.basis_transport,
        )

    n_pde_aux = max(1, int(args.n_pde * args.aux_frac))
    n_ic_aux = max(1, int(args.n_ic * args.aux_frac))
    n_bc_aux = max(1, int(args.n_bc * args.aux_frac))
    n_params = sum(p.numel() for p in model.parameters())

    hyperparameters = {
        **pinn.metadata(args),
        "optimizer": args.optimizer,
        "partition_residuals": is_gnome and args.partition_residuals,
        "basis_transport": args.basis_transport if is_gnome else None,
        "steps": args.steps,
        "beta": args.beta,
        "arch": args.arch,
        "init_bound": args.init_bound,
        "fuse_every": getattr(model, "chunks", None),
        "embed": args.embedding,
        "blocks": ["pde", "ic", "bc"] if use_bc else ["pde", "ic"],
        "weights": list(args.weights),
        "hidden": args.hidden,
        "depth": args.depth,
        "n_params": n_params,
        "n_tensors": sum(1 for _ in model.parameters()),
        "n_pde": args.n_pde,
        "n_ic": args.n_ic,
        "n_bc": args.n_bc,
        "fixed_dataset": fixed_dataset,
        "fix_after": args.fix_after,
        "fixed_from_step": fixed_from_step,
        "sampling": sampling,
        "aux_sampling": (
            "subsample_fixed_main_each_step" if fixed_from_step == 0 else
            "resample_then_subsample_fixed_main"
            if fixed_from_step is not None and fixed_from_step < phase_steps
            else "resample_each_step"
        ) if is_gnome else None,
        "diagnostics_every": args.diagnostics_every,
        "device": str(device),
        "dtype": str(torch.get_default_dtype()),
        **{f"opt.{k}": v for k, v in opt_cfg.items()},
    }
    run = RunLogger(
        experiment=EXPERIMENT,
        optimizer=args.optimizer,
        seed=args.seed,
        hyperparameters=hyperparameters,
        runs_dir=args.runs_dir,
    )

    diag = None
    if args.diagnostics_every > 0:
        if not is_gnome:
            raise SystemExit(
                f"--diagnostics-every is Gnome-only; --optimizer "
                f"{args.optimizer} exposes no diagnostics hook."
            )
        diag_params = (
            None if not args.diagnostics_params
            else [int(s) for s in args.diagnostics_params.split(",")]
        )
        diag_path = os.path.join(
            os.path.dirname(run.path) or ".", f"{run.run_id}.diag.jsonl"
        )
        diag = JsonlDiagnostics(diag_path, params=diag_params)

    if not args.quiet:
        blocks = "pde+ic+bc" if use_bc else "pde+ic (exact periodic BC)"
        print(
            f"[{EXPERIMENT}] {args.optimizer} | beta={args.beta:g} | "
            f"arch={args.arch} {args.depth}x{args.hidden} | "
            f"embed={args.embedding} | params={n_params:,} | device={device} | "
            f"dtype={torch.get_default_dtype()}\n"
            f"  blocks={blocks} | N_pde={args.n_pde} | steps={args.steps} | "
            f"sampling={hyperparameters['sampling']}",
            flush=True,
        )
    t_ref, x_ref, u_ref = convection_reference(args.beta)

    t_start = time.perf_counter()
    window: list[float] = []
    last_avg = last_rel_l2 = float("nan")
    best_avg = best_rel_l2 = float("inf")

    fixed_batch = None
    for step in range(args.steps):
        quasi_newton = hybrid and step >= phase_steps
        if hybrid and step == phase_steps:
            opt = build_ssbroyden_phase(model, args)
            scheduler = None
            if not args.quiet:
                print(f"[{EXPERIMENT}] switching to SS-Broyden at step {step}", flush=True)
        if fixed_batch is None:
            main_batch = sample_batch(args.n_pde, args.n_ic, args.n_bc, device)
            if fixed_from_step is not None and step >= fixed_from_step:
                fixed_batch = main_batch
                run.log("sampling", step=step, sampling="fixed")
                if not args.quiet and step > 0:
                    print(f"[{EXPERIMENT}] freezing training points after {step} steps", flush=True)
        else:
            main_batch = fixed_batch
        if is_gnome and not quasi_newton:
            aux_batch = (sample_aux_from_batch(main_batch, n_pde_aux, n_ic_aux, n_bc_aux)
                         if fixed_batch is not None else sample_batch(n_pde_aux, n_ic_aux, n_bc_aux, device))

            def main_closure():
                r = stacked_residuals(model, main_batch, args.beta, use_bc, args.weights)
                return r, torch.zeros_like(r)

            def aux_closure():
                r = stacked_residuals(model, aux_batch, args.beta, use_bc, args.weights)
                return r, torch.zeros_like(r)

            loss = opt.step(
                main_closure, aux_closure,
                surrogate_partition_sizes=(
                    residual_partition_sizes(aux_batch, use_bc) if args.partition_residuals else None
                ),
            )
        elif args.optimizer == "engdw":
            loss = opt.step(main_batch)
        elif quasi_newton:
            def closure():
                opt.zero_grad()
                r = stacked_residuals(model, main_batch, args.beta, use_bc, args.weights)
                value = r.square().mean()
                value.backward()
                return value

            loss = opt.step(closure)
        else:
            opt.zero_grad()
            r = stacked_residuals(model, main_batch, args.beta, use_bc, args.weights)
            loss = (r ** 2).sum() / r.shape[0]
            loss.backward()
            opt.step()

        if (diag is not None and is_gnome and not quasi_newton
                and (step + 1) % args.diagnostics_every == 0):
            for record in opt.get_diagnostics(params=diag.params):
                diag(record)

        if scheduler is not None:
            scheduler.step()

        loss_val = float(loss.detach().item()) if torch.is_tensor(loss) else float(loss)
        if diverged(loss_val):
            run.finish(completed=False, diverged=True, diverged_step=step)
            if diag is not None:
                diag.close()
            print(f"[{EXPERIMENT}] diverged at step {step} — stopping.",
                  flush=True)
            raise SystemExit(DIVERGED_EXIT)
        run.log_train(step, loss=loss_val, **(
            {"phase": "ssbroyden" if quasi_newton else warm_start} if hybrid else {}
        ))
        window.append(loss_val)

        should_log = args.log_every and (step + 1) % args.log_every == 0
        at_handoff = hybrid and step + 1 == phase_steps
        if should_log or step + 1 == args.steps or at_handoff:
            tl = term_losses(
                model,
                sample_batch(args.n_pde, args.n_ic, args.n_bc, device),
                args.beta,
            )
            rl2 = eval_rel_l2(model, t_ref, x_ref, u_ref, device)
            last_avg = sum(window) / len(window)
            last_rel_l2 = rl2
            best_avg = min(best_avg, last_avg)
            best_rel_l2 = min(best_rel_l2, rl2)
            run.log_val(step + 1, loss=last_avg, lr=current_lr(opt),
                        pde=tl["pde"], ic=tl["ic"], bc=tl["bc"], rel_l2=rl2)
            if not args.quiet:
                ms_per = (time.perf_counter() - t_start) / (step + 1) * 1000
                print(
                    f"  step {step + 1:6d}/{args.steps}  "
                    f"avg_train={last_avg:.4e}  "
                    f"pde={tl['pde']:.3e}  ic={tl['ic']:.3e}  "
                    f"bc={tl['bc']:.3e}  "
                    f"rel_l2={rl2:.3e}  {ms_per:.1f} ms/step",
                    flush=True,
                )
            window.clear()

    path = run.finish(
        completed=True,
        final_avg_train=last_avg, best_avg_train=best_avg,
        final_rel_l2=last_rel_l2, best_rel_l2=best_rel_l2,
    )
    if diag is not None:
        diag.close()
        print(f"[{EXPERIMENT}] diagnostics → {diag.path}")
    print(f"[{EXPERIMENT}] saved → {path}")
    print(f"  final avg_train={last_avg:.4e}  best={best_avg:.4e}")
    print(f"  final rel_l2={last_rel_l2:.3e}  best rel_l2={best_rel_l2:.3e}")
    return path


def main():
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
