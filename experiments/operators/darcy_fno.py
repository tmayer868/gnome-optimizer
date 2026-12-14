"""Supervised FNO and D-SENO benchmarks on the original Darcy .mat splits."""

from __future__ import annotations

import math
import time

import torch
from torch import nn
from torch.nn import functional as F

from experiments.baselines.soap import SOAP
from experiments.baselines.ssbroyden import build_ssbroyden_phase, ssbroyden_class
from experiments.common.config import ConfigParser
from experiments.common.schedule import cosine_scheduler
from experiments.common.run_log import RunLogger
from gnome import Gnome
from gnome.losses import relative_l2_loss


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


class DilatedSEBlock(nn.Module):
    """D-SENO residual block with a full-width squeeze-excitation gate."""

    def __init__(self, width, dilation):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(width, width, 3, dilation=dilation, padding=dilation),
            nn.GELU(),
            nn.Conv2d(width, width, 5, dilation=dilation, padding=2 * dilation, bias=False),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(width, width, 1), nn.GELU(),
            nn.Conv2d(width, width, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        features = self.spatial(x)
        weights = self.gate(features.mean(dim=(-2, -1), keepdim=True))
        return F.gelu(x + features * weights)


class DarcyDSENO(nn.Module):
    """Chauhan et al., D-SENO (TMLR 2026), Darcy architecture."""

    def __init__(self, width, dilations):
        super().__init__()
        self.stem = nn.Conv2d(3, width, 1)
        self.blocks = nn.Sequential(*(DilatedSEBlock(width, d) for d in dilations))
        self.head = nn.Sequential(nn.Conv2d(width, 128, 1), nn.GELU(), nn.Conv2d(128, 1, 1))

    def forward(self, coeff):
        h, w = coeff.shape[-2:]
        # The reference uses meshgrid's xy convention (column before row).
        x = torch.linspace(0, 1, w, device=coeff.device, dtype=coeff.dtype)
        y = torch.linspace(0, 1, h, device=coeff.device, dtype=coeff.dtype)
        inputs = torch.stack((coeff, x.expand_as(coeff), y[:, None].expand_as(coeff)), dim=1)
        return self.head(self.blocks(self.stem(inputs))).squeeze(1)


class NormalizedDarcy(nn.Module):
    """Use training-only spatial statistics and expose predictions in pressure units."""

    def __init__(self, model, train):
        super().__init__()
        self.model = model
        for name, field in zip(("coeff", "pressure"), train):
            self.register_buffer(f"{name}_mean", field.mean(dim=0))
            self.register_buffer(f"{name}_scale", field.std(dim=0) + 1e-5)

    def forward(self, coeff):
        standardized = (coeff - self.coeff_mean) / self.coeff_scale
        return self.model(standardized) * self.pressure_scale + self.pressure_mean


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


@torch.no_grad()
def evaluate(model, data, batch_size, *, loss=None, relative_l2_smoothing=1e-4):
    """Evaluate a split, optionally including the configured training objective."""
    relative = 0.0
    squared = 0.0
    loss_sum = 0.0
    for coeff, target in zip(*(field.split(batch_size) for field in data)):
        pred = model(coeff)
        error = (pred - target).flatten(1)
        target_norm = target.flatten(1).norm(dim=1).clamp_min(torch.finfo(target.dtype).tiny)
        relative += (error.norm(dim=1) / target_norm).sum().item()
        squared += error.square().sum().item()
        if loss is not None:
            # Weight the last, possibly shorter batch by its example count.
            loss_sum += training_loss(pred, target, loss, relative_l2_smoothing).item() * len(target)
    metrics = {"rel_l2": relative / len(data[0]), "mse": squared / data[1].numel()}
    if loss is not None:
        metrics["loss"] = loss_sum / len(data[0])
    return metrics


def training_loss(pred, target, loss="mse", relative_l2_smoothing=1e-4):
    if loss == "mse":
        return F.mse_loss(pred, target)
    if loss == "relative_l2":
        return relative_l2_loss(pred, target, smoothing=relative_l2_smoothing)
    raise ValueError(f"Unsupported loss: {loss}")


def refinement_step(opt, model, data, batch_size, loss="mse", relative_l2_smoothing=1e-4):
    """Recompute the same full training objective on every line-search trial."""
    evaluations = 0

    @torch.enable_grad()
    def closure():
        nonlocal evaluations
        evaluations += 1
        opt.zero_grad()
        total = data[1].new_zeros(())
        for coeff, target in zip(*(field.split(batch_size) for field in data)):
            batch_loss = training_loss(model(coeff), target, loss, relative_l2_smoothing)
            # Weight the final, possibly shorter microbatch by its sample count.
            weighted_loss = batch_loss * (len(target) / len(data[1]))
            weighted_loss.backward()
            total += weighted_loss.detach()
        return total

    loss = opt.step(closure)
    return loss, evaluations


def parse_args(argv=None):
    p = ConfigParser(__file__)
    args = p.parse_args(argv)
    dimensions = ("width", "modes", "layers") if args.arch == "fno" else ("dseno_width",)
    for name in ("n_train", "n_test", "stride", "steps", "batch_size", "aux_size",
                 "ssbroyden_max_params", *dimensions):
        if getattr(args, name) < 1:
            p.error(f"{name} must be positive")
    if args.arch == "dseno" and min(args.dseno_dilations) < 1:
        p.error("dseno_dilations must be positive")
    if args.normalize is None:
        args.normalize = args.arch == "dseno"
    if args.normalize and args.n_train < 2:
        p.error("normalization requires at least two training examples")
    if args.lr <= 0:
        p.error("lr must be positive")
    if args.relative_l2_smoothing <= 0:
        p.error("relative_l2_smoothing must be positive")
    if args.log_every < 0:
        p.error("log_every must be nonnegative")
    if args.warmup_steps < 0:
        p.error("warmup_steps must be nonnegative")
    if not 0 <= args.cosine_decay <= 1:
        p.error("cosine_decay must be in [0, 1]")
    if args.optimizer != "adamw" and any(not 0 <= b < 1 for b in (args.beta1, args.beta2)):
        p.error("beta1 and beta2 must be in [0, 1)")
    if args.optimizer == "gnome" and args.eps <= 0:
        p.error("eps must be positive")
    if args.weight_decay < 0:
        p.error("weight_decay must be nonnegative")
    if args.train_mat.resolve() == args.test_mat.resolve():
        p.error("use separate training and test split files")
    hybrid = args.optimizer == "soap+ssbroyden"
    if hybrid:
        if not 0 <= args.soap_steps < args.steps:
            p.error("soap+ssbroyden requires 0 <= soap_steps < steps")
        if args.ssbroyden_lr <= 0 or args.ssbroyden_tolerance_grad <= 0:
            p.error("ssbroyden_lr and ssbroyden_tolerance_grad must be positive")
    required = args.batch_size + (args.aux_size if args.optimizer == "gnome" else 0)
    if required > args.n_train:
        p.error("the main batch and any disjoint Gnome auxiliary batch must fit in the training split")
    return args


def build_optimizer(model, args):
    cfg = dict(lr=args.lr, weight_decay=args.weight_decay)
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), **cfg)
    else:
        cfg.update(betas=(args.beta1, args.beta2), shampoo_beta=args.beta2,
                   precondition_frequency=10, precondition_1d=True)
        if args.optimizer == "gnome":
            cfg.update(eps=args.eps, trust_radius=args.trust_region if args.trust_region > 0 else None,
                       basis_transport=args.basis_transport, loss=args.loss,
                       relative_l2_smoothing=args.relative_l2_smoothing, norm_free=False)
            optimizer = Gnome(model.parameters(), **cfg)
        else:
            optimizer = SOAP(model.parameters(), eps=1e-8, **cfg)
    total = args.soap_steps if args.optimizer == "soap+ssbroyden" else args.steps
    scheduler = cosine_scheduler(optimizer, args.warmup_steps, max(1, total), args.cosine_decay)
    return optimizer, scheduler


def resolve_device(name, dtype):
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif dtype == torch.float32 and torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    if name == "mps" and dtype == torch.float64:
        print("MPS does not support float64; using CPU.", flush=True)
        name = "cpu"
    return torch.device(name)


def run(args):
    torch.manual_seed(args.seed)
    sampler = torch.Generator().manual_seed(args.seed)
    hybrid = args.optimizer == "soap+ssbroyden"
    dtype = torch.float64 if hybrid else getattr(torch, args.dtype)
    device = resolve_device(args.device, dtype)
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
    if args.normalize:
        model = NormalizedDarcy(model, train)
    model = model.to(device=device, dtype=dtype)
    train, test = (tuple(field.to(device) for field in split) for split in (train, test))

    optimizer, scheduler = build_optimizer(model, args)
    phase = "soap" if hybrid else args.optimizer
    settings = {**vars(args), "train_mat": str(args.train_mat), "test_mat": str(args.test_mat),
                "device": str(device), "dtype": str(dtype), "grid": list(grid), "parameters": n_params,
                "inverse_hessian_bytes": hessian_bytes}

    scale = math.sqrt(math.prod(grid)) if args.loss == "mse" else 1.0
    closure_evals = 0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    if device.type == "mps":
        torch.mps.synchronize()
    print(f"device={device} | dtype={dtype} | arch={args.arch} | parameters={n_params:,} "
          f"| normalize={args.normalize}", flush=True)
    start = time.perf_counter()
    with RunLogger("darcy_fno", args.optimizer, args.seed, settings, runs_dir=args.runs_dir) as log:
        def report(step):
            train_metrics = evaluate(model, train, args.batch_size, loss=args.loss,
                                     relative_l2_smoothing=args.relative_l2_smoothing)
            metrics = evaluate(model, test, args.batch_size)
            metrics.update(training_phase=phase, refinement_closure_evals=closure_evals,
                           elapsed_seconds=time.perf_counter() - start)
            if device.type == "cuda":
                metrics["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            log.log_train(step, training_phase=phase, **train_metrics)
            log.log_val(step, **metrics)
            print(f"step {step:6d} [{phase}] | train_loss={train_metrics['loss']:.6g} "
                  f"| train_rel_l2={train_metrics['rel_l2']:.6g} | train_mse={train_metrics['mse']:.6g} "
                  f"| rel_l2={metrics['rel_l2']:.6g} "
                  f"| mse={metrics['mse']:.6g} | {metrics['elapsed_seconds']:.2f}s", flush=True)

        report(0)
        for step in range(args.steps):
            if hybrid and step == args.soap_steps:
                scheduler = None
                del optimizer
                optimizer = build_ssbroyden_phase(model, args)
                phase = "ssbroyden"
                log.log("optimizer", step=step, optimizer=phase)
            if phase == "ssbroyden":
                _, evaluations = refinement_step(optimizer, model, train, args.batch_size,
                                                 args.loss, args.relative_l2_smoothing)
                closure_evals += evaluations
            else:
                indices = torch.randperm(args.n_train, generator=sampler).to(device)
                coeff, target = (field[indices[:args.batch_size]] for field in train)
                if phase == "gnome":
                    aux = indices[args.batch_size:args.batch_size + args.aux_size]
                    aux_coeff, aux_target = (field[aux] for field in train)
                    # Only MSE needs pixel scaling: Gnome sums squared errors
                    # over outputs, whereas relative L2 already normalizes each field.
                    optimizer.step(lambda: (model(coeff) / scale, target / scale),
                                   lambda: (model(aux_coeff) / scale, aux_target / scale))
                else:
                    optimizer.zero_grad()
                    training_loss(model(coeff), target, args.loss,
                                  args.relative_l2_smoothing).backward()
                    optimizer.step()
                scheduler.step()
            done = step + 1
            if (args.log_every and done % args.log_every == 0) or done == args.steps or (hybrid and done == args.soap_steps):
                report(done)
    return log.path


if __name__ == "__main__":
    run(parse_args())
