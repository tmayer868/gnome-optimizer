"""Optimization, evaluation, and logging for supervised field-to-field experiments."""

from __future__ import annotations

import math
import time

import torch
from torch import nn
from torch.nn import functional as F

from experiments.baselines.soap import SOAP
from experiments.baselines.ssbroyden import build_ssbroyden_phase
from experiments.common.config_schema import SCHEMAS
from experiments.common.run_log import RunLogger
from experiments.common.schedule import cosine_scheduler
from gnome import Gnome
from gnome.losses import relative_l2_loss


class NormalizedOperator(nn.Module):
    """Use training-only spatial statistics and expose predictions in physical units."""

    def __init__(self, model, train):
        super().__init__()
        self.model = model
        for name, field in zip(("input", "output"), train):
            self.register_buffer(f"{name}_mean", field.mean(dim=0))
            self.register_buffer(f"{name}_scale", field.std(dim=0) + 1e-5)

    def forward(self, inputs):
        standardized = (inputs - self.input_mean) / self.input_scale
        return self.model(standardized) * self.output_scale + self.output_mean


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
        if relative_l2_smoothing == 0:
            error = (pred - target).flatten(1).norm(dim=1)
            return (error / target.flatten(1).norm(dim=1)).mean()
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


def validate_training(p, args):
    for name in ("n_train", "n_test", "steps", "batch_size", "aux_size"):
        if getattr(args, name) < 1:
            p.error(f"{name} must be positive")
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
    if args.optimizer not in ("adam", "adamw") and any(not 0 <= b < 1 for b in (args.beta1, args.beta2)):
        p.error("beta1 and beta2 must be in [0, 1)")
    if args.optimizer == "gnome" and args.eps <= 0:
        p.error("eps must be positive")
    if args.weight_decay < 0:
        p.error("weight_decay must be nonnegative")
    required = args.batch_size + (args.aux_size if args.optimizer == "gnome" else 0)
    if required > args.n_train:
        p.error("the main batch and any disjoint Gnome auxiliary batch must fit in the training split")


def build_optimizer(model, args):
    cfg = dict(lr=args.lr, weight_decay=args.weight_decay)
    if args.optimizer == "adam":
        # Published D-SENO baseline. The runner advances the scheduler per update.
        optimizer = torch.optim.Adam(model.parameters(), **cfg)
        steps_per_epoch = math.ceil(args.n_train / args.batch_size)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=args.decay_epochs * steps_per_epoch, gamma=args.decay_factor)
        return optimizer, scheduler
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


def train_operator(args, experiment, model, train, test, **metadata):
    sampler = torch.Generator().manual_seed(args.seed)
    hybrid = args.optimizer == "soap+ssbroyden"
    dtype = train[1].dtype
    device = resolve_device(args.device, dtype)
    grid = train[1].shape[-2:]
    n_params = sum(p.numel() for p in model.parameters())
    hessian_bytes = 8 * n_params**2 if hybrid else None
    if args.normalize:
        model = NormalizedOperator(model, train)
    model = model.to(device=device, dtype=dtype)
    train, test = (tuple(field.to(device) for field in split) for split in (train, test))

    optimizer, scheduler = build_optimizer(model, args)
    phase = "soap" if hybrid else args.optimizer
    settings = {**vars(args), **metadata,
                "device": str(device), "dtype": str(dtype), "grid": list(grid), "parameters": n_params,
                "inverse_hessian_bytes": hessian_bytes}

    # ConfigParser fills in inactive optimizer blocks as fallbacks. Keep the
    # log specific to the actual run, especially for the two different schedules.
    blocks = SCHEMAS[f"operators/{experiment}"]["optimizer_fields"]
    for name in set().union(*blocks.values()) - blocks[args.optimizer]:
        settings.pop(name, None)
    smoothing = args.relative_l2_smoothing
    if args.optimizer == "adam":
        smoothing = 0.0
        settings.update(relative_l2_smoothing=smoothing, schedule="step", sampling="shuffled_epochs")
    else:
        settings.update(schedule="warmup_cosine", sampling="random_batches")
    if args.optimizer in ("adam", "adamw"):
        settings["beta1"], settings["beta2"] = optimizer.defaults["betas"]
        settings["eps"] = optimizer.defaults["eps"]

    scale = math.sqrt(math.prod(grid)) if args.loss == "mse" else 1.0
    closure_evals = 0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    if device.type == "mps":
        torch.mps.synchronize()
    print(f"device={device} | dtype={dtype} | benchmark={experiment} | arch={settings['arch']} | parameters={n_params:,} "
          f"| normalize={args.normalize}", flush=True)
    start = time.perf_counter()
    with RunLogger(experiment, args.optimizer, args.seed, settings, runs_dir=args.runs_dir) as log:
        def report(step):
            train_metrics = evaluate(model, train, args.batch_size, loss=args.loss,
                                     relative_l2_smoothing=smoothing)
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
                if phase == "adam":
                    batch = step % math.ceil(args.n_train / args.batch_size)
                    if batch == 0:
                        epoch = torch.randperm(args.n_train, generator=sampler).to(device)
                    indices = epoch[batch * args.batch_size:(batch + 1) * args.batch_size]
                else:
                    indices = torch.randperm(args.n_train, generator=sampler).to(device)
                inputs, target = (field[indices[:args.batch_size]] for field in train)
                if phase == "gnome":
                    aux = indices[args.batch_size:args.batch_size + args.aux_size]
                    aux_inputs, aux_target = (field[aux] for field in train)
                    # Only MSE needs pixel scaling: Gnome sums squared errors
                    # over outputs, whereas relative L2 already normalizes each field.
                    optimizer.step(lambda: (model(inputs) / scale, target / scale),
                                   lambda: (model(aux_inputs) / scale, aux_target / scale))
                else:
                    optimizer.zero_grad()
                    loss = training_loss(model(inputs), target, args.loss, smoothing)
                    if phase == "adam" and args.loss == "relative_l2":
                        # The reference LpLoss sums over the batch. Report per-example means.
                        loss = loss * len(target)
                    loss.backward()
                    optimizer.step()
                scheduler.step()
            done = step + 1
            if (args.log_every and done % args.log_every == 0) or done == args.steps or (hybrid and done == args.soap_steps):
                report(done)
    return log.path
