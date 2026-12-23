"""Common optimizer, embedding, and sampling options for PINN runners."""

import json
import math
from functools import wraps

import torch

from experiments.common.config_schema import PINN_OPTIMIZERS as OPTIMIZERS
from experiments.common.embedding_layers import (
    ConcatEmbedding, PeriodicEmbedding, TrainableFourierEmbedding,
)
from experiments.baselines.ssbroyden import (
    build_ssbroyden_phase, validate_ssbroyden,
)


def preserve_default_dtype(train):
    """Keep a runner's precision choices local to its training invocation."""
    @wraps(train)
    def wrapped(args):
        previous = torch.get_default_dtype()
        requested = args.dtype == "float64" or getattr(args, "float64_after", None) == 0
        torch.set_default_dtype(torch.float64 if requested else torch.float32)
        try:
            return train(args)
        finally:
            torch.set_default_dtype(previous)
    return wrapped


def build_embedding(name, n_inputs, *, spatial_dims, length=1.0,
                    periodic=False, embed_dim=32, embed_scale=1.0, n_harmonics=1):
    """Use full spatial periods only for problems with periodic boundaries.

    Other problems use a period of twice the domain width, so opposite faces
    remain distinguishable. Time and coefficient inputs always pass through.
    """
    if name == "none":
        return ConcatEmbedding(n_inputs)
    kwargs = dict(n_harmonics=n_harmonics, periodic_dims=spatial_dims,
                  wavenumber=(2 if periodic else 1) * math.pi / length)
    if name == "periodic":
        return PeriodicEmbedding(n_inputs, **kwargs)
    if name == "fourier":
        return TrainableFourierEmbedding(
            n_inputs, embed_dim, embed_scale, include_input=True, **kwargs,
        )
    raise ValueError(f"unknown embedding: {name}")


def validate_options(args):
    if args.dtype == "float64" and getattr(args, "float64_after", None) is not None:
        raise ValueError("float64_after requires dtype='float32'")
    if args.precondition_frequency < 1:
        raise ValueError("precondition_frequency must be positive")
    if args.shampoo_beta is not None and not 0 <= args.shampoo_beta < 1:
        raise ValueError("shampoo_beta must be in [0, 1)")
    if args.log_every < 0:
        raise ValueError("log_every must be nonnegative")
    if args.steps < 1:
        raise ValueError("steps must be positive")
    if hasattr(args, "init_bound") and (not math.isfinite(args.init_bound) or args.init_bound <= 0):
        raise ValueError("init_bound must be finite and positive")
    if args.fix_after is not None and not 0 <= args.fix_after < args.steps:
        raise ValueError("fix_after must satisfy 0 <= fix_after < steps, or be None")
    if args.embed_dim < 2 or args.embed_dim % 2:
        raise ValueError("embed_dim must be a positive even integer")
    if not math.isfinite(args.embed_scale) or args.embed_scale <= 0:
        raise ValueError("embed_scale must be finite and positive")
    if args.diagnostics_every and args.optimizer != "gnome":
        raise ValueError("diagnostics_every is Gnome-only")
    if args.optimizer == "gnome" and hasattr(args, "aux_frac"):
        if not math.isfinite(args.aux_frac) or args.aux_frac <= 0:
            raise ValueError("aux_frac must be finite and positive")
        if (args.fixed_dataset or args.fix_after is not None) and args.aux_frac > 1:
            raise ValueError("fixed_dataset or fix_after requires aux_frac in (0, 1]")
    if args.optimizer == "soap+ssbroyden":
        validate_ssbroyden(args)


def sampling_settings(args):
    fixed = args.fixed_dataset
    after = 0 if fixed else args.fix_after
    if args.optimizer == "soap+ssbroyden":
        after = args.soap_steps if after is None else min(after, args.soap_steps)
    sampling = ("fixed" if after == 0 else
                "resample_then_fixed" if after is not None else "resample_each_step")
    return after, sampling


def should_validate(args, completed_steps):
    """Evaluate on schedule, at the SOAP handoff and after the last update."""
    return (completed_steps == args.steps
            or (args.optimizer == "soap+ssbroyden" and completed_steps == args.soap_steps)
            or (args.log_every > 0 and completed_steps % args.log_every == 0))


class BatchSampler:
    """Keep the complete training objective fixed once its freeze step arrives."""

    def __init__(self, args, draw):
        self.fixed_from_step, self.sampling = sampling_settings(args)
        self.soap_steps = args.soap_steps if args.optimizer == "soap+ssbroyden" else None
        self.draw = draw
        self.fixed_batch = None

    def batch(self, step):
        if self.fixed_batch is not None:
            return self.fixed_batch
        batch = self.draw()
        if self.fixed_from_step is not None and step >= self.fixed_from_step:
            self.fixed_batch = batch
        return batch

    def to(self, device, dtype):
        def convert(value):
            if torch.is_tensor(value):
                return value.to(device=device).to(dtype=dtype)
            if value is None:
                return None
            return tuple(convert(item) for item in value)
        if self.fixed_batch is not None:
            self.fixed_batch = convert(self.fixed_batch)


def subsample_block(block, n):
    if block is None:
        return None
    indices = torch.randperm(len(block[0]), device=block[0].device)[:n]
    return tuple(t[indices] for t in block)


def subsample_nested(batch, *counts):
    return tuple(subsample_block(block, n) for block, n in zip(batch, counts))


def subsample_txc(batch, n_pde, n_ic, n_bc):
    """Subsample the flat (t_pde, x_pde, x_ic, t_bc) layout."""
    pde = subsample_block(batch[:2], n_pde)
    ic = subsample_block(batch[2:3], n_ic)
    bc = subsample_block(batch[3:], n_bc)
    return (*pde, *ic, *bc)


def metadata(args):
    after, sampling = sampling_settings(args)
    method = args.optimizer
    if method == "soap+ssbroyden" and args.soap_steps == 0:
        method = "ssbroyden"
    return dict(method=method, config=json.loads(json.dumps(vars(args), default=str)),
                partition_residuals=args.optimizer == "gnome" and args.partition_residuals,
                embedding=args.embedding, embed_dim=args.embed_dim,
                embed_scale=args.embed_scale, fix_after=args.fix_after,
                fixed_dataset=args.fixed_dataset,
                fixed_from_step=after, sampling=sampling)


def weighted_loss(terms, weights):
    """Combine block MSEs in stacking order, skipping inactive trailing BCs."""
    if weights is None:
        return sum(terms.values())
    return sum(w * mse for w, mse in zip(weights, terms.values()))
