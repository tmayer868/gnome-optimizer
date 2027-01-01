"""Modded-NanoGPT optimization Track 3, with portable MPS/CUDA execution.

    # Edit experiments/configs/transformers/modded_nanogpt.py: preset='dev', synthetic=True
    uv run -m experiments.transformers.modded_nanogpt
    # Real data: missing FineWeb shards download automatically.
    uv run -m experiments.transformers.modded_nanogpt

See docs/modded_nanogpt.md for the reference protocol and Gnome's extra-pass
qualification. This runner uses one device, preserving global batch size by
gradient accumulation. It does not launch or rent cloud instances.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
from pathlib import Path
import platform
import time
import uuid
import zipfile

import torch
import torch.nn.functional as F

from experiments.baselines import SOAP, SOAPH
from experiments.common import DIVERGED_EXIT, RunLogger, diverged, pick_device
from experiments.transformers.fineweb_data import (
    DATASET_REPO, MAX_TRAIN_SHARDS, SyntheticStream, TokenStream, prepare_shards,
)
from experiments.transformers.modded_nanogpt_checkpoint import restore_checkpoint, save_checkpoint
from experiments.transformers.modded_nanogpt_model import GPT, Muon, UPSTREAM_REVISION
from gnome import Gnome, HutchinsonBatch

EXPERIMENT = "modded_nanogpt"
REFERENCE = dict(vocab_size=50304, n_layer=12, n_embd=768, head_dim=128,
                 seq_len=1024, batch_tokens=524288, val_tokens=10485760)
DEV = dict(vocab_size=50304, n_layer=2, n_embd=128, head_dim=64,
           seq_len=64, batch_tokens=256, val_tokens=512)


def uses_split_groups(args):
    """Hidden matrices have their own schedule, with AdamW on embeddings and scalars."""
    return args.hyperball or args.gnome_head


def parse_args(argv=None):
    from experiments.common.config import ConfigParser
    p = ConfigParser(__file__)
    args = p.parse_args(argv)
    defaults = REFERENCE if args.preset == "benchmark" else DEV
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, 256 if args.synthetic and key == "vocab_size" else value)
    if args.steps is None:
        args.steps = 3250 if args.preset == "benchmark" else 5
    if args.aux_batch_size is None and args.seq_len > 0:
        args.aux_batch_size = min(5, args.batch_tokens // args.seq_len)
    if args.lr is None:
        args.lr = {"muon": 0.025, "adamw": 0.0015, "soap": 0.003}.get(args.optimizer, 0.001)
    if args.weight_decay is None:
        args.weight_decay = 0.05 if args.optimizer == "muon" else 0.01
    if args.beta1 is None:
        args.beta1 = 0.8 if args.optimizer == "muon" else 0.9
    if args.beta2 is None:
        args.beta2 = 0.95 if args.optimizer in ("muon", "adamw") else 0.99
    if args.eps is None:
        args.eps = 1e-10 if args.optimizer == "muon" else 1e-8
    if args.embed_lr is None:
        args.embed_lr = 0.7
    positive = [*REFERENCE, "steps", "microbatch_size", "aux_batch_size", "log_every",
                "precondition_frequency", "max_precond_dim"]
    for key in positive:
        if getattr(args, key) <= 0:
            p.error(f"--{key.replace('_', '-')} must be positive")
    if args.n_embd % args.head_dim or args.head_dim % 4:
        p.error("n-embd must be divisible by head-dim; head-dim must be divisible by 4")
    if args.batch_tokens % args.seq_len or args.val_tokens % args.seq_len:
        p.error("batch-tokens and val-tokens must be divisible by seq-len")
    if args.aux_batch_size > args.batch_tokens // args.seq_len:
        p.error("aux-batch-size cannot exceed the global batch's sequence count")
    for key in ("aux_microbatch_size", "aux_vocab_chunk_size"):
        value = getattr(args, key)
        if value is not None:
            if value <= 0:
                p.error(f"{key} must be positive")
            if args.optimizer != "gnome_hutchinson":
                p.error(f"{key} requires gnome_hutchinson")
    if args.val_every is not None and args.val_every <= 0:
        p.error("val-every must be positive")
    if not 0 <= args.warmup_steps < args.steps or not 0 <= args.cooldown_frac <= 1:
        p.error("require 0 <= warmup-steps < steps and 0 <= cooldown-frac <= 1")
    if args.aux_lr_steps is not None:
        if not uses_split_groups(args) or args.aux_lr_steps < args.steps:
            p.error("aux_lr_steps requires split optimizer groups and must be at least steps")
    if args.lr_schedule == "polynomial" and args.lr_pow <= 0:
        p.error("lr_pow must be positive")
    if not 0 <= args.min_lr_frac <= 1:
        p.error("min-lr-frac must be in [0, 1]")
    for name in ("beta1", "beta2", "shampoo_beta", "muon_momentum"):
        if not 0 <= getattr(args, name) < 1:
            p.error(f"{name} must be in [0, 1)")
    if (args.beta_ramp_steps is None) != (args.beta_targets is None):
        p.error("Set beta_ramp_steps and beta_targets together")
    if args.beta_ramp_steps is not None:
        if not args.optimizer.startswith("gnome"):
            p.error("The beta ramp requires a GNOME optimizer")
        start, end = args.beta_ramp_steps
        if not 0 <= start < end or not all(0 <= b < 1 for b in args.beta_targets):
            p.error("Require 0 <= beta ramp start < end and beta targets in [0, 1)")
    for name in ("lr", "weight_decay", "eps", "trust_region", "max_grad_norm",
                 "embed_lr", "head_lr", "scalar_lr", "aux_weight_decay", "head_init_std"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            p.error(f"{name} must be finite and nonnegative")
    if args.eps == 0:
        p.error("eps must be positive")
    if args.coordinate_clip_limit <= 0:
        p.error("coordinate_clip_limit must be positive")
    if args.trust_region_decay_steps < 0:
        p.error("trust_region_decay_steps must be nonnegative")
    if args.trust_region_decay_steps:
        if not args.optimizer.startswith("gnome"):
            p.error("trust region scheduling requires a Gnome optimizer")
        if (args.trust_region_min is None or args.trust_region_max is None
                or not 0 < args.trust_region_min <= args.trust_region_max):
            p.error("log-cosine decay requires 0 < trust_region_min <= trust_region_max")
    if not math.isfinite(args.hyperball_lr) or args.hyperball_lr <= 0:
        p.error("hyperball_lr must be finite and positive")
    if args.gnome_head and args.optimizer != "gnome_hutchinson":
        p.error("gnome_head requires gnome_hutchinson")
    if args.head_uses_hidden_schedule and not args.gnome_head:
        p.error("head_uses_hidden_schedule requires gnome_head=True")
    if args.anchor_gnome_lr and (not args.head_uses_hidden_schedule or args.resume_from is None):
        p.error("anchor_gnome_lr requires a resume_from checkpoint and head_uses_hidden_schedule=True")
    if args.optimizer == "soap_h":
        if not args.hyperball:
            p.error("soap_h requires hyperball=True")
        if args.shampoo_beta != args.beta2:
            p.error("soap_h shares one decay for matrix and diagonal moments, set shampoo_beta=beta2")
    if args.hyperball:
        if not args.optimizer.startswith("gnome") and args.optimizer != "soap_h":
            p.error("hyperball requires Gnome or soap_h")
        if args.initialization != "soap_h":
            p.error("hyperball requires initialization='soap_h' to avoid frozen zero projections")
        args.lr = args.hyperball_lr
        args.weight_decay = 0.0
    if uses_split_groups(args):
        if args.hyperball_lr_steps < args.steps or not math.isfinite(args.lr_pow) or args.lr_pow <= 0:
            p.error("Hidden schedule requires hyperball_lr_steps >= steps and a positive finite lr_pow")
    if args.download_shards is not None and not 0 <= args.download_shards <= MAX_TRAIN_SHARDS:
        p.error(f"download_shards must be None or between 0 and {MAX_TRAIN_SHARDS}")
    if args.download_only and args.download_shards == 0:
        p.error("download_only requires downloads to be enabled")
    if args.synthetic and (args.preset != "dev" or args.download_shards or args.download_only):
        p.error("synthetic data requires --preset dev and cannot be combined with downloads")
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        p.error("This runner uses one device with accumulation; launch with python, not multi-rank torchrun")
    return args


def select_device(name):
    device = pick_device() if name == "auto" else torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS requested but unavailable")
    return device


def select_dtype(name, device):
    if name == "auto":
        name = "bfloat16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "float32"
    if name == "bfloat16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("This runner supports BF16 on capable CUDA devices; use float32 for MPS/CPU")
    return torch.bfloat16 if name == "bfloat16" else torch.float32


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def schedule_multiplier(step, steps, cooldown_frac, warmup_steps=0, *,
                        lr_schedule="linear", min_lr_frac=0.1, power=1.2):
    """Multiplier for a zero-indexed optimizer step.

    Warmup reaches 1 on its last update. Cosine and polynomial decay use the remaining
    updates, reaching min_lr_frac on the final update (steps - 1). Without
    warmup it starts at 1; a single-update cosine run uses the final floor.
    The reference linear cooldown retains its original indexing and behavior.
    """
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if lr_schedule in ("cosine", "polynomial"):
        peak_step = max(warmup_steps - 1, 0)
        decay_steps = steps - 1 - peak_step
        progress = min(1.0, max(0.0, (step - peak_step) / decay_steps)) if decay_steps > 0 else 1.0
        if lr_schedule == "polynomial":
            return min_lr_frac + (1 - min_lr_frac) * (1 - progress) ** power
        return min_lr_frac + 0.5 * (1 - min_lr_frac) * (1 + math.cos(math.pi * progress))
    if cooldown_frac == 0:
        return 1.0
    return min(1.0, (1 - step / steps) / cooldown_frac)


def trust_region_at_step(args, step):
    """Gnome RMS radius at zero-based step, independent of the LR schedules."""
    duration = args.trust_region_decay_steps
    if not duration:
        return args.trust_region
    if step >= duration or args.trust_region_min == args.trust_region_max:
        return args.trust_region_min
    if step == 0:
        return args.trust_region_max
    alpha = 0.5 * (1 + math.cos(math.pi * step / duration))
    return math.exp(alpha * math.log(args.trust_region_max)
                    + (1 - alpha) * math.log(args.trust_region_min))


def gnome_betas_at_step(args, step):
    """Interpolate all three GNOME decays at the absolute, zero-based update."""
    initial = (args.beta1, args.beta2, args.shampoo_beta)
    if args.beta_ramp_steps is None:
        return initial
    start, end = args.beta_ramp_steps
    if step <= start:
        return initial
    if step >= end:
        return tuple(args.beta_targets)
    progress = (step - start) / (end - start)
    return tuple(a + progress * (b - a) for a, b in zip(initial, args.beta_targets))


def auxiliary_adamw(model, args, device):
    # #27 has separate AdamW hyperparameters from the hidden optimizer.
    betas, eps = ((0.8, 0.95), 1e-10) if uses_split_groups(args) else ((args.beta1, args.beta2), args.eps)
    groups = [dict(params=[model.embed.weight], lr=args.embed_lr)]
    if not args.gnome_head:
        groups.append(dict(params=[model.proj.weight], lr=args.head_lr))
    groups.append(dict(params=[p for p in model.parameters() if p.ndim < 2], lr=args.scalar_lr))
    return torch.optim.AdamW(groups, betas=betas, eps=eps, weight_decay=args.aux_weight_decay,
                             fused=device.type == "cuda")


def build_optimizers(model, args, device):
    common = dict(lr=args.lr, weight_decay=args.weight_decay,
                  betas=(args.beta1, args.beta2), eps=args.eps)
    if args.optimizer.startswith("gnome"):
        parameters = ([p for p in model.blocks.parameters() if p.ndim == 2]
                      if uses_split_groups(args) else model.parameters())
        if args.gnome_head:
            # One optimizer computes a joint surrogate VJP for both groups.
            parameters = [dict(params=parameters, hyperball=args.hyperball),
                          dict(params=[model.proj.weight], lr=args.head_lr, hyperball=False)]
        gnome = Gnome(
            parameters, **common, hyperball=args.hyperball,
            coordinate_clip=args.coordinate_clip, coordinate_clip_limit=args.coordinate_clip_limit,
            use_soap_basis=args.use_soap_basis, basis_transport=args.basis_transport,
            loss="cce_hutchinson" if args.optimizer == "gnome_hutchinson" else "cce",
            shampoo_beta=args.shampoo_beta, precondition_frequency=args.precondition_frequency,
            max_precond_dim=args.max_precond_dim,
            norm_free=args.norm_free,
            trust_radius=trust_region_at_step(args, 0) or None, max_grad_norm=args.max_grad_norm or None,
        )
        optimizers = [auxiliary_adamw(model, args, device), gnome] if uses_split_groups(args) else [gnome]
    elif args.optimizer == "soap_h":
        # All four hidden matrix families use identical per-matrix settings in #27.
        hidden = SOAPH([p for p in model.blocks.parameters() if p.ndim == 2],
                       lr=args.hyperball_lr, momentum=args.beta1, ema_beta=args.beta2,
                       q_freq=args.precondition_frequency, eps=args.eps)
        optimizers = [auxiliary_adamw(model, args, device), hidden]
    elif args.optimizer == "soap":
        optimizers = [SOAP(model.parameters(), **common, shampoo_beta=args.shampoo_beta,
                           precondition_frequency=args.precondition_frequency,
                           max_precond_dim=args.max_precond_dim)]
    elif args.optimizer == "adamw":
        optimizers = [torch.optim.AdamW(model.parameters(), **common, fused=device.type == "cuda")]
    else:
        auxiliary = auxiliary_adamw(model, args, device)
        hidden = Muon([p for p in model.blocks.parameters() if p.ndim >= 2],
                      lr=args.lr, weight_decay=args.weight_decay, mu=args.muon_momentum)
        optimizers = [auxiliary, hidden]
    parameters = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    assert len(parameters) == len(set(parameters)) == len(list(model.parameters()))
    assert set(parameters) == set(model.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    return optimizers


def set_learning_rates(optimizers, args, step, *, anchor=None):
    multiplier = schedule_multiplier(
        step, args.aux_lr_steps or args.steps, args.cooldown_frac, args.warmup_steps,
        lr_schedule=args.lr_schedule, min_lr_frac=args.min_lr_frac, power=args.lr_pow,
    )
    for opt in optimizers:
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * multiplier
    if uses_split_groups(args):
        adamw, matrices = optimizers
        embed, scalar = adamw.param_groups[0], adamw.param_groups[-1]
        head = (matrices if args.gnome_head else adamw).param_groups[1]
        hidden = matrices.param_groups[0]
        # Keep #27's longer polynomial schedule even when removing the norm constraint.
        # The first update after branching reuses the last saved rates exactly.
        start = anchor["step"] if anchor else 0
        progress = (step - start) / (args.hyperball_lr_steps - start)
        hidden_multiplier = (1 - progress) ** args.lr_pow
        hidden["lr"] = (anchor["hidden_lr"] if anchor else hidden["initial_lr"]) * hidden_multiplier
        if args.head_uses_hidden_schedule:
            head["lr"] = (anchor["head_lr"] if anchor else head["initial_lr"]) * hidden_multiplier
        rates = dict(lr=hidden["lr"], embed_lr=embed["lr"], head_lr=head["lr"], scalar_lr=scalar["lr"])
        rates["hyperball_lr" if args.hyperball else "hidden_lr"] = hidden["lr"]
        return rates
    return dict(lr=args.lr * multiplier)


def _summed_token_loss(model, batch, microbatch_size, device, *, backward=False):
    """Track 3 #27 reduces FP32 token sums on device, including at validation."""
    inputs, targets = batch
    total = torch.zeros((), device=device)
    for i in range(0, len(inputs), microbatch_size):
        x = inputs[i:i + microbatch_size].to(device=device, dtype=torch.int32)
        y = targets[i:i + microbatch_size].to(device)
        loss = model(x, y)
        total += loss.detach()
        if backward:
            loss.backward()
    return (total / targets.numel()).item()


def train_step(model, optimizers, batch, args, device, aux_generator):
    inputs, targets = batch  # CPU tokens; move only the current microbatch
    model.train()
    if args.optimizer.startswith("gnome"):
        def make_closure(x, y):
            def closure():
                logits = model(x.to(device))
                return logits.reshape(-1, logits.size(-1)), y.to(device).reshape(-1)
            return closure

        indices = torch.randperm(len(inputs), generator=aux_generator)[:args.aux_batch_size]
        if args.aux_microbatch_size is None and args.aux_vocab_chunk_size is None:
            auxiliary = make_closure(inputs[indices], targets[indices])
        else:
            auxiliary = HutchinsonBatch(
                closures=[make_closure(inputs[idx], targets[idx])
                          for idx in indices.split(args.aux_microbatch_size or len(indices))],
                num_rows=len(indices) * targets.size(1),
                vocab_chunk_size=args.aux_vocab_chunk_size,
            )
        if not uses_split_groups(args):
            closures = [make_closure(inputs[i:i + args.microbatch_size], targets[i:i + args.microbatch_size])
                        for i in range(0, len(inputs), args.microbatch_size)]
            # Gnome weights each closure by its token count, including partial microbatches.
            return float(optimizers[0].step(closures, auxiliary).item())

    if uses_split_groups(args):
        adamw, matrices = optimizers
        model.zero_grad(set_to_none=True)
        loss_value = _summed_token_loss(model, batch, args.microbatch_size, device, backward=True)
        if not diverged(loss_value):
            if args.optimizer == "soap_h":
                adamw.step()
                matrices.step()
            else:
                # AdamW consumes the summed gradients unchanged. Only Gnome
                # needs a token mean to match its normalized GGN estimate.
                for group in matrices.param_groups:
                    for p in group["params"]:
                        p.grad.div_(targets.numel())
                matrices.step_from_grads(auxiliary)
                adamw.step()
        model.zero_grad(set_to_none=True)
        return loss_value

    model.zero_grad(set_to_none=True)
    loss_sum = torch.zeros((), device=device)
    for i in range(0, len(inputs), args.microbatch_size):
        logits = model(inputs[i:i + args.microbatch_size].to(device))
        y = targets[i:i + args.microbatch_size].to(device)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        loss_sum += loss.detach()
        # The tuned upstream Muon/aux AdamW run uses SUM gradients. Other
        # optimizer experiments use token means, matching Gnome's internal loss.
        (loss if args.optimizer == "muon" else loss / targets.numel()).backward()
    loss_value = float((loss_sum / targets.numel()).item())
    if diverged(loss_value):
        return loss_value
    if args.max_grad_norm:
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
    for opt in optimizers:
        opt.step()
    return loss_value


@torch.no_grad()
def evaluate(model, batch, microbatch_size, device, *, summed_loss=False):
    was_training = model.training
    model.eval()
    inputs, targets = batch
    total = 0.0
    try:
        if summed_loss:
            return _summed_token_loss(model, batch, microbatch_size, device)
        for i in range(0, len(inputs), microbatch_size):
            logits = model(inputs[i:i + microbatch_size].to(device))
            y = targets[i:i + microbatch_size].to(device)
            total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                                     reduction="sum").item()
    finally:
        model.train(was_training)
    return total / targets.numel()


def source_bundle(path):
    """Capture dirty/local sources too; a git SHA alone cannot reproduce them."""
    root = Path(__file__).resolve().parents[2]
    sources = [Path(__file__), Path(__file__).with_name("modded_nanogpt_model.py"),
               Path(__file__).with_name("modded_nanogpt_checkpoint.py"),
               Path(__file__).with_name("fineweb_data.py"), root / "pyproject.toml",
               root / "experiments/configs/transformers/modded_nanogpt.py",
               root / "scripts/run_thunder_hybrid.sh",
               root / "experiments/configs/transformers/modded_nanogpt_hybrid.py",
               root / "experiments/configs/transformers/modded_nanogpt_hybrid_3k.py",
               root / "experiments/configs/transformers/modded_nanogpt_hybrid_3k_resume.py",
               root / "experiments/configs/transformers/modded_nanogpt_hybrid_gnome.py",
               root / "experiments/configs/transformers/modded_nanogpt_hybrid_small.py",
               root / "experiments/configs/transformers/modded_nanogpt_gnome_h.py",
               root / "experiments/configs/transformers/modded_nanogpt_gnome_h_local.py",
               root / "experiments/configs/transformers/modded_nanogpt_soap_h_local.py",
               root / "experiments/configs/transformers/modded_nanogpt_gnome_h_local_cuda.py",
               root / "experiments/configs/transformers/modded_nanogpt_soap_h_local_cuda.py",
               root / "experiments/configs/transformers/modded_nanogpt_gnome_h_3070.py"]
    for folder in ("gnome", "experiments/baselines", "experiments/common",
                   "experiments/transformers/modded_nanogpt_reference"):
        sources += [p for p in (root / folder).rglob("*") if p.suffix == ".py" or p.name == "LICENSE"]
    hashes = {}
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(set(sources)):
            name = str(file.relative_to(root))
            contents = file.read_bytes()
            hashes[name] = hashlib.sha256(contents).hexdigest()
            archive.writestr(name, contents)
    return hashes


def data_sources(args):
    if args.download_shards == 0:
        return args.data_dir / "fineweb_train_*.bin", args.data_dir / "fineweb_val_*.bin"
    # An explicit download-only count can prefetch less than a full run.
    return prepare_shards(
        args.data_dir, steps=0 if args.download_only and args.download_shards else args.steps,
        batch_tokens=args.batch_tokens, val_tokens=args.val_tokens, min_shards=args.download_shards or 1,
    )


def run(args):
    if args.download_only:
        data_sources(args)
        return None
    if args.resume_from is not None and not Path(args.resume_from).is_file():
        raise FileNotFoundError(f"Missing validation checkpoint: {args.resume_from}")
    device = select_device(args.device)
    dtype = select_dtype(args.dtype, device)
    if args.compile and device.type != "cuda":
        raise ValueError("--compile is CUDA-only; MPS/CPU run eagerly")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    if args.synthetic:
        train = SyntheticStream(args.batch_tokens, args.seq_len, args.vocab_size, args.seed + 1)
        validation = SyntheticStream(args.val_tokens, args.seq_len, args.vocab_size, args.seed + 2)
    else:
        train_files, val_files = data_sources(args)
        train = TokenStream(train_files, args.batch_tokens, args.seq_len, args.vocab_size)
        validation = TokenStream(val_files, args.val_tokens, args.seq_len, args.vocab_size)
    if train.capacity < args.steps:
        raise ValueError(f"Only {train.capacity} complete training batches available for {args.steps} steps; "
                         "set download_shards=None to fetch missing shards (training never wraps)")
    val_batch = validation.next_batch()  # fixed first 10,485,760 tokens in benchmark mode
    model = GPT(args.vocab_size, args.n_layer, args.n_embd, args.head_dim, dtype,
                head_init_std=args.head_init_std, fp32_embedding=args.fp32_embedding,
                initialization=args.initialization, init_device=device).to(device)
    optimizers = build_optimizers(model, args, device)
    forward_model = torch.compile(model, dynamic=False) if args.compile else model
    auxiliary_rng = torch.Generator().manual_seed(args.seed + 3)
    extra_pass = args.optimizer.startswith("gnome")
    matches = not args.synthetic and all(getattr(args, k) == v for k, v in REFERENCE.items())
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    split_groups = uses_split_groups(args)
    variant = args.optimizer + ("_hyperball" if args.hyperball else "")
    if split_groups:
        variant += "_adamw"
    if args.gnome_head:
        variant += "_gnome_head"
    run_id = f"{EXPERIMENT}_{variant}_seed{args.seed}_{uuid.uuid4().hex[:12]}"
    output = args.runs_dir / EXPERIMENT
    output.mkdir(parents=True, exist_ok=True)
    bundle = output / f"{run_id}.sources.zip"
    hashes = source_bundle(bundle)
    config.update(
        device=str(device), compute_dtype=str(dtype), upstream_revision=UPSTREAM_REVISION,
        embedding_parameter_dtype=str(model.embed.weight.dtype),
        residual_init_std=model.residual_init_std,
        reference_initialization_matches=args.initialization == "reference" and args.head_init_std == 0,
        n_params=sum(p.numel() for p in model.parameters()), dataset=DATASET_REPO if not args.synthetic else "synthetic",
        reference_configuration_matches=matches, extra_curvature_pass=extra_pass,
        forward_backward_token_ratio=1 + (args.aux_batch_size * args.seq_len / args.batch_tokens if extra_pass else 0),
        gradient_reduction="sum" if args.optimizer in ("muon", "soap_h") else "token_mean",
        microbatches_per_step=math.ceil(args.batch_tokens / args.seq_len / args.microbatch_size),
        target_val_loss=3.28, source_bundle=str(bundle), source_sha256=hashes,
        platform=platform.platform(), cuda_version=torch.version.cuda,
        device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        submission_ready=False,  # requires upstream-format log packaging and statistical evidence
    )
    if split_groups:
        adam_group = optimizers[0].param_groups[0]
        config.update(head_optimizer="gnome" if args.gnome_head else "adamw",
                      head_lr_schedule="polynomial" if args.head_uses_hidden_schedule else args.lr_schedule,
                      aux_optimizer="adamw", aux_betas=adam_group["betas"], aux_eps=adam_group["eps"],
                      aux_gradient_reduction="sum", hidden_lr_schedule="polynomial",
                      aux_lr_schedule=args.lr_schedule, comparison_run="Track 3 #27 SOAPH_run1")
    if not args.synthetic:
        config["data_shards"] = [{"name": p.name, "tokens": n} for stream in (train, validation)
                                 for p, n in zip(stream.files, stream.counts)]
    state = dict(config=config, model=model, optimizers=optimizers, train=train,
                 auxiliary_rng=auxiliary_rng, device=device)
    start_step, training_seconds = 0, 0.0
    if args.resume_from is not None:
        start_step, training_seconds = restore_checkpoint(args.resume_from, **state)
        print(f"  Resuming {args.resume_from} at update {start_step + 1}/{args.steps} "
              f"(val_loss={config['resume_val_loss']:.5f})", flush=True)
    anchor = config.get("gnome_lr_anchor")
    if anchor:
        print(f"  GNOME decay anchored at step {anchor['step']}: hidden_lr={anchor['hidden_lr']:.6g} "
              f"head_lr={anchor['head_lr']:.6g} power={args.lr_pow:g} horizon={args.hyperball_lr_steps}", flush=True)
    print(f"[{EXPERIMENT}] {variant} | {device} | {dtype} | {config['n_params']:,} parameters", flush=True)
    print(f"  {args.batch_tokens:,} tokens/step; {config['microbatches_per_step']} microbatches; "
          f"reference configuration matches: {matches}; extra curvature pass: {extra_pass}", flush=True)
    print(f"  initialization={args.initialization}; head_init_std={args.head_init_std:g}; "
          f"embedding_weights={model.embed.weight.dtype}", flush=True)
    if args.aux_microbatch_size or args.aux_vocab_chunk_size:
        print(f"  Hutchinson: {args.aux_batch_size} sequences; "
              f"aux_microbatch_size={args.aux_microbatch_size or args.aux_batch_size}; "
              f"aux_vocab_chunk_size={args.aux_vocab_chunk_size or args.vocab_size}", flush=True)
    if args.trust_region_decay_steps:
        print(f"  Log-cosine trust region: {args.trust_region_max:g} -> {args.trust_region_min:g} "
              f"over {args.trust_region_decay_steps} steps", flush=True)
    if args.beta_ramp_steps is not None:
        start, end = args.beta_ramp_steps
        print(f"  Linear GNOME beta ramp (beta1, beta2, shampoo_beta): "
              f"{gnome_betas_at_step(args, start)} -> {gnome_betas_at_step(args, end)} "
              f"from t={start} to t={end}", flush=True)
    if split_groups:
        details = (f"momentum={args.beta1:g}, ema_beta={args.beta2:g}, q_freq={args.precondition_frequency}"
                   if args.optimizer == "soap_h" else
                   f"coordinate_clip={args.coordinate_clip}, coordinate_clip_limit={args.coordinate_clip_limit:g}, "
                   f"trust_region={trust_region_at_step(args, start_step):g}")
        mode = "Hyperball" if args.hyperball else "GNOME"
        print(f"  {mode} on hidden matrices: lr={args.lr:g}, weight_decay={args.weight_decay:g}, {details}", flush=True)
        head_optimizer = config["head_optimizer"]
        print(f"  Output weight: {head_optimizer} head_lr={args.head_lr:g} "
              f"head_lr_schedule={config['head_lr_schedule']}", flush=True)
        if args.gnome_head:
            b1, b2, shampoo = gnome_betas_at_step(args, start_step)
            print(f"  Shared GNOME: betas=({b1:g}, {b2:g}) shampoo_beta={shampoo:g} eps={args.eps:g} "
                  f"basis_transport={args.basis_transport} norm_free={args.norm_free} "
                  f"aux_batch_size={args.aux_batch_size}", flush=True)
        print(f"  AdamW: embed_lr={args.embed_lr:g} scalar_lr={args.scalar_lr:g} "
              f"cooldown_frac={args.cooldown_frac:g} schedule_steps={args.aux_lr_steps or args.steps}", flush=True)
    with RunLogger(EXPERIMENT, args.optimizer, args.seed, config,
                   runs_dir=str(args.runs_dir), run_id=run_id) as log:
        completed_steps = start_step
        checkpoint = None
        final_val_loss = float("nan")
        for step in range(start_step, args.steps + 1):
            interval = args.val_every or (125 if step / args.steps < 0.9 else 25)
            already_validated = args.resume_from is not None and step == start_step
            if (not already_validated and (step > 0 or split_groups)
                    and (step == args.steps or step % interval == 0)):
                final_val_loss = evaluate(forward_model, val_batch, args.microbatch_size, device,
                                          summed_loss=split_groups)
                checkpoint = None
                if args.save_checkpoint and not diverged(final_val_loss):
                    dest = output / f"{run_id}.pt"
                    save_checkpoint(dest, run_id=run_id, step=step, val_loss=final_val_loss,
                                    training_seconds=training_seconds, **state)
                    checkpoint = str(dest)
                log.log_val(step, loss=final_val_loss,
                            ppl=math.exp(min(final_val_loss, 80)), training_seconds=training_seconds,
                            tokens_seen=step * args.batch_tokens, checkpoint=checkpoint)
                if not args.quiet:
                    print(f"  step {step}/{args.steps} val_loss={final_val_loss:.5f} "
                          f"training_seconds={training_seconds:.2f}", flush=True)
                    if checkpoint:
                        print(f"  checkpoint={checkpoint}", flush=True)
                if diverged(final_val_loss):
                    log.finish(completed=False, diverged=True, completed_steps=completed_steps,
                               training_seconds=training_seconds)
                    raise SystemExit(DIVERGED_EXIT)
            if step == args.steps:
                break
            step_metrics = set_learning_rates(optimizers, args, step, anchor=anchor)
            if args.optimizer.startswith("gnome"):
                radius = trust_region_at_step(args, step)
                beta1, beta2, shampoo = gnome_betas_at_step(args, step)
                for opt in optimizers:
                    if isinstance(opt, Gnome):
                        for group in opt.param_groups:
                            group["trust_radius"] = radius or None
                            if args.beta_ramp_steps is not None:
                                group["betas"] = (beta1, beta2)
                                group["shampoo_beta"] = shampoo
                if args.beta_ramp_steps is not None:
                    step_metrics.update(beta1=beta1, beta2=beta2, shampoo_beta=shampoo)
                step_metrics["trust_region"] = radius
            synchronize(device)
            started = time.perf_counter()
            loss = train_step(forward_model, optimizers, train.next_batch(), args, device, auxiliary_rng)
            synchronize(device)
            elapsed = time.perf_counter() - started
            training_seconds += elapsed
            completed_steps = step + 1
            if device.type == "cuda" and (args.gnome_head or args.aux_microbatch_size or args.aux_vocab_chunk_size):
                step_metrics["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
                step_metrics["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2**30
            log.log_train(completed_steps, loss=loss, **step_metrics,
                          tokens_seen=completed_steps * args.batch_tokens, step_seconds=elapsed,
                          training_seconds=training_seconds, tokens_per_second=args.batch_tokens / elapsed,
                          auxiliary_tokens_seen=completed_steps * args.aux_batch_size * args.seq_len if extra_pass else 0)
            if diverged(loss):
                log.finish(completed=False, diverged=True, completed_steps=completed_steps,
                           training_seconds=training_seconds)
                raise SystemExit(DIVERGED_EXIT)
            if not args.quiet and (completed_steps % args.log_every == 0 or completed_steps == args.steps):
                settings = " ".join(f"{key}={value:.3e}" for key, value in step_metrics.items()
                                    if key != "lr" or not split_groups)
                print(f"  step {completed_steps}/{args.steps} loss={loss:.5f} "
                      f"{settings} {elapsed:.2f}s", flush=True)
        path = log.finish(completed=True, completed_steps=completed_steps, final_val_loss=final_val_loss,
                          target_reached=final_val_loss < 3.28, training_seconds=training_seconds,
                          tokens_seen=completed_steps * args.batch_tokens, checkpoint=checkpoint)
    print(f"[{EXPERIMENT}] saved → {path}", flush=True)
    return Path(path)


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
