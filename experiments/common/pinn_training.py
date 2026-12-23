"""Training mechanics shared by the PINN benchmarks."""

import hashlib
import time
from contextlib import contextmanager

import torch

from experiments.baselines import SOAP
from experiments.baselines.ssbroyden import build_soap_phase
from experiments.common.run_log import RunLogger
from experiments.common.schedule import cosine_scheduler, current_lr
from gnome import Gnome


def build_optimizer(model, args):
    """Build the initial optimizer and schedule from the selected preset."""
    if args.optimizer == "soap+ssbroyden":
        return build_soap_phase(model, args)

    cfg = dict(lr=args.lr, weight_decay=args.weight_decay)
    if args.optimizer == "adamw":
        cfg.update(betas=(0.9, 0.999), eps=1e-8)
        opt = torch.optim.AdamW(model.parameters(), **cfg)
    else:
        cfg.update(
            betas=(args.beta1, args.beta2),
            shampoo_beta=args.beta2 if args.shampoo_beta is None else args.shampoo_beta,
            precondition_frequency=args.precondition_frequency,
            precondition_1d=True,
        )
        if args.optimizer == "gnome":
            cfg.update(loss="mse", eps=args.eps, basis_transport=args.basis_transport,
                       trust_radius=args.trust_region if args.trust_region > 0 else None)
            opt = Gnome(model.parameters(), **cfg)
        elif args.optimizer == "soap":
            cfg.update(eps=1e-8)
            opt = SOAP(model.parameters(), **cfg)
        else:
            raise ValueError(f"Unknown optimizer {args.optimizer!r}")

    scheduler = cosine_scheduler(opt, args.warmup_steps, args.steps, args.cosine_decay)
    cfg.update(warmup=args.warmup_steps, cosine_decay_floor=args.cosine_decay)
    return opt, cfg, scheduler


class RandomStream:
    """Isolate draws on the training device without changing PDE samplers."""

    def __init__(self, seed, name):
        # Keep named streams distinct even for consecutive experiment seeds.
        key = f"{seed}:{name}".encode()
        self.seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") % (2**63)
        self.states = {}

    @contextmanager
    def use(self, device):
        # Each process trains one model. Save the default generator because
        # existing samplers and Gnome draw directly on their tensors' device.
        backend = torch.random if device.type == "cpu" else getattr(torch, device.type)
        previous = backend.get_rng_state()
        try:
            if device.type in self.states:
                backend.set_rng_state(self.states[device.type])
            elif device.type == "cpu":
                torch.random.default_generator.manual_seed(self.seed)
            else:
                backend.manual_seed(self.seed)
            yield
        finally:
            self.states[device.type] = backend.get_rng_state()
            backend.set_rng_state(previous)


class PinnRun(RunLogger):
    """Own sampling streams, optimizer steps, and comparable per-run metrics."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.main = RandomStream(self.seed, "main")
        self.auxiliary = RandomStream(self.seed, "auxiliary")
        self.probes = RandomStream(self.seed, "probes")
        self.validation = RandomStream(self.seed, "validation")
        self.training_seconds = 0.0
        self.total_evaluations = 0
        self.total_aux_evaluations = 0

    def begin_step(self, step, opt, sampler, device):
        self.step_start = time.monotonic()
        self.phase = self.optimizer
        if self.optimizer == "soap+ssbroyden":
            self.phase = "soap" if step < sampler.soap_steps else "ssbroyden"
        self.lr = current_lr(opt)
        self.evaluations = self.aux_evaluations = 0
        if sampler.fixed_batch is None:
            with self.main.use(device):
                batch = sampler.batch(step)
        else:
            batch = sampler.fixed_batch
        if step == sampler.fixed_from_step:
            self.log("sampling", step=step, sampling="fixed")
        return batch

    def update(self, opt, scheduler, model, residual_fn, batch, aux_batch=None, partitions=None):
        """Evaluate one objective across all optimizers and count actual calls."""
        def objective():
            self.evaluations += 1
            return residual_fn(model, batch)

        def closure():
            opt.zero_grad()
            loss = objective().square().mean()
            loss.backward()
            return loss

        def main_closure():
            r = objective()
            return r, torch.zeros_like(r)

        def aux_closure():
            self.aux_evaluations += 1
            r = residual_fn(model, aux_batch)
            return r, torch.zeros_like(r)

        if self.phase == "gnome":
            with self.probes.use(next(model.parameters()).device):
                loss = opt.step(main_closure, aux_closure, surrogate_partition_sizes=partitions)
        elif self.phase == "ssbroyden":
            loss = opt.step(closure)
        else:
            loss = closure()
            opt.step()
        if scheduler is not None:
            scheduler.step()
        value = float(loss.detach()) if torch.is_tensor(loss) else float(loss)
        self.training_seconds += time.monotonic() - self.step_start
        self.total_evaluations += self.evaluations
        self.total_aux_evaluations += self.aux_evaluations
        return value

    def metrics(self):
        # Scimba exposes the starting trial LR, not its accepted Wolfe step.
        rate = "line_search_initial_lr" if self.phase == "ssbroyden" else "lr"
        return {
            "phase": self.phase, rate: self.lr,
            "training_seconds": self.training_seconds,
            "wall_time_seconds": time.monotonic() - self._start,
            "total_closure_evaluations": self.total_evaluations,
            "total_aux_evaluations": self.total_aux_evaluations,
        }

    def record_step(self, completed_steps, loss):
        self.log_train(completed_steps, loss=loss, train_loss=loss,
                       closure_evaluations=self.evaluations,
                       aux_evaluations=self.aux_evaluations, **self.metrics())

    def validation_batch(self, sampler, device):
        with self.validation.use(device):
            return sampler.draw()

    def log_val(self, step, *, avg_train_loss, val_loss, **metrics):
        super().log_val(step, loss=val_loss, val_loss=val_loss,
                        avg_train_loss=avg_train_loss, **self.metrics(), **metrics)

    def finish(self, completed=True, **summary):
        return super().finish(completed, training_seconds=self.training_seconds,
                              total_closure_evaluations=self.total_evaluations,
                              total_aux_evaluations=self.total_aux_evaluations, **summary)
