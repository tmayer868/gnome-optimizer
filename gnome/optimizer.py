"""Gnome: Gauss-Newton Optimizer via Matrix Eigen-decomposition.

Gnome uses the Kronecker eigenbasis from SOAP_ for a diagonal Gauss-Newton step.

1. **Curvature estimation.** Gnome uses auxiliary predictions to build a
   surrogate whose gradient outer product estimates the generalized
   Gauss-Newton (GGN) matrix. By default, Gnome uses surrogate gradients
   to build the Kronecker factors. With ``use_soap_basis=True``, it builds
   them from the main loss gradient. Both modes estimate diagonal curvature
   from squared surrogate gradients in the rotated basis.

2. **Damped update.** For a tensor with ``P`` entries, Gnome chooses a
   Levenberg-Marquardt damping value ``lambda >= eps`` to target
   ``||m / (v + lambda)||_2 <= trust_radius * sqrt(P)``. Here ``m`` and ``v``
   are the bias-corrected gradient and curvature averages in the rotated
   basis. By default Gnome clamps each rotated update coordinate to ``[-1, 1]``,
   rotates back, takes the learning-rate-scaled step, then applies
   decoupled weight decay.

Gnome supports five explicit loss types — chosen via the ``loss`` constructor
arg — so that the curvature scaling is unambiguous and reduction-independent:

  * ``loss='mse'`` — mean-squared error for regression. The intrinsic output
    Hessian is ``L''=2`` per element; the Rademacher surrogate is
    ``S = (sqrt(2) * eps * y_hat).sum() / sqrt(K)`` over the aux samples.
    Internally the main loss uses ``((y_hat - y)**2).sum() / B`` (sum over
    output dim, mean over batch).
  * ``loss='cce'`` — softmax cross-entropy for classification, Fisher
    sampling variant. The output Hessian is non-diagonal so the surrogate
    draws ``y_tilde ~ Categorical(softmax(y_hat))`` and uses
    ``F.cross_entropy(y_hat, y_tilde, reduction='sum') / sqrt(K)``.
    Internally the main loss uses ``F.cross_entropy(reduction='mean')``.
  * ``loss='cce_hutchinson'`` — same task and main loss as ``cce``, but a
    Rademacher Hutchinson factorization of the softmax Hessian
    ``H = diag(p) - p p^T = A A^T`` with ``A = diag(sqrt(p))(I - sqrt(p) sqrt(p)^T)``.
    Drawing ``R ~ Rademacher`` per (sample, class) and forming
    ``v = sqrt(p) ⊙ R - (sqrt(p)·R) · p`` gives ``E[v v^T] = H`` exactly,
    so ``S = <y_hat, detach(v)>.sum() / sqrt(K)`` estimates the same GGN
    as ``cce`` without a discrete label draw.
  * ``loss='bce_hutchinson'`` — binary cross-entropy with logits and a
    Rademacher Hutchinson factorization of its diagonal output Hessian.
    With ``p = sigmoid(logits)``, the detached probe is
    ``sqrt(p * (1 - p)) * R`` and the main loss is summed over output
    coordinates then averaged over the batch.
  * ``loss='relative_l2'`` — per-sample relative L2 smoothed at the
    dimensionless ``relative_l2_smoothing`` threshold. The dense output Hessian
    has an analytic square root applied to independent probes in linear time.
    Main and auxiliary targets must have finite, nonzero per-sample norms.

Because the optimizer owns both the loss and the surrogate, your two
closures just return ``(y_hat, y)`` for the main batch and the aux batch
respectively — no need to pick a reduction or write a per-loss helper.
The optimizer does not enforce disjoint batches. For example, split a
mini-batch into a main slice and a separate K-sample auxiliary slice::

    opt = Gnome(model.parameters(), lr=1e-3, loss='mse')

    for x, y in loader:
        perm = torch.randperm(x.shape[0])
        x_main, y_main = x[perm[K:]], y[perm[K:]]
        x_aux,  y_aux  = x[perm[:K]], y[perm[:K]]

        def main_closure(): return model(x_main), y_main
        def aux_closure():  return model(x_aux),  y_aux

        loss = opt.step(main_closure, aux_closure)

Each closure runs an independent forward. By default each backward releases
its graph immediately. Optional ``step(..., surrogate_partition_sizes=[...])``
splits the auxiliary batch into separate surrogates whose gradients are computed
in one batched autograd call using vmap. Curvature contributions
are summed without cross-partition outer products. The optimizer never writes
into ``p.grad``; gradients are obtained via ``torch.autograd.grad`` and applied
directly.

**Learning-rate schedules.** Gnome does not own a schedule. ``group["lr"]``
is read fresh on every step and multiplies the update *after* the
trust-region solve, so it scales step length linearly and any stock
``torch.optim.lr_scheduler`` drives Gnome exactly as it drives AdamW::

    opt = Gnome(model.parameters(), lr=1e-3, loss='mse')
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt,
        [torch.optim.lr_scheduler.LinearLR(opt, 0.01, 1.0, total_iters=200),
         torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total - 200)],
        milestones=[200],
    )

    for ...:
        opt.step(main_closure, aux_closure)
        sched.step()

On MSE the Gauss-Newton step self-anneals as the residual shrinks, so a
decay schedule is optional there in a way it is not for gradient-RMS
methods; a warmup is still usually worth having while the eigenbasis is
cold.

.. _SOAP: https://arxiv.org/abs/2409.11321
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from numbers import Integral
from typing import Callable, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch.optim.optimizer import Optimizer
import math
import random

from gnome.losses import (
    _relative_l2_terms,
    _validate_relative_l2_smoothing,
    relative_l2_loss,
)

ClosureReturn = Tuple[torch.Tensor, torch.Tensor]
MergeDims = Union[bool, str, Sequence[Sequence[int]]]


def _normalize_merge_dims(
    merge_dims: MergeDims,
) -> Union[bool, Tuple[Tuple[int, ...], ...]]:
    """Normalize the dimension-merging configuration.

    ``False`` disables merging, while ``True`` and ``"greedy"`` select the
    historical size-bounded greedy grouping. An explicit partition is a
    sequence of axis groups, for example ``((0,), (1,), (2, 3))`` for
    ``[O][I][HW]``. Explicit partitions must cover axes ``0..N-1`` exactly
    once; they apply only to N-dimensional tensors, leaving parameters of
    other ranks unmerged.
    """
    if merge_dims is False or merge_dims is None:
        return False
    if merge_dims is True or merge_dims == "greedy":
        return True
    if isinstance(merge_dims, str):
        raise ValueError(
            f"Invalid merge_dims mode {merge_dims!r}; expected False, True, "
            "'greedy', or an explicit axis partition"
        )

    try:
        partition = tuple(tuple(group) for group in merge_dims)
    except TypeError as exc:
        raise ValueError(
            "merge_dims partition must be a sequence of non-empty axis groups"
        ) from exc
    if not partition or any(not group for group in partition):
        raise ValueError("merge_dims partition groups must be non-empty")

    axes = tuple(axis for group in partition for axis in group)
    if any(not isinstance(axis, int) or isinstance(axis, bool) for axis in axes):
        raise ValueError("merge_dims partition axes must be integers")
    if sorted(axes) != list(range(len(axes))):
        raise ValueError(
            "merge_dims partition must cover axes 0..N-1 exactly once; "
            f"got {partition}"
        )
    return partition


def _prefer_cpu(t: torch.Tensor) -> bool:
    """True if ``t`` lives on a backend whose linalg kernels are slower than
    a CPU round-trip. MPS qr/eigh are either unimplemented or much slower
    than running on CPU and copying back, so we route them through CPU.
    """
    return t.device.type == "mps"


def _trust_l2_norm(t: torch.Tensor) -> torch.Tensor:
    # MPS vector_norm is particularly slow on large, high-rank tensors.
    # Keep the native reduction for other backends and low-precision inputs.
    if t.device.type == "mps" and t.dtype == torch.float32:
        return t.square().sum().sqrt()
    return t.norm()


def _rademacher_like(t: torch.Tensor) -> torch.Tensor:
    """Independent ±1 Rademacher samples, same shape/dtype/device as ``t``.

    Uses ``rand_like(...) < 0.5`` rather than ``empty_like(...).bernoulli_(0.5)``
    because the in-place Bernoulli kernel on MPS crashes with
    "MPSGraph encodeToCommandBuffer ... Method cache corrupted" on large
    tensors (~10M+ elements), which the CCE-Hutchinson surrogate hits with
    LM-scale vocabularies. ``rand_like`` + comparison goes through a
    different, stable MPS kernel.
    """
    return (torch.rand_like(t) < 0.5).to(t.dtype).mul_(2.0).sub_(1.0)


@dataclass(frozen=True)
class HutchinsonBatch:
    """One CCE-Hutchinson probe split over independent forward/backward passes.

    Each closure returns (2D logits, targets). num_rows counts all logit rows
    across the closures (tokens for a language model). vocab_chunk_size
    bounds the temporary sign and projection tensors.
    """

    closures: Sequence[Callable[[], ClosureReturn]]
    num_rows: int
    vocab_chunk_size: Optional[int] = None

    def __post_init__(self):
        if not self.closures or self.num_rows <= 0:
            raise ValueError("HutchinsonBatch requires closures and a positive num_rows")
        if self.vocab_chunk_size is not None and self.vocab_chunk_size <= 0:
            raise ValueError("vocab_chunk_size must be positive")

    @torch.no_grad()
    def _probe(self, logits):
        # Reuse the full softmax buffer as the VJP seed. Both the softmax
        # and projection coefficient must span the entire vocabulary.
        v = F.softmax(logits, dim=-1)
        chunks = v.split(self.vocab_chunk_size or v.size(-1), dim=-1)
        for block in chunks:
            block.sqrt_().mul_(_rademacher_like(block))
        c = v.sum(dim=-1, keepdim=True)
        for block in chunks:
            # Squaring the signed square root recovers p without storing it.
            block.addcmul_(c, block.square(), value=-1)
        return v.mul_(self.num_rows ** -0.5)

    @torch.enable_grad()
    def _accumulate(self, closure, params, accumulated):
        logits, _ = closure()
        if logits.ndim != 2:
            raise ValueError("HutchinsonBatch requires logits shaped [rows, classes]")
        grads = torch.autograd.grad(logits, params, grad_outputs=self._probe(logits),
                                    allow_unused=True)
        # Sum before forming any outer products or rotated squares.
        # This keeps the cross terms of a single full-batch probe.
        for buf, grad in zip(accumulated, grads):
            if grad is None:
                continue
            if buf:
                buf[0].add_(grad)
            else:
                # A VJP can return a shared or expanded view.
                buf.append(grad.clone() if len(self.closures) > 1 else grad)
        return logits.shape[0]

    def _gradients(self, params):
        accumulated = [[] for _ in params]
        rows = sum(self._accumulate(closure, params, accumulated) for closure in self.closures)
        if rows != self.num_rows:
            raise ValueError(f"Expected {self.num_rows} auxiliary rows, got {rows}")
        return accumulated


def _linalg_work_dtype(t: torch.Tensor) -> torch.dtype:
    """Internal precision for preconditioner factors and decompositions.

    Half and bfloat16 inputs are promoted to float32 because PyTorch's
    decomposition support and numerical accuracy are poor at those dtypes.
    Float64 is deliberately preserved: casting a double-precision run to
    float32 here computes a low-precision eigenbasis and merely relabels it as
    float64 when it is cast back, defeating the purpose of the double run.
    """
    return torch.float64 if t.dtype == torch.float64 else torch.float32


def _eigh_safe(M: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``torch.linalg.eigh`` with CPU routing for MPS and relative jitter.

    On MPS ``eigh`` is not implemented and would error; on CUDA/CPU it runs
    natively. A small relative jitter keeps rank-deficient factors
    numerically tractable.
    """
    work_dtype = _linalg_work_dtype(M)
    M_f = M.to(dtype=work_dtype)
    n = M_f.shape[0]
    scale = M_f.diag().abs().mean().clamp(min=1.0)
    jitter = 1e-6 * scale
    eye = torch.eye(n, device=M_f.device, dtype=M_f.dtype)
    M_j = M_f + jitter * eye
    try:
        if _prefer_cpu(M_j):
            evals_cpu, evecs_cpu = torch.linalg.eigh(M_j.cpu())
            evals = evals_cpu.to(M_f.device)
            evecs = evecs_cpu.to(M_f.device)
        else:
            evals, evecs = torch.linalg.eigh(M_j)
    except Exception:
        evals = torch.ones(n, device=M_f.device, dtype=M_f.dtype)
        evecs = eye
    return evals, evecs


class Gnome(Optimizer):
    """Gnome: Gauss-Newton Optimizer via Matrix Eigen-decomposition.

    Gnome estimates diagonal curvature in a SOAP-style Kronecker eigenbasis.
    The first step for each parameter builds its basis without updating the
    parameter. Later steps divide the bias-corrected gradient average by the
    damped curvature average, then optionally clamp each rotated coordinate
    to the configured limit before rotating back.

    Args:
        params: Iterable of parameters or parameter groups.
            Shared/tied parameters must appear only once.
        lr: Learning rate.
        betas: ``(beta1, beta2)`` for the gradient and curvature EMAs in
            the rotated basis.
        shampoo_beta: EMA decay for the Kronecker factors L and R. If
            negative, ``betas[1]`` is used.
        eps: Minimum damping added to the bias-corrected curvature.
            With the trust region disabled, this is the full damping value.
        weight_decay: Decoupled weight decay coefficient. After the update,
            the parameter is multiplied by ``1 - lr * weight_decay`` when
            weight decay is positive.
        coordinate_clip: Clamp each coordinate of the damped update in the
            eigenbasis before rotating back. Defaults to True. Independent
            of the damping solve and global gradient clipping.
        coordinate_clip_limit: Positive magnitude bound for the coordinate
            clamp. Defaults to 1.0 and is unused when coordinate_clip is False.
        hyperball: For nonzero matrix weights, rescale the damped
            direction to the weight norm before applying the learning rate,
            then restore the original norm. The trust radius controls the
            direction before this rescaling. Requires zero weight decay.
        norm_free: If True, sum the squared rotated surrogate gradients
            across partitions and divide by the L2 norm of that sum
            (floored at ``1e-30``) before updating each tensor's curvature
            EMA. This changes the curvature scale. Default False.
        precondition_frequency: Steps between eigenbasis refreshes.
        use_soap_basis: If True, initialize and update the Kronecker basis
            factors from the main loss gradient instead of the surrogate.
            Uses the accumulated, optionally clipped main gradient. The
            rotated curvature EMA still uses the surrogate gradient, so this
            changes only the basis source. Default False; can be overridden
            per parameter group and is saved in optimizer checkpoints.
        basis_transport: How EMA coordinates follow basis updates. "overlap"
            transports curvature with squared overlaps and momentum with
            unsquared overlaps. "soap" uses the previous SOAP-style curvature
            permutation and momentum projection. Default "overlap". Independent
            of use_soap_basis; saved per parameter group in checkpoints.
        max_precond_dim: Modes larger than this are skipped (no Kronecker
            factor maintained along that dimension).
        trust_radius: Target upper bound on the RMS update per tensor,
            before learning-rate scaling and weight decay. For a tensor
            with ``P = p.numel()`` entries, the damping solver targets
            ``||m / (v + lambda)||_2 <= trust_radius * sqrt(P)``.
            The budget depends only on tensor size. The coordinate clamp
            can only reduce the norm, and the orthonormal rotation preserves
            it. Pass ``None`` to use ``lambda = eps`` and skip the solve.
            The coordinate clamp still applies if enabled.
        max_grad_norm: If not None, clip the global L2 norm of the main
            gradient (across all parameters, à la
            ``torch.nn.utils.clip_grad_norm_``) to this value each step before
            it enters the update. Applies only to the main loss gradient, not
            the curvature surrogate. Default None; the ``trust_radius`` region
            is the usual safeguard, but a global norm clip can help on steps
            where the raw gradient spikes.
        relative_l2_smoothing: Positive dimensionless smoothing threshold for
            ``loss="relative_l2"``. Default ``1e-4``; independent of ``eps``.
            The per-sample objective is ``sqrt(relative_error**2 + tau**2) - tau``.
        loss: One of ``"relative_l2"`` (smoothed per-sample relative L2),
            ``"mse"`` (mean-squared error for regression),
            ``"bce_hutchinson"`` (binary cross-entropy with logits and a
            Rademacher Hutchinson factorization of the diagonal output
            Hessian),
            ``"cce"`` (softmax cross-entropy with Fisher-sampling surrogate),
            or ``"cce_hutchinson"`` (softmax cross-entropy with a Rademacher
            Hutchinson factorization of the output Hessian; same main loss
            as ``"cce"``, different surrogate). The optimizer constructs
            both the main loss and the surrogate internally so that the
            scaling is consistent; the user's closure only needs to return
            ``(y_hat, y)``.
        merge_dims: Dimension grouping used before forming Kronecker factors.
            ``False`` (default) leaves every tensor axis separate. ``True`` or
            ``"greedy"`` uses the historical greedy grouping, combining
            contiguous axes until the next product would exceed
            ``max_precond_dim``. An explicit partition such as
            ``((0,), (1,), (2, 3))`` gives a convolution weight the grouping
            ``[O][I][HW]``. A partition covering N axes applies only to
            N-dimensional parameters; parameters of other ranks stay
            unmerged. For ``channels_last``, explicit axis numbers refer to
            the internally normalized channels-first order.
        precondition_1d: Build a Kronecker factor for 1D parameters as well.
        data_format: ``"channels_first"`` or ``"channels_last"`` for the
            ``merge_dims`` layout convention.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        shampoo_beta: float = 0.95,
        eps: float = 1e-4,
        weight_decay: float = 0.01,
        precondition_frequency: int = 10,
        max_precond_dim: int = 10000,
        max_grad_norm: Optional[float] = None,
        trust_radius: Optional[float] = 1.0,
        norm_free: bool = False,
        loss: str = "mse",
        merge_dims: MergeDims = False,
        precondition_1d: bool = False,
        data_format: str = "channels_first",
        use_soap_basis: bool = False,
        basis_transport: str = "overlap",
        relative_l2_smoothing: float = 1e-4,
        hyperball: bool = False,
        coordinate_clip: bool = True,
        coordinate_clip_limit: float = 1.0,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")
        if eps < 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        if max_grad_norm is not None and max_grad_norm <= 0.0:
            raise ValueError(f"Invalid max_grad_norm: {max_grad_norm}")
        if trust_radius is not None and trust_radius <= 0.0:
            raise ValueError(f"Invalid trust_radius: {trust_radius}")
        _validate_relative_l2_smoothing(relative_l2_smoothing)
        if loss not in ("mse", "bce_hutchinson", "cce", "cce_hutchinson", "relative_l2"):
            raise ValueError(
                f"Invalid loss mode: {loss!r}; "
                f"expected 'mse', 'bce_hutchinson', 'cce', "
                "'cce_hutchinson', or 'relative_l2'."
            )
        if data_format not in ("channels_first", "channels_last"):
            raise ValueError(f"Invalid data_format: {data_format!r}")
        merge_dims = _normalize_merge_dims(merge_dims)

        defaults = dict(
            lr=lr,
            betas=betas,
            shampoo_beta=shampoo_beta,
            eps=eps,
            weight_decay=weight_decay,
            precondition_frequency=precondition_frequency,
            max_precond_dim=max_precond_dim,
            merge_dims=merge_dims,
            precondition_1d=precondition_1d,
            trust_radius=trust_radius,
            use_soap_basis=use_soap_basis,
            basis_transport=basis_transport,
            hyperball=hyperball,
            coordinate_clip=coordinate_clip,
            coordinate_clip_limit=coordinate_clip_limit,
        )
        super().__init__(params, defaults)
        self._data_format = data_format
        self._loss_mode = loss
        self._relative_l2_smoothing = relative_l2_smoothing
        # Global (all-parameter) main-gradient norm clip; None disables it.
        self._max_grad_norm = max_grad_norm
        # Normalize each tensor's aggregate curvature contribution once per step.
        self._norm_free = norm_free
        # Global step counter: one increment per step() call, regardless of how
        # many micro-batch closures it was given. Distinct from the per-tensor
        # state["step"], which lags it by one (the first step builds the
        # eigenbasis and returns without updating).
        self._step_count = 0

    @staticmethod
    def _validate_param_group(group: dict) -> None:
        if not isinstance(group["coordinate_clip"], bool):
            raise ValueError("coordinate_clip must be a bool")
        limit = group["coordinate_clip_limit"]
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("coordinate_clip_limit must be finite and positive")
        if not isinstance(group["hyperball"], bool):
            raise ValueError("hyperball must be a bool")
        if group["hyperball"] and group["weight_decay"] != 0:
            raise ValueError("Hyperball groups require weight_decay=0")
        if group["basis_transport"] not in ("overlap", "soap"):
            raise ValueError("basis_transport must be 'overlap' or 'soap'")
        if not isinstance(group["use_soap_basis"], bool):
            raise ValueError("use_soap_basis must be a bool")
        # Accept old all-Gnome groups without retaining the removed selector.
        if group.pop("update_rule", "gnome") != "gnome":
            raise ValueError("Gnome no longer supports alternate update rules")

    def add_param_group(self, param_group: dict) -> None:
        group = {**self.defaults, **param_group}
        self._validate_param_group(group)
        params = group["params"]
        if isinstance(params, torch.Tensor):
            params = [params]
        elif isinstance(params, set):
            raise TypeError("Optimizer parameters must have a deterministic order, not a set")
        else:
            params = list(params)
        # PyTorch rejects overlap across groups, but only warns about repeats
        # within one group. A tensor must never receive two updates here.
        tensors = [p[1] if isinstance(p, tuple) else p for p in params]
        if group["hyperball"] and any(p.ndim != 2 for p in tensors):
            raise ValueError("Hyperball groups require matrix parameters")
        if len({id(p) for p in tensors}) != len(tensors):
            raise ValueError("A parameter may appear only once in an optimizer group")
        group["params"] = params
        super().add_param_group(group)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    @torch.no_grad()
    def get_diagnostics(
        self,
        metrics: Optional[Sequence[Callable[[dict], dict]]] = None,
        *,
        params: Optional[Sequence[int]] = None,
    ) -> list[dict]:
        """Read per-parameter state without changing the optimizer.

        Returns records with step, param index, shape, numel, lr, and eps.
        By default, each record also contains lam: the stored damping from
        the last update, or None before the first update. Parameters without
        initialized state are omitted. Indices follow trainable parameter order.

        metrics is a sequence of callables receiving a context with p, state,
        group, step, and param. Each returns a dictionary of named scalar
        tensors or Python scalars. Pass [] for metadata only. Callables must
        treat the context as read-only. Tensor results are detached and
        converted to Python values for logging.

        params optionally selects parameter indices before metrics run.
        Scheduling and writing the returned records belong to the caller.
        No temporary update tensors are retained for diagnostics.
        """
        from gnome.diagnostics import lm_damping

        metrics = (lm_damping,) if metrics is None else tuple(metrics)
        if any(not callable(metric) for metric in metrics):
            raise TypeError("diagnostics metrics must be callable")
        selected = None if params is None else set(params)
        records = []
        idx = 0
        for group in self.param_groups:
            for p in group["params"]:
                if not p.requires_grad:
                    continue
                param_idx = idx
                idx += 1
                state = self.state.get(p)
                if not state or (selected is not None and param_idx not in selected):
                    continue
                context = dict(p=p, state=state, group=group,
                               step=self._step_count, param=param_idx)
                record = dict(step=self._step_count, param=param_idx,
                              shape=tuple(p.shape), numel=p.numel(),
                              lr=group["lr"], eps=group["eps"])
                for metric in metrics:
                    values = metric(context)
                    if not isinstance(values, dict):
                        raise TypeError("diagnostics metrics must return dictionaries")
                    for name, value in values.items():
                        if name in record:
                            raise ValueError(f"Duplicate diagnostics field: {name!r}")
                        if torch.is_tensor(value):
                            if value.ndim != 0:
                                raise ValueError(f"Diagnostics field {name!r} must be scalar")
                            value = value.detach().item()
                        elif value is not None and not isinstance(value, (bool, int, float)):
                            raise TypeError(f"Diagnostics field {name!r} must be scalar")
                        record[name] = value
                records.append(record)
        return records

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def state_dict(self) -> dict:
        """``Optimizer.state_dict`` plus Gnome's optimizer-level counters.

        ``_step_count`` is a plain instance attribute rather than per-parameter
        state, so the base implementation would silently drop it and a resumed
        run would restart the counter from zero.
        """
        sd = super().state_dict()
        sd["gnome"] = {"step_count": self._step_count,
                       "loss": self._loss_mode,
                       "relative_l2_smoothing": self._relative_l2_smoothing}
        return sd

    def load_state_dict(self, state_dict: dict) -> None:
        extra = state_dict.get("gnome")
        if extra is not None:
            # Hand the base implementation only the keys it knows about.
            state_dict = {k: v for k, v in state_dict.items() if k != "gnome"}
        # Legacy checkpoints use Gnome groups and a surrogate-derived basis.
        state_dict = dict(state_dict)
        state_dict["param_groups"] = [
            # Accept checkpoints written with the original misspelled option.
            {"basis_transport": self.defaults["basis_transport"],
             "hyperball": False,
             "coordinate_clip": True,
             "coordinate_clip_limit": 1.0,
             "use_soap_basis": group.get("use_soap_basi", False),
             **{key: value for key, value in group.items() if key != "use_soap_basi"}}
            for group in state_dict["param_groups"]
        ]
        for group in state_dict["param_groups"]:
            self._validate_param_group(group)
        super().load_state_dict(state_dict)
        if extra is not None:
            self._step_count = int(extra["step_count"])
            self._loss_mode = extra.get("loss", self._loss_mode)
            self._relative_l2_smoothing = extra.get("relative_l2_smoothing", self._relative_l2_smoothing)

    # ------------------------------------------------------------------
    # SOAP machinery: dim merging, Kronecker factor maintenance, projection
    # ------------------------------------------------------------------

    def _reshape_for_preconditioner(
        self,
        tensor: torch.Tensor,
        max_precond_dim: int,
        merge_dims: MergeDims,
    ) -> Tuple[torch.Tensor, dict]:
        """Group tensor axes and return metadata needed to undo the reshape."""
        spec = _normalize_merge_dims(merge_dims)
        original_shape = tuple(tensor.shape)
        identity_meta = {
            "applied": False,
            "original_shape": original_shape,
        }
        if spec is False:
            return tensor, identity_meta

        # An explicit N-axis partition is intended for N-dimensional
        # parameters (for example conv kernels) and leaves other parameter
        # ranks alone. This lets one optimizer group conv weights without
        # accidentally flattening its Linear weights.
        if spec is not True:
            partition_rank = sum(len(group) for group in spec)
            if tensor.dim() != partition_rank:
                return tensor, identity_meta

        channels_last = self._data_format == "channels_last" and tensor.dim() == 4
        if channels_last:
            tensor = tensor.permute(0, 3, 1, 2)
        canonical_shape = tuple(tensor.shape)

        if spec is True:
            merged_sizes = []
            current_size = 1
            for size in canonical_shape:
                next_size = current_size * size
                if next_size > max_precond_dim:
                    if current_size > 1:
                        merged_sizes.append(current_size)
                        current_size = size
                    else:
                        merged_sizes.append(size)
                        current_size = 1
                else:
                    current_size = next_size
            if current_size > 1 or not merged_sizes:
                merged_sizes.append(current_size)
            axis_order = tuple(range(tensor.dim()))
            merged_shape = tuple(merged_sizes)
        else:
            partition = spec
            axis_order = tuple(axis for group in partition for axis in group)
            if axis_order != tuple(range(tensor.dim())):
                tensor = tensor.permute(axis_order)
            merged_shape = tuple(
                math.prod(canonical_shape[axis] for axis in group)
                for group in partition
            )
        metadata = {
            "applied": True,
            "original_shape": original_shape,
            "canonical_shape": canonical_shape,
            "axis_order": axis_order,
            "channels_last": channels_last,
        }
        return tensor.reshape(merged_shape), metadata

    def _restore_merged_dims(
        self,
        tensor: torch.Tensor,
        metadata: dict,
    ) -> torch.Tensor:
        """Undo :meth:`_reshape_for_preconditioner`, including axis permutation."""
        if not metadata["applied"]:
            return tensor

        canonical_shape = metadata["canonical_shape"]
        axis_order = metadata["axis_order"]
        permuted_shape = tuple(canonical_shape[axis] for axis in axis_order)
        tensor = tensor.reshape(permuted_shape)

        if axis_order != tuple(range(len(axis_order))):
            inverse_order = [0] * len(axis_order)
            for current_axis, original_axis in enumerate(axis_order):
                inverse_order[original_axis] = current_axis
            tensor = tensor.permute(inverse_order)
        if metadata["channels_last"]:
            tensor = tensor.permute(0, 2, 3, 1)
        return tensor.reshape(metadata["original_shape"])

    def _merge_dims(
        self,
        grad: torch.Tensor,
        max_precond_dim: int,
        merge_dims: MergeDims = True,
    ) -> torch.Tensor:
        """Return the grouped view; ``True`` preserves historical greedy behavior."""
        return self._reshape_for_preconditioner(
            grad, max_precond_dim, merge_dims
        )[0]

    def _init_preconditioner(
        self,
        grad: torch.Tensor,
        state: dict,
        precondition_frequency: int,
        shampoo_beta: float,
        max_precond_dim: int,
        precondition_1d: bool,
        merge_dims: MergeDims,
    ) -> None:
        state["GG"] = []
        # Keep the factors in the same precision used by eigh/QR: float64 for
        # a double run, otherwise float32 (including half/bfloat16 models).
        factor_dtype = _linalg_work_dtype(grad)
        if grad.dim() == 1:
            if not precondition_1d or grad.shape[0] > max_precond_dim:
                state["GG"].append([])
            else:
                state["GG"].append(
                    torch.zeros(
                        grad.shape[0], grad.shape[0],
                        device=grad.device, dtype=factor_dtype,
                    )
                )
        else:
            ref = (
                self._merge_dims(grad, max_precond_dim, merge_dims)
                if merge_dims else grad
            )
            for sh in ref.shape:
                if sh > max_precond_dim:
                    state["GG"].append([])
                else:
                    state["GG"].append(torch.zeros(
                        sh, sh, device=grad.device, dtype=factor_dtype,
                    ))

        state["Q"] = None
        state["precondition_frequency"] = precondition_frequency
        state["shampoo_beta"] = shampoo_beta

    def _project(
        self,
        grad: torch.Tensor,
        state: dict,
        merge_dims: MergeDims,
        max_precond_dim: int,
    ) -> torch.Tensor:
        if merge_dims:
            grad, merge_metadata = self._reshape_for_preconditioner(
                grad, max_precond_dim, merge_dims
            )
        for mat in state["Q"]:
            if len(mat) > 0:
                # Q is stored in the decomposition's working precision
                # (float64 for double runs, otherwise float32). Align it to
                # grad's dtype so the projection is accepted for half models.
                grad = torch.tensordot(grad, mat.to(grad.dtype), dims=[[0], [0]])
            else:
                permute_order = list(range(1, len(grad.shape))) + [0]
                grad = grad.permute(permute_order)
        if merge_dims:
            grad = self._restore_merged_dims(grad, merge_metadata)
        return grad

    def _project_back(
        self,
        grad: torch.Tensor,
        state: dict,
        merge_dims: MergeDims,
        max_precond_dim: int,
    ) -> torch.Tensor:
        if merge_dims:
            grad, merge_metadata = self._reshape_for_preconditioner(
                grad, max_precond_dim, merge_dims
            )
        for mat in state["Q"]:
            if len(mat) > 0:
                grad = torch.tensordot(grad, mat.to(grad.dtype), dims=[[0], [1]])
            else:
                permute_order = list(range(1, len(grad.shape))) + [0]
                grad = grad.permute(permute_order)
        if merge_dims:
            grad = self._restore_merged_dims(grad, merge_metadata)
        return grad

    def _update_preconditioner(
        self,
        G_s: Union[torch.Tensor, Sequence[torch.Tensor]],
        state: dict,
        max_precond_dim: int,
        merge_dims: MergeDims,
        precondition_1d: bool,
        basis_transport: str = "overlap",
    ) -> None:
        """Update factors once from the sum of basis-gradient outer products.

        Multiple surrogate gradients contribute separately, without cross
        terms. With use_soap_basis, the input is just the main gradient.
        Refresh the eigenbasis Q on the usual per-step schedule.

        On basis refresh, transport the gradient EMA with basis overlaps and
        the diagonal curvature EMA with squared overlaps. Between refreshes
        both EMAs stay in the current basis. The "soap" policy instead retains
        the previous permutation-only curvature handling and momentum round trip.
        """
        if basis_transport == "soap" and state["Q"] is not None:
            state["grad_m"] = self._project_back(
                state["grad_m"], state,
                merge_dims=merge_dims, max_precond_dim=max_precond_dim,
            )

        gradients = [G_s] if isinstance(G_s, torch.Tensor) else G_s
        if gradients[0].dim() == 1:
            if precondition_1d and gradients[0].shape[0] <= max_precond_dim:
                gg = state["GG"][0]
                # GG uses the preconditioner's working precision (float64 for
                # double runs, otherwise float32, matching _eigh_safe). Cast
                # the contribution to that dtype before accumulating it.
                outer = None
                for grad in gradients:
                    contribution = (grad.unsqueeze(1) @ grad.unsqueeze(0)).to(gg.dtype)
                    outer = contribution if outer is None else outer.add_(contribution)
                gg.lerp_(outer, 1 - state["shampoo_beta"])
        else:
            refs = [
                self._merge_dims(grad, max_precond_dim, merge_dims)
                if merge_dims else grad
                for grad in gradients
            ]
            for idx, sh in enumerate(refs[0].shape):
                if sh <= max_precond_dim:
                    gg = state["GG"][idx]
                    outer = None
                    for ref in refs:
                        contribution = torch.tensordot(
                            ref, ref,
                            dims=[
                                [*chain(range(idx), range(idx + 1, len(ref.shape)))]
                            ] * 2,
                        ).to(gg.dtype)
                        outer = contribution if outer is None else outer.add_(contribution)
                    gg.lerp_(outer, 1 - state["shampoo_beta"])

        if state["Q"] is None:
            state["Q"] = self._eigvecs_descending(state["GG"])
        elif state["step"] > 0 and state["step"] % state["precondition_frequency"] == 0:
            self._qr_refresh_eigenbasis(state, max_precond_dim, merge_dims, basis_transport)

        if basis_transport == "soap" and state["step"] > 0:
            state["grad_m"] = self._project(
                state["grad_m"], state,
                merge_dims=merge_dims, max_precond_dim=max_precond_dim,
            )

    def _eigvecs_descending(self, mats):
        """Initial eigenvector matrices via full ``eigh``, sorted descending.

        Used once per parameter when the eigenbasis is built for the first
        time. Subsequent refreshes use ``_qr_refresh_eigenbasis`` (cheaper).
        """
        out = []
        for m in mats:
            if len(m) == 0:
                out.append([])
                continue
            _, Q = _eigh_safe(m.data)
            Q = torch.flip(Q, [1])
            if m.data.dtype != torch.float:
                Q = Q.to(dtype=m.data.dtype)
            out.append(Q)
        return out

    def _qr_refresh_eigenbasis(
        self,
        state: dict,
        max_precond_dim: int,
        merge_dims: MergeDims,
        basis_transport: str = "overlap",
    ) -> None:
        """Incrementally refresh the eigenbasis via one power iteration + QR.

        Equivalent to one step of subspace iteration on each Kronecker
        factor ``GG[idx]`` starting from the current ``Q[idx]``: estimate
        eigenvalues from the Rayleigh diagonal ``diag(Q^T GG Q)``, sort
        descending, do ``power = GG @ Q``, then QR-orthonormalize. Converges
        to the true eigenbasis over multiple refresh cycles, but each
        refresh is far cheaper than a full ``eigh`` — and avoids the
        CPU↔MPS bounce that ``eigh`` requires on Apple Silicon.

        Transport each EMA along every refreshed tensor axis. For an overlap
        C = Q_new.T @ Q_old, the gradient EMA uses C and the diagonal curvature
        EMA uses C.square(). This assumes historical coordinates were
        uncorrelated in the old basis, preserves nonnegativity and total
        curvature mass, and includes eigenvector permutations and sign flips.
        No separate permutation of the curvature EMA is applied in overlap
        mode. In soap mode, only reorder curvature coordinates; momentum
        projection is handled by _update_preconditioner.
        """
        precond_list = state["GG"]
        orth_list = state["Q"]
        grad_m, gnd_m = state["grad_m"], state["gnd_m"]
        grad_dtype, gnd_dtype = grad_m.dtype, gnd_m.dtype
        if merge_dims:
            grad_m, merge_metadata = self._reshape_for_preconditioner(
                grad_m, max_precond_dim, merge_dims
            )
            gnd_m, _ = self._reshape_for_preconditioner(
                gnd_m, max_precond_dim, merge_dims
            )

        new_Q = []
        for ind, (m, o) in enumerate(zip(precond_list, orth_list)):
            if len(m) == 0 or len(o) == 0:
                new_Q.append([])
                continue
            work_dtype = _linalg_work_dtype(m)
            m_f = m.data.to(dtype=work_dtype)
            o_f = o.to(dtype=work_dtype)

            est_eig = torch.diag(o_f.T @ m_f @ o_f)
            sort_idx = torch.argsort(est_eig, descending=True)
            power_iter = m_f @ o_f[:, sort_idx]

            if _prefer_cpu(power_iter):
                Q_cpu, _ = torch.linalg.qr(power_iter.cpu())
                Q = Q_cpu.to(power_iter.device)
            else:
                Q, _ = torch.linalg.qr(power_iter)

            if m.data.dtype != torch.float:
                Q = Q.to(dtype=m.data.dtype)
            new_Q.append(Q)

            if basis_transport == "soap":
                gnd_m = gnd_m.index_select(ind, sort_idx)
            else:
                # Contract the old coordinate with the overlap's old-basis axis,
                # then put the new coordinate back in the same tensor position.
                overlap = Q.to(work_dtype).T @ o_f
                grad_m = torch.tensordot(
                    overlap, grad_m.to(work_dtype), dims=([1], [ind])
                ).movedim(0, ind)
                gnd_m = torch.tensordot(
                    overlap.square(), gnd_m.to(work_dtype), dims=([1], [ind])
                ).movedim(0, ind)

        if merge_dims:
            grad_m = self._restore_merged_dims(grad_m, merge_metadata)
            gnd_m = self._restore_merged_dims(gnd_m, merge_metadata)

        state["grad_m"] = grad_m.to(grad_dtype)
        state["gnd_m"] = gnd_m.to(gnd_dtype)
        state["Q"] = new_Q

    # ------------------------------------------------------------------
    # Loss + surrogate construction
    # ------------------------------------------------------------------

    _SQRT_TWO = 2.0 ** 0.5

    def _compute_loss(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute the main loss with a fixed reduction so the main gradient
        scale matches the surrogate's intrinsic scale.

        MSE: ``((y_hat - y) ** 2).sum() / B`` — sum over output dim, mean
        over batch. Equivalent to ``F.mse_loss(reduction='sum') / B``.

        BCE-Hutchinson: ``binary_cross_entropy_with_logits(..., sum) / B``.

        CCE: ``F.cross_entropy(y_hat, y, reduction='mean')``.

        Relative L2: mean of ``sqrt((||r||/||y||)**2 + tau**2) - tau``
        over samples, flattening every non-batch output axis.
        """
        if self._loss_mode == "relative_l2":
            return relative_l2_loss(y_hat, y, self._relative_l2_smoothing)
        if self._loss_mode == "mse":
            return ((y_hat - y) ** 2).sum() / y_hat.shape[0]
        if self._loss_mode == "bce_hutchinson":
            return F.binary_cross_entropy_with_logits(
                y_hat, y, reduction="sum"
            ) / y_hat.shape[0]
        # cce, cce_hutchinson — both train against the same CCE main loss;
        # only the surrogate construction differs between them.
        return F.cross_entropy(y_hat, y, reduction="mean")

    def _build_surrogate(
        self,
        y_hat: torch.Tensor,
        aux_idx: torch.Tensor,
        *,
        normalization_size: Optional[int] = None,
        target: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return a scalar surrogate whose gradient outer product estimates the GGN.

        The expected outer product is ``sum_i J_i^T H_i J_i / K`` over the
        selected rows, where ``H_i`` is the loss Hessian in output space.
        Each surrogate is divided by ``sqrt(K)``. For a partition, pass the
        full auxiliary batch size as ``normalization_size`` so the partition
        contributions sum to the full estimate in expectation.

        Relative L2: use the auxiliary targets to normalize each residual.
        Apply the smoothed loss's Hessian square root to a Rademacher probe
        without forming the dense matrix, then take the inner product of
        the detached result with the prediction.

        MSE: the intrinsic output Hessian is ``L'' = 2`` per element, so
        ``S = (sqrt(2) · eps · y_hat[aux_idx]).sum() / sqrt(K)`` with
        Rademacher signs ``eps``.

        CCE: Fisher sampling — draw ``y_tilde ~ Categorical(softmax(y_hat))``
        per aux sample and use ``F.cross_entropy(y_hat[aux_idx], y_tilde,
        reduction='sum') / sqrt(K)``. The sampled logit gradient
        ``softmax(z) - onehot(y_tilde)`` has mean zero and covariance
        equal to the softmax cross-entropy Hessian.

        CCE-Hutchinson: Rademacher-based factorization of the softmax
        Hessian ``H = diag(p) - p p^T``. Writing ``H = A A^T`` with
        ``A = diag(sqrt(p)) (I - sqrt(p) sqrt(p)^T)`` and drawing Rademacher
        ``R`` per (sample, class), the vector
        ``v = sqrt(p) ⊙ R - (sqrt(p)·R) · p`` satisfies ``E[v v^T] = H``,
        and ``S = <logits, detach(v)>.sum() / sqrt(K)`` estimates the same
        GGN as the Fisher-sampling branch without drawing a discrete label.

        BCE-Hutchinson: for logits ``z`` and ``p = sigmoid(z)``, the output
        Hessian is diagonal with entries ``p(1-p)``. Drawing per-element
        Rademacher ``R`` gives ``v = sqrt(p(1-p)) * R`` and
        ``S = <z, detach(v)>.sum() / sqrt(K)``.
        """
        # Relative L2 depends on the auxiliary targets, unlike the other modes.
        # Its smoothed Hessian factor is applied without materializing a matrix.
        K = aux_idx.shape[0] if normalization_size is None else normalization_size
        inv_sqrt_K = K ** -0.5

        if self._loss_mode == "relative_l2":
            if target is None:
                raise ValueError("relative_l2 surrogate requires auxiliary targets")
            f = y_hat[aux_idx].reshape(len(aux_idx), -1)
            with torch.no_grad():
                u, a, h = _relative_l2_terms(
                    y_hat[aux_idx], target[aux_idx], self._relative_l2_smoothing,
                )
                z = _rademacher_like(u)
                # In relative coordinates, A z = [z-u(u^T z)/(h(h+tau))]/(a sqrt(h)).
                v = (z - u * (u * z).sum(dim=1, keepdim=True)
                     / (h * (h + self._relative_l2_smoothing))) / (a * h.sqrt())
            return (f * v).sum() * inv_sqrt_K

        if self._loss_mode == "cce":
            logits = y_hat[aux_idx]
            flat = logits.reshape(-1, logits.shape[-1])
            with torch.no_grad():
                probs = F.softmax(flat.detach(), dim=-1)
                y_tilde = torch.multinomial(probs, num_samples=1).squeeze(-1)
            return F.cross_entropy(flat, y_tilde, reduction="sum") * inv_sqrt_K

        if self._loss_mode == "cce_hutchinson":
            logits = y_hat[aux_idx]
            with torch.no_grad():
                probs = F.softmax(logits.detach(), dim=-1)
                sqrt_p = probs.sqrt()
                R = _rademacher_like(sqrt_p)
                c = (sqrt_p * R).sum(dim=-1, keepdim=True)
                v = sqrt_p * R - c * probs
            return (logits * v).sum() * inv_sqrt_K

        if self._loss_mode == "bce_hutchinson":
            logits = y_hat[aux_idx]
            with torch.no_grad():
                probs = torch.sigmoid(logits.detach())
                scale = (probs * (1.0 - probs)).sqrt()
                v = scale * _rademacher_like(scale)
            return (logits * v).sum() * inv_sqrt_K

        # MSE: known intrinsic L'' = 2, no double-backward needed.
        aux_y_hat = y_hat[aux_idx]
        eps_signs = _rademacher_like(aux_y_hat)
        return (self._SQRT_TWO * eps_signs * aux_y_hat).sum() * inv_sqrt_K

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
    @staticmethod
    def _lm_lambda(m, v, T, eps, lam_prev=None, iters=3):
        """Approximate the smallest lambda >= eps with ``||m / (v + lambda)||_2 <= T``.

        For each parameter tensor, ``_param_step`` passes the L2 budget
        ``T = trust_radius * sqrt(p.numel())`` for the rotated update.
        If the update at ``eps`` fits, the target damping is ``eps``.
        Otherwise the target solves ``phi(lambda) = T``, where
        ``phi(lambda) = ||m / (v + lambda)||_2``.

        Run a fixed number of Newton iterations (three by default) on
        ``1/T - 1/phi``. Clamp each iterate to the analytic bracket from
        ``min(v)`` and ``max(v)``. Start at the previous damping value
        clipped to this bracket, or at its lower end on the first solve.
        There is no convergence check or final projection onto the ball.

        Compute ``slope = -phi'/phi`` from normalized update components.
        Forming ``sum(m² / (v + lambda)³)`` first can overflow in FP32 for
        small damping, making the derivative infinite and freezing Newton
        at the bracket floor. The normalized correction also avoids forming
        a ``phi²`` numerator.
        """
        gn = _trust_l2_norm(m)
        ratio = gn / T

        # Analytic bracket from vmin <= v_i <= vmax.
        lo = (ratio - v.max()).clamp_(min=eps)
        hi = (ratio - v.min()).clamp_(min=eps)
        hi = torch.maximum(hi, lo)  # guard against v.min ~ v.max

        lam = lo if lam_prev is None else torch.as_tensor(
            lam_prev, device=lo.device, dtype=lo.dtype
        ).clamp(lo, hi)

        for _ in range(iters):
            d = v + lam
            u = m / d
            phi = _trust_l2_norm(u).clamp_min(1e-30)
            slope = ((u / phi).square() / d).sum().clamp_min(1e-30)
            lam = (lam + (phi / T - 1.0) / slope).clamp(lo, hi)

        return lam

    def step(  # type: ignore[override]
        self,
        main_closure: Union[
            Callable[[], ClosureReturn],
            Sequence[Callable[[], ClosureReturn]],
        ],
        aux_closure: Optional[Union[Callable[[], ClosureReturn], HutchinsonBatch]] = None,
        *,
        surrogate_partition_sizes: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        """Perform a single optimization step.

        Args:
            main_closure: Forward pass on the main batch. Returns
                ``(y_hat, y)`` — the model's output (batch dim 0) and the
                corresponding targets. Used to compute the main loss
                gradient.

                To accumulate gradients across several micro-batches before
                a single update (e.g. when the full main batch would not fit
                in memory), pass a **list/tuple of closures** instead. Each
                is run in its own independent forward+backward, and their
                gradients are combined into one logical step as a
                **size-weighted average** — weighted by each micro-batch's
                sample count (``y_hat.shape[0]``) so the result matches a
                single forward over the concatenation of all micro-batches,
                regardless of how they were chunked (uneven final chunk is
                fine). No EMA rescaling is needed: the eigenbasis ``Q`` and
                all EMAs update exactly once per logical step. The aux
                surrogate still runs once per step (see ``aux_closure``).
            aux_closure: Forward pass on the auxiliary batch. Returns
                ``(y_hat, y)`` — same shape contract as ``main_closure``,
                but typically on a smaller, disjoint slice of samples.
                Required whenever the optimizer has trainable parameters.
                Relative L2 requires auxiliary targets with finite, nonzero
                per-sample norms. Other modes ignore the auxiliary targets.
                For CCE-Hutchinson, pass a HutchinsonBatch to compute one
                surrogate across multiple auxiliary microbatches.
            surrogate_partition_sizes: Optional positive integer sizes of
                contiguous partitions along the auxiliary output's batch axis.
                Must sum to ``y_hat_aux.shape[0]``. For a stacked PINN residual,
                use the auxiliary blocks' element counts in stacking order,
                e.g. ``[n_pde, n_ic, n_bc]``. Partition gradients are computed
                together using ``autograd.grad(is_grads_batched=True)``,
                retaining the full batch's ``1/sqrt(K)`` scaling.
                Factor outer products and rotated squares are summed, then
                each EMA is updated once. None uses one surrogate as before.
                Ignored when there are no trainable Gnome parameters.

        Main and auxiliary closures run independent forward passes. Multiple
        surrogate partitions share one batched backward, which releases the
        auxiliary graph. Partition gradients are held until the parameter
        updates. More partitions cost more backward work and memory.

        Parameters without a main gradient are skipped. The first time a
        parameter receives a main gradient, Gnome initializes its basis and
        skips both the update and weight decay for that parameter.

        Returns:
            The scalar main loss (detached) for logging. When multiple
            micro-batch closures are passed, this is their size-weighted
            mean, i.e. the loss over the concatenated main batch.
        """
        if main_closure is None:
            raise RuntimeError(
                "Gnome.step requires a main_closure."
            )

        # Normalize to a list of micro-batch closures. A single callable is
        # wrapped in a 1-element list; its code path below is arithmetically
        # identical to the non-accumulated case (no rescaling is applied when
        # there is exactly one closure), so existing callers are unaffected.
        if isinstance(main_closure, (list, tuple)):
            main_closures = list(main_closure)
            if not main_closures:
                raise RuntimeError("main_closure list must be non-empty.")
        else:
            main_closures = [main_closure]
        single = len(main_closures) == 1

        params, groups_for_params = [], []
        for group in self.param_groups:
            for p in group["params"]:
                if p.requires_grad:
                    params.append(p)
                    groups_for_params.append(group)
        if params and aux_closure is None:
            raise RuntimeError("Gnome.step requires aux_closure.")
        self._step_count += 1

        # MAIN: loop over micro-batch closures, accumulating a size-weighted
        # average gradient. Each closure runs an independent forward+backward
        # (no retain_graph). ``g_accum`` entries stay None until a micro-batch
        # first contributes a grad for that param, so the None-skip semantics
        # in the apply loop below match the single-closure path exactly.
        g_accum: list = [None] * len(params)
        total_n = 0
        weighted_loss: Optional[torch.Tensor] = None
        for mc in main_closures:
            with torch.enable_grad():
                main_result = mc()
            if not (isinstance(main_result, tuple) and len(main_result) == 2):
                raise RuntimeError(
                    "main_closure must return (y_hat, y); got "
                    f"{type(main_result).__name__}"
                )
            y_hat_main, y_main = main_result
            if not y_hat_main.requires_grad:
                raise RuntimeError(
                    "y_hat from main_closure must have requires_grad=True."
                )
            n = y_hat_main.shape[0]
            loss = self._compute_loss(y_hat_main, y_main)
            if not params:
                return loss.detach()
            g_main = torch.autograd.grad(loss, params, allow_unused=True)
            # this micro-batch's graph is now freed
            del y_hat_main, main_result

            total_n += n
            if not single:
                wl = loss.detach() * n
                weighted_loss = (
                    wl if weighted_loss is None else weighted_loss + wl
                )
            for i, g in enumerate(g_main):
                if g is None:
                    continue
                # Weight by micro-batch size; the /total_n normalization is
                # applied once after the loop. For a single closure we skip
                # the scaling entirely to keep the update bit-identical to the
                # non-accumulated path.
                # For a single closure contrib is g itself (one iteration, no
                # accumulation), so ``g_accum`` ends up bit-identical to the
                # non-accumulated path. For multiple closures contrib is a
                # fresh ``g * n`` tensor, safe to accumulate in place.
                contrib = g if single else g * n
                if g_accum[i] is None:
                    g_accum[i] = contrib
                else:
                    g_accum[i].add_(contrib)

        if single:
            mean_loss = loss.detach()  # the one closure's loss, unchanged
        else:
            inv = 1.0 / total_n
            for i in range(len(g_accum)):
                if g_accum[i] is not None:
                    g_accum[i].mul_(inv)
            mean_loss = weighted_loss * inv

        self._apply_gradients(params, groups_for_params, g_accum, aux_closure,
                              surrogate_partition_sizes)
        return mean_loss

    def step_from_grads(self, aux_closure: Union[Callable[[], ClosureReturn], HutchinsonBatch]) -> None:
        """Use precomputed mean gradients in .grad for a shared backward pass.

        Call before any other optimizer steps so the surrogate sees the same
        weights. Only this optimizer's parameters participate in curvature.
        The auxiliary input follows the same contract as in step().
        """
        params, groups = [], []
        for group in self.param_groups:
            for p in group["params"]:
                if p.requires_grad and p.grad is not None:
                    params.append(p)
                    groups.append(group)
        if not params:
            raise RuntimeError("step_from_grads requires precomputed gradients")
        self._step_count += 1
        self._apply_gradients(params, groups, [p.grad for p in params], aux_closure, None)

    def _apply_gradients(self, params, groups_for_params, g_accum, aux_closure,
                         surrogate_partition_sizes):
        # Optional global gradient-norm clip on the (accumulated) main gradient,
        # matching torch.nn.utils.clip_grad_norm_: rescale every parameter's
        # gradient so their combined L2 norm is at most max_grad_norm. The
        # curvature surrogate (g_aux) is intentionally left untouched.
        if self._max_grad_norm is not None:
            grads = [g for g in g_accum if g is not None]
            if grads:
                total_norm = torch.sqrt(
                    sum(g.detach().pow(2).sum() for g in grads)
                )
                clip_coef = self._max_grad_norm / (total_norm + 1e-6)
                if clip_coef < 1.0:
                    for g in grads:
                        g.mul_(clip_coef)

        # AUX: independent graph for the curvature surrogate gradients.
        g_aux = [None] * len(params)
        if params and isinstance(aux_closure, HutchinsonBatch):
            if self._loss_mode != "cce_hutchinson" or surrogate_partition_sizes is not None:
                raise ValueError("HutchinsonBatch requires cce_hutchinson without surrogate partitions")
            g_aux = aux_closure._gradients(params)
        elif params:
            with torch.enable_grad():
                aux_result = aux_closure()
            if not (isinstance(aux_result, tuple) and len(aux_result) == 2):
                raise RuntimeError(
                    "aux_closure must return (y_hat, y); got "
                    f"{type(aux_result).__name__}"
                )
            y_hat_aux, _y_aux = aux_result
            if not y_hat_aux.requires_grad:
                raise RuntimeError(
                    "y_hat from aux_closure must have requires_grad=True."
                )
            K = y_hat_aux.shape[0]
            sizes = [K] if surrogate_partition_sizes is None else list(surrogate_partition_sizes)
            if not sizes or any(
                isinstance(size, bool) or not isinstance(size, Integral) or size <= 0
                for size in sizes
            ):
                raise ValueError("surrogate_partition_sizes must contain positive integers")
            if sum(sizes) != K:
                raise ValueError(
                    f"surrogate_partition_sizes must sum to auxiliary batch size {K}; "
                    f"got {sum(sizes)}"
                )
            surrogates = []
            start = 0
            for size in sizes:
                aux_idx = torch.arange(start, start + size, device=y_hat_aux.device)
                surrogates.append(
                    self._build_surrogate(y_hat_aux, aux_idx, normalization_size=K, target=_y_aux)
                )
                start += size
            if len(surrogates) == 1:
                # Preserve the ordinary single-surrogate path without vmap overhead.
                surrogate_grads = torch.autograd.grad(
                    surrogates[0], params, allow_unused=True,
                )
                for i, grad in enumerate(surrogate_grads):
                    g_aux[i] = [] if grad is None else [grad.detach()]
            else:
                # Identity seeds request one VJP per scalar surrogate. The vmap
                # backend batches those VJPs in one autograd call, returning
                # [partitions, *parameter.shape] without mixing the gradients.
                S = torch.stack(surrogates)
                surrogate_grads = torch.autograd.grad(
                    S, params,
                    grad_outputs=torch.eye(len(surrogates), device=S.device, dtype=S.dtype),
                    is_grads_batched=True, allow_unused=True,
                )
                for i, grad in enumerate(surrogate_grads):
                    g_aux[i] = [] if grad is None else grad.detach().unbind(0)
                del S
            del y_hat_aux, aux_result, surrogates

        with torch.no_grad():
            for p, g, G_s, group in zip(params, g_accum, g_aux, groups_for_params):
                if g is None:
                    continue
                if not G_s:
                    G_s = torch.zeros_like(g)
                self._param_step(p, g.detach(), G_s, group)

    def _param_step(
        self,
        p: torch.Tensor,
        g: torch.Tensor,
        G_s: Union[torch.Tensor, Sequence[torch.Tensor]],
        group: dict,
    ) -> None:
        state = self.state[p]
        surrogate_grads = [G_s] if isinstance(G_s, torch.Tensor) else G_s
        basis_grad = g if group["use_soap_basis"] else surrogate_grads

        if "step" not in state:
            state["step"] = 0
        if "grad_m" not in state:
            state["grad_m"] = torch.zeros_like(g)
            state["gnd_m"] = torch.zeros_like(g)

        beta1, beta2 = group["betas"]
        shampoo_beta = group["shampoo_beta"] if group["shampoo_beta"] >= 0 else beta2
        if "Q" not in state:
            self._init_preconditioner(
                g, state,
                precondition_frequency=group["precondition_frequency"],
                shampoo_beta=shampoo_beta,
                max_precond_dim=group["max_precond_dim"],
                precondition_1d=group["precondition_1d"],
                merge_dims=group["merge_dims"],
            )
            self._update_preconditioner(
                basis_grad, state,
                max_precond_dim=group["max_precond_dim"],
                merge_dims=group["merge_dims"],
                precondition_1d=group["precondition_1d"],
                basis_transport=group["basis_transport"],
            )
            return  # first step: build the basis, skip the update.

        # Refresh the factor decay too when a scheduler changes the group betas.
        state["shampoo_beta"] = shampoo_beta
        state["step"] += 1
        # Read fresh each step, so an external torch.optim.lr_scheduler that
        # mutates group["lr"] takes effect immediately. Gnome applies no
        # schedule of its own.
        lr = group["lr"]
        grad_m, gnd_m = state["grad_m"], state["gnd_m"]

        # Project loss gradient and surrogate into the selected eigenbasis.
        g_rot = self._project(
            g, state,
            merge_dims=group["merge_dims"],
            max_precond_dim=group["max_precond_dim"],
        )
        # Rotate and square each partition separately: summing gradients
        # before squaring would reintroduce the cross-partition noise.
        gs_sq = None
        for surrogate_grad in surrogate_grads:
            Gs_rot = self._project(
                surrogate_grad, state,
                merge_dims=group["merge_dims"],
                max_precond_dim=group["max_precond_dim"],
            )
            contribution = Gs_rot.square()
            gs_sq = contribution if gs_sq is None else gs_sq.add_(contribution)
        # Normalize the aggregate once, preserving the partitions' relative weights.
        if self._norm_free:
            gs_sq = gs_sq / gs_sq.norm().clamp_min(1e-30)
        gnd_m.mul_(beta2).add_(gs_sq, alpha=(1.0 - beta2))

        # Gradient EMA in the rotated basis.
        grad_m.mul_(beta1).add_(g_rot, alpha=(1.0 - beta1))

        # Bias correction uses the product of the decays actually applied.
        # Older fixed-beta checkpoints only stored the moment update count.
        if "beta_products" in state:
            prod1, prod2 = state["beta_products"]
            prod1, prod2 = prod1 * beta1, prod2 * beta2
        else:
            prod1, prod2 = beta1 ** state["step"], beta2 ** state["step"]
        state["beta_products"] = (prod1, prod2)
        bc1, bc2 = 1.0 - prod1, 1.0 - prod2
        grad_hat = grad_m / bc1
        gnd_hat = gnd_m / bc2

        eps = group["eps"]
        trust_radius = group["trust_radius"]
        if trust_radius is None:
            lam = eps
        else:
            T = trust_radius * math.sqrt(p.numel())
            lam = self._lm_lambda(grad_hat, gnd_hat, T, eps,
                                  lam_prev=state.get("lm_lambda"))
        state["lm_lambda"] = lam
        # Newton step in the rotated basis, damped by lam.

        update_rot = grad_hat / gnd_hat.add(lam)
        if group["coordinate_clip"]:
            limit = group["coordinate_clip_limit"]
            update_rot.clamp_(-limit, limit)
        update = self._project_back(
            update_rot, state,
            merge_dims=group["merge_dims"],
            max_precond_dim=group["max_precond_dim"],
        )

        if group["hyperball"]:
            # Track 3 SOAP-H uses the Frobenius norm of each matrix separately.
            # Keep the old weight if the proposed point has zero norm.
            radius = p.norm()
            proposal = p - update * (lr * radius / update.norm().clamp_min(1e-10))
            norm = proposal.norm()
            proposal.mul_(radius / norm.clamp_min(1e-10))
            p.copy_(torch.where(norm <= 1e-10, p, proposal))
        else:
            p.add_(update, alpha=-lr)
            if group["weight_decay"] > 0.0:
                p.add_(p, alpha=-lr * group["weight_decay"])

        # Refresh Kronecker factors with the selected gradient; eigenbasis is
        # recomputed on schedule.
        self._update_preconditioner(
            basis_grad, state,
            max_precond_dim=group["max_precond_dim"],
            merge_dims=group["merge_dims"],
            precondition_1d=group["precondition_1d"],
            basis_transport=group["basis_transport"],
        )
