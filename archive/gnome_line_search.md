# Gnome with Armijo backtracking (historical)

This document describes an earlier experiment. The current PINN runners
support [four optimizer choices](../docs/pinn_options.md) and do not expose these
line-search settings.

Reaction, convection, and Allen–Cahn expose these fields inside their
`CONFIG['optimizers']['gnome']` blocks:

```python
'line_search': True,
'search_iters': 10,
'armijo_c': 1e-4,
'backtrack_factor': 0.5,
```

The default is `line_search=False`, retaining ordinary Gnome behavior. The
reaction and convection `gnome+ssbroyden` blocks expose the same settings for
the Gnome phase; they do not alter Scimba's subsequent strong-Wolfe search.

Each iteration computes the main gradient and auxiliary curvature surrogate
once, advancing moments, damping, and the eigenbasis once. The complete ordinary
Gnome update at the scheduled learning rate defines a fixed displacement
`delta`, including its existing clipping, trust-region handling, and decoupled
weight decay. Trial parameters are `theta + scale * delta`, starting at
`scale=1` and multiplying by `backtrack_factor` after each failed trial. All
parameter groups use the same scale while retaining their individual maximum
learning rates. This preserves the ordinary maximum-step update and backtracks
along one direction rather than recomputing curvature or moments.

Accept the first finite trial satisfying

```text
loss(theta + scale * delta)
    <= loss(theta) + armijo_c * scale * dot(raw_gradient, delta)
```

The directional derivative uses the original loss gradient before optional
global gradient clipping. `armijo_c` and `backtrack_factor` must be strictly
between zero and one. `search_iters` must be a positive integer and counts the
initial full-step trial. Exhausting the budget restores the parameters exactly;
a non-descent or non-finite direction also skips the parameter update. Optimizer
statistics still advance, and the next iteration starts from its scheduled
maximum learning rate. Basis initialization and zero-length updates require no
trial evaluations. The scheduler's LR is never overwritten by the accepted LR.

Main training points stay fixed throughout all trials of one iteration. New
PDE/IC/BC and auxiliary points are sampled next iteration under the default
resampling policy. `fixed_dataset`, `fix_after`, and the SS-Broyden handoff keep
their existing batch-freezing behavior. Validation continues to use independent
points. PINN input derivatives remain enabled during trial forwards; parameter
loss gradients are not recomputed, and the auxiliary closure is not rerun.

At the optimizer API level, use `Gnome(..., line_search=True, search_iters=10,
armijo_c=1e-4, backtrack_factor=0.5)`. Main closures must capture their batch and
repeat the same deterministic objective within each `step`. Microbatch closure
lists use their original sample-count-weighted objective for every trial.
The three wired PINN runners use deterministic networks and capture their
samples outside the closures.

`opt.last_line_search` exposes the last iteration's metrics. The benchmark
training logs include them as `ls.accepted`, `ls.attempts`, `ls.scale`,
`ls.accepted_lr`, `ls.lr_max`, `ls.loss_before`, `ls.loss_after`, `ls.slope`, and
`ls.reason`. Rejection reports zero accepted scale/LR. Reasons distinguish
`zero_step`, `non_descent`, `exhausted`, and `accepted`. For multiple parameter
groups the scalar LR metrics describe the first group; the scale applies to all.
The existing training loss returned by `step` remains the pre-update loss;
`ls.loss_after` measures the accepted same-batch loss. Search settings are saved
in Gnome checkpoints.

To compare against SS-Broyden, retain the same architecture, residual weights,
precision, and sample-count policy. Include trial evaluations and wall-clock
time in the comparison: optimizer iterations alone do not capture line-search
cost. This experiment adds acceptance control without changing Gnome's
curvature estimator or replacing non-descent directions with another method.
