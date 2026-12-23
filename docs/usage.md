# Gnome usage

For binary or multi-label classification, pass raw logits and floating-point targets with
the same shape, and select the BCE-Hutchinson loss:

```python
opt = Gnome(model.parameters(), lr=1e-3, loss="bce_hutchinson")

def main_closure():
    return model(x), targets.float()       # logits and targets shaped [B, ...]

def aux_closure():
    return model(x_aux), targets_aux.float()
```

This mode uses binary cross-entropy with logits, summed over each sample's output
coordinates and averaged over the batch. Its curvature surrogate uses independent
Rademacher probes scaled by the square root of the Bernoulli output Hessian.

Key arguments:

- `loss` — `"mse"` for regression, `"bce_hutchinson"` for binary cross-entropy
  with logits, `"cce"` or `"cce_hutchinson"` for softmax cross-entropy with
  Fisher sampling or Rademacher probes, and `"relative_l2"` for smoothed
  per-sample relative L2 error. The last mode requires finite, nonzero target
  norms in both closures. Its `relative_l2_smoothing` defaults to `1e-4`.
- `lr` — Gnome owns no schedule; it is a stock `torch.optim.Optimizer`, so any
  `torch.optim.lr_scheduler` drives it as it would AdamW. On MSE the Gauss-Newton step
  self-anneals as the residual shrinks, so decay is optional there in a way it isn't for
  gradient-RMS methods — a warmup is still worth having while the eigenbasis is cold.
- `K` (auxiliary batch size) — the number of samples in the aux slice you pass to
  `aux_closure` (10 in the example above). Controls the curvature estimate's variance, not
  bias. It is *not* a constructor argument — Gnome reads K from the aux batch you provide.
- `eps` — curvature damping (larger → closer to gradient descent).
- `use_soap_basis` — defaults to `False`. Set `True` to build and refresh the
  Kronecker basis from the main loss gradient, as in SOAP. The curvature EMA
  still uses the auxiliary surrogate, retaining Gnome's update rule.
- `trust_radius` — target RMS limit for each tensor's update before learning-rate
  scaling and weight decay. For a tensor with `P` entries, the damping solver
  targets an L2 norm of at most `trust_radius * sqrt(P)`. Pass `None` to skip
  the solve and use `eps` as the damping value. In either case, Gnome clamps
  each rotated update coordinate to `[-1, 1]` before rotating back.

The first time a parameter receives a main gradient, Gnome initializes its
basis and skips the parameter update and weight decay for that step.

For multi-block losses (e.g. PINNs — a PDE residual plus boundary/initial terms),
`gnome.stack_residuals([r1, r2, ...])` folds the blocks into a single flat residual vector
whose `mean(·²)` is the weighted loss, and hands the MSE surrogate the right per-block GGN.
See the PINN experiments and [`docs/method.md`](method.md) for details.

### Partitioned curvature surrogates

Pass a list of auxiliary partition sizes to trade additional backward work for
less curvature noise:

```python
loss = opt.step(
    main_closure,
    aux_closure,
    surrogate_partition_sizes=[n_pde_aux, n_ic_aux, n_bc_aux],
)
```

The sizes describe consecutive slices along the auxiliary output's first axis.
They must be positive integers summing to its length. For `stack_residuals`, use
each block's **element count**, in stacking order, including all boundary
components. For other problems, `[32, 32, 32, 32]` would partition an auxiliary
batch of 128 samples equally. Sizes can change between steps.

The auxiliary closure runs once. For multiple partitions, Gnome stacks their
scalar surrogates and computes all partition gradients in one
`torch.autograd.grad(..., is_grads_batched=True)` call, using PyTorch's vmap
backend with identity seeds. Gnome
sums the separate factor outer products and separate squared rotated gradients,
removing the random cross-partition terms while keeping the same expected GGN.
All partitions retain the full auxiliary batch's `1/sqrt(K)` normalization;
`stack_residuals` already supplies the per-block loss weights. Each EMA and the
parameter update still advance once per step. Omitting the argument, or passing
`[K]`, uses the original single-surrogate estimate.

The auxiliary graph is released by the batched backward, and partition
gradients are stored until the update. More partitions therefore cost both
backward compute and gradient storage. `use_soap_basis=True` keeps its basis
factors based on the main gradient; only the curvature estimate is partitioned.
`norm_free=True` normalizes the summed squared contribution once. This is a per-step input and is not stored in checkpoints.

### Optimizer diagnostics

Experiments own the reporting cadence and logging. Read the optimizer's
persistent state explicitly after an update:

```python
if (step + 1) % 100 == 0:
    for record in opt.get_diagnostics():
        diagnostics_logger(record)
```

Each record identifies a parameter and reports its stored damping as
`lam`, the actual lambda used on its last update. It is `None`
during basis initialization; with the trust region disabled, it equals epsilon.
Parameters without initialized optimizer state are omitted.

Supply a list of read-only callables to request other state measurements.
Each receives a context containing `p`, `state`, `group`,
`step`, and `param`, and returns named scalar values:

```python
from gnome.diagnostics import lm_damping

records = opt.get_diagnostics([
    lm_damping,
    lambda c: {"curvature_ema_max": c["state"]["gnd_m"].max()},
], params=[0])
```

The method converts scalar tensors to Python values and does not retain
temporary update tensors. PINN experiments use `diagnostics_every` and
`diagnostics_params` to schedule JSONL sidecar records.
