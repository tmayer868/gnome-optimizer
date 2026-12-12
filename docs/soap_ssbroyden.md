# SOAP + SS-Broyden PINN experiments

All runnable PINN experiments accept `optimizer='soap+ssbroyden'`.
See [shared PINN options](pinn_options.md) for embeddings, sampling, and precision.
Install the optional backend:

```sh
uv sync --extra experiments --extra ssbroyden
```

The Python package is `scimba`; its Torch namespace is `scimba_torch`.
We use `scimba_torch.optimizers.ssbroyden.SSBroyden` with
`method='ssbroyden'` explicitly (Scimba defaults to SS-BFGS).
See the [upstream API](https://www.scimba.org/docs/_autosummary/scimba_torch.optimizers.ssbroyden.html).

Run the small pilot configurations:

```sh
uv run --extra experiments --extra ssbroyden -m experiments.pinns.convection_pinn --config experiments/configs/pinns/convection_soap_ssbroyden_pilot.py
uv run --extra experiments --extra ssbroyden -m experiments.pinns.reaction_pinn --config experiments/configs/pinns/reaction_soap_ssbroyden_pilot.py
uv run --extra experiments --extra ssbroyden -m experiments.pinns.burgers2d_pinn --config experiments/configs/pinns/burgers2d_soap_ssbroyden_pilot.py
```

`steps` is the total iteration budget. In `optimizers['soap+ssbroyden']`,
`soap_steps` chooses the number of SOAP iterations; the remaining steps each
perform one SS-Broyden update, including its strong-Wolfe line search.
Zero SOAP steps permits a pure SS-Broyden run. SOAP uses the repository's
baseline implementation with configurable `beta1`, `beta2`, and `weight_decay`,
preconditioner EMA `shampoo_beta=beta2`, epsilon `1e-8`, preconditioner updates
every 10 steps, and 1D preconditioning enabled. The block's warmup/cosine
schedule spans only the SOAP phase. Defaults retain the previous hybrid's
learning rate (1e-3), flat schedule, and zero weight decay. Warm-start budgets
are 5,000 iterations for convection and 30,000 for reaction; moments match the respective standalone SOAP configuration.
`ssbroyden_lr` and `ssbroyden_tolerance_grad` control refinement; there is no
schedule or weight decay in that phase.

Convection and reaction use float64 for both phases on CPU/CUDA
(MPS falls back to CPU). SOAP resamples
training points unless `fixed_dataset=True`. SS-Broyden freezes one complete
PDE/IC/BC batch at the switch and reuses it for every iteration and line-search
trial. With `fixed_dataset=True`, the original batch continues through both
phases. Validation continues to sample fresh points and evaluate the analytic
reference grid. The weighted residual objective and architecture stay the same
across the switch, including exact periodic embeddings when selected.
Top-level `fix_after=N` optionally freezes the batch after N warm-start
iterations; `None` keeps the default handoff freeze. The batch always freezes
by the SS-Broyden handoff, even if N is later. `fixed_dataset=True` takes
precedence and fixes from the start.


Logs record the training phase, split budgets, Scimba version, sampling policy,
and inverse-Hessian storage estimate. Scimba stores a dense P-by-P inverse
Hessian: one float64 matrix takes `8*P*P` bytes, and updates require several
additional dense temporaries. The 921-parameter pilot needs about 6.8 MB for
one matrix; the existing deep 64-wide defaults require much more memory.
Iteration counts also exclude the extra objective/gradient evaluations inside
each line search, so elapsed time matters when comparing optimizers.

## Burgers2D

Set `optimizer='soap+ssbroyden'` in
`experiments/configs/pinns/burgers2d_pinn.py`. Its optimizer block defaults to
30,000 SOAP iterations at 1e-3 with betas `(0.99, 0.999)`, zero weight decay,
and a flat schedule, followed by SS-Broyden for the rest of `steps`.
These are starting settings, not a tuned result. `soap_steps=0` runs only
SS-Broyden; `soap_steps` must be smaller than the total budget.

Both phases use float64 regardless of `dtype`, with CPU fallback on MPS.
The model, exact Dirichlet targets on all four spatial faces, and equal-weight
PDE/IC/BC objective continue across the handoff. The training batch freezes at
the earlier of `fix_after` and the handoff; `fixed_dataset=True` fixes it from
the start. Validation uses fresh residual points and the exact solution on the
configured evaluation grid, including at the handoff when `log_every=0`.
Phase budgets, Scimba version, and dense inverse-Hessian storage are logged
as for convection and reaction. The pilot uses 500 SOAP + 500 SS-Broyden
iterations with `hidden=20, depth=4` and a smaller time evaluation grid.

## Allen–Cahn

Set `optimizer='soap+ssbroyden'` in
`experiments/configs/pinns/allen_cahn_pinn.py`, then run:

```sh
uv run --extra experiments --extra ssbroyden -m experiments.pinns.allen_cahn_pinn
```

The new `optimizers['soap+ssbroyden']` block exposes `soap_steps` (default
30,000), `ssbroyden_lr` (1.0), `ssbroyden_tolerance_grad` (1e-10), and the SOAP
learning rate, moments, weight decay, and schedule. `steps` includes both phases.
SOAP retains Allen–Cahn's standalone settings, including preconditioner updates
every iteration. Its schedule spans only `soap_steps`.

SOAP starts in the configured precision. The model and optimizer state promote
to float64 at the earlier of `float64_after` and the SS-Broyden handoff;
`float64_after=None` still promotes at the handoff. `float64=True` starts the
whole run in double precision (set `float64_after=None` to satisfy the existing
exclusive precision settings). On MPS, promotion moves the model to CPU.
SS-Broyden always starts with a fresh identity inverse Hessian, using the
learned network weights.

The training batch freezes at the earlier of `fix_after` and the handoff.
`fixed_dataset=True` fixes it from the start. Frozen coordinates survive the
precision/device transition. The weighted PDE/IC/BC objective, periodic and
Fourier embeddings, and reference selection remain available; validation
continues using fresh residual points and the reference grid. Handoff and final
validation are recorded even when `log_every=0`.

Logs include the requested and effective precision/sampling switches, phase
labels, split budgets, Scimba version, and float64 inverse-Hessian size. The
dense memory cost described above applies to Allen–Cahn too; network parameter
count controls that cost.

## Initial SOAP pilot

One CPU thread, Scimba 1.4.1, seed 0, plain tanh MLP with `hidden=20, depth=4`
(921 parameters), soft periodic BC, 1,024 PDE points and 128 IC/BC points,
500 SOAP iterations at 1e-3 followed by 500 SS-Broyden steps at 1.0.
All loss weights are one. SOAP betas are `(0.95, 0.99)` for convection and
`(0.99, 0.999)` for reaction. The pilot configs retain the benchmark coefficients.

Results below are from these SOAP pilots, independently rerun after replacing
the Adam warm start.

| Problem | Relative L2 after SOAP | Final relative L2 |
| --- | ---: | ---: |
| Convection, beta=50 | 1.049 | 0.8803 |
| Reaction, rho=5 | 0.9874 | 0.003847 |

Reaction improves substantially; convection remains inaccurate despite reduced
training loss. These are small, single-seed integration pilots, not tuned
comparisons with the other optimizers. The observed runs used
`torch.set_num_threads(1)`; the CLI commands use the machine's default thread
count.
