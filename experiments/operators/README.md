# Darcy flow operator learning

`darcy_fno.py` learns the mapping from a permeability field to the steady-state pressure field. Get `piececonst_r421_N1024_smooth1.mat` (train) and `piececonst_r421_N1024_smooth2.mat` (test) from the [original FNO repository's data instructions](https://github.com/zongyi-li/fourier_neural_operator). Put them in `experiments/data/`. The runner takes the first 1,000 training examples and first 200 held-out examples, and samples the 421×421 grids at stride 5 to get 85×85 grids. Data are not downloaded automatically.

```sh
uv sync --extra experiments
uv run python -m experiments.operators.darcy_fno
```

Defaults live in [`experiments/configs/operators/darcy_fno.py`](../configs/operators/darcy_fno.py). Edit that `CONFIG` or copy the complete file and pass `--config path/to/config.py`.

## Architecture

Set `'arch': 'dseno'` to use D-SENO with the existing optimizer and schedule.
Both architectures accept the same grid data and return pressure in physical units.

| `arch` | Model settings | Behavior with `normalize=None` |
| --- | --- | --- |
| `'fno'` (default) | `width`, `modes`, `layers` | Raw inputs and outputs, as in earlier runs |
| `'dseno'` | `dseno_width=48`, `dseno_dilations=[1, 3, 5, 9, 13, 19]` | Normalize permeability and decode pressure |

The [D-SENO Darcy reference](https://github.com/pj1911/Efficient-Dilated-Squeeze-and-Excitation-Neural-Operator-for-Differential-Equations/blob/main/scripts/d_seno_darcy.py)
uses one residual block per dilation, with 3×3 and 5×5 convolutions and a full-width channel gate.
The six-block model has 505,121 parameters. Set `normalize=True` or `False` explicitly
to compare architectures under identical preprocessing. Normalization uses a mean and
sample standard deviation at each grid point from the training split only, with
`1e-5` added to the standard deviation. Decoding is differentiable and happens
before the loss, Gnome surrogate, and evaluation.

For a baseline, set `optimizer` to `soap` or `adamw`. Each optimizer uses its own
settings in `CONFIG['optimizers']`. Gnome takes a disjoint auxiliary batch for curvature.
JSONL records under `runs/darcy_fno/` include the architecture, resolved normalization
setting, parameter count, test MSE, relative L2, and elapsed seconds.

With `device='auto'`, the runner prefers CUDA, then MPS for float32, then CPU.
Explicit `device='mps'` is supported; float64 (including the SS-Broyden hybrid)
falls back to CPU because MPS does not support float64. The effective device
and dtype are printed at startup and recorded in run metadata.

## Training and test metrics

At step zero, every `log_every` steps, the optimizer handoff, and the final step,
the runner evaluates both splits in batches with gradients disabled. This adds
one forward pass over the training set per report. Increase `log_every` to
reduce that cost, or set it to zero to skip periodic reports.

The console shows `train_loss` for the selected objective, plus `train_rel_l2`
and `train_mse` for comparison with test `rel_l2` and `mse`. In JSONL, each
`train` event contains `loss`, `rel_l2`, and `mse`. The corresponding `val` event
keeps the test metrics. Both splits report unsmoothed `rel_l2`.

## Training loss

The top-level `loss` setting applies to every optimizer, including both phases of `soap+ssbroyden`:

- `loss='mse'` uses pixel-mean squared error. Gnome's main and auxiliary closures divide both prediction and target by `sqrt(pixels)` to match this reduction.
- `loss='relative_l2'` (default) averages smoothed relative L2 over examples. For each field with `e = ||prediction - target||₂ / ||target||₂`, the training objective is `sqrt(e² + tau²) - tau`, with positive `tau = relative_l2_smoothing` (default `1e-4`). Zero-norm targets are rejected. Gnome receives unscaled predictions and targets for this objective.

`relative_l2_smoothing` is shared across optimizers and is **not** Gnome's `eps`: `eps` is a separate optimizer stabilization setting. Evaluation always reports **unsmoothed** mean relative L2 (`rel_l2`) and pixel MSE, regardless of the training loss. SS-Broyden uses the same selected objective over the full training set; relative-L2 microbatch means are weighted by example count, including a shorter final microbatch.

## Dense SS-Broyden comparison

Install with `uv sync --extra experiments --extra ssbroyden`. For a short refinement trial, set `arch='fno'`, `optimizer='soap+ssbroyden'`, `width=8`, `modes=3`, `layers=2`, and `steps=510` in the config. Set `soap_steps=500` in the hybrid block to hand off after 500 steps. Compare other optimizers with the same compact model and `dtype='float64'`, since the hybrid always runs in float64.

Full-memory SS-Broyden's inverse Hessian alone takes about 187 MiB for the compact FNO and 1.86 TiB for the six-block D-SENO. Both default architectures exceed the hybrid's `ssbroyden_max_params` guard. Even with the compact model, a line-search closure evaluates **all** training fields, using `batch_size` as the microbatch size to limit activation memory. The logs include elapsed time, the handoff metric and the cumulative refinement closure count. CUDA runs also log peak PyTorch allocator memory.
