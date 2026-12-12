# Darcy flow operator learning

`darcy_fno.py` learns the mapping from a permeability field to the steady-state pressure field. Get `piececonst_r421_N1024_smooth1.mat` (train) and `piececonst_r421_N1024_smooth2.mat` (test) from the [original FNO repository's data instructions](https://github.com/zongyi-li/fourier_neural_operator). Put them in `experiments/data/`. The runner takes the first 1,000 training examples and first 100 held-out examples, and samples the 421×421 grids at stride 5 to get 85×85 grids. Data are not downloaded automatically.

```sh
uv sync --extra experiments
uv run python -m experiments.operators.darcy_fno
```

Defaults live in [`experiments/configs/operators/darcy_fno.py`](../configs/operators/darcy_fno.py). To change settings, edit that `CONFIG` or copy the complete file and pass `--config path/to/config.py`. For a baseline, set `optimizer` to `soap` or `adamw`; each name selects its own settings in `CONFIG['optimizers']`. All use the same model, split and selected training loss on raw pressure values; Gnome additionally takes a disjoint auxiliary batch for curvature. JSONL records under `runs/darcy_fno/` include test MSE, mean per-example relative L2, and elapsed seconds. The model and training objective are not an exact reproduction of the original FNO paper.

## Training loss

The top-level `loss` setting applies to every optimizer, including both phases of `soap+ssbroyden`:

- `loss='mse'` (default): pixel-mean squared error. Gnome's main and auxiliary closures divide both prediction and target by `sqrt(pixels)` to match this reduction.
- `loss='relative_l2'`: mean smoothed relative L2 over examples. For each field, let `e = ||prediction - target||₂ / ||target||₂`; the training objective is `sqrt(e² + tau²) - tau`, with positive `tau = relative_l2_smoothing` (default `1e-4`). Zero-norm targets are rejected. Gnome receives unscaled predictions and targets for this objective.

`relative_l2_smoothing` is shared across optimizers and is **not** Gnome's `eps`: `eps` is a separate optimizer stabilization setting. Evaluation always reports **unsmoothed** mean relative L2 (`rel_l2`) and pixel MSE, regardless of the training loss. SS-Broyden uses the same selected objective over the full training set; relative-L2 microbatch means are weighted by example count, including a shorter final microbatch.

## Dense SS-Broyden comparison

Install with `uv sync --extra experiments --extra ssbroyden`. For a short refinement trial, set `optimizer='soap+ssbroyden'`, `width=8`, `modes=3`, `layers=2`, and `steps=510` in the config. The hybrid block defaults to `soap_steps=500`; change it there to adjust the handoff. Compare other optimizers with the same compact model and `dtype='float64'`, since the hybrid always runs in float64.

Full-memory SS-Broyden's inverse Hessian alone takes about 187 MiB at 4,945 parameters (compact model), versus about 519 GiB at 263,873 parameters (default model). The actual peak is higher because of dense temporaries. The runner rejects more than 6,000 parameters by default for the hybrid. Even with the compact model, a line-search closure evaluates **all** training fields, using `batch_size` as the microbatch size to limit activation memory. Compare by elapsed time, not by step count; the logs include the handoff metric and the cumulative refinement closure count. CUDA runs also log peak PyTorch allocator memory.
