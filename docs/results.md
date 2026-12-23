# Reporting results

Generate both CSVs from a [sweep directory](reproduction.md).

```bash
uv run --no-sync python scripts/report_sweep.py runs/sweeps/pinns --threshold 1e-3
```

- `per_seed.csv` lists every planned job, status, config and log paths,
  Git revision, final error, best logged error and timing.
- `summary.csv` groups matching configs across seeds. Only seed and output
  directory are excluded from the config hash. Means and sample standard
  deviations use completed runs with a finite final validation at the
  requested step. Single-seed standard deviations are blank. Check excluded
  and diverged counts before comparing methods.

Use final relative L2 as the primary error. Navier–Stokes reports velocity
component `rel_l2_u` here and keeps the other components in the log.
Best error and the optional first threshold crossing depend on validation
frequency. Use the same cadence across methods. Threshold times and steps
average only over seeds that reached the target. Check the hit count.

## PINN logs

Each JSONL starts with `meta` and closes with `end`. Train and validation
steps count completed updates. Training records include the objective
returned by the optimizer (`train_loss`), phase, main closure evaluations
and auxiliary evaluations. SS-Broyden can call the main closure multiple
times in one step. Its `line_search_initial_lr` is the starting trial size.
Other optimizers record the scheduled `lr` before advancing the scheduler.

Validation records separate the rolling `avg_train_loss` from `val_loss`,
the weighted residual objective on independently sampled points. Fixed
observations remain part of the Navier–Stokes objective. The reference
error is evaluated separately. Older logs used `val.loss` for rolling
training loss.

`training_seconds` covers batch sampling and optimizer work. It excludes
validation, diagnostics and phase setup. `wall_time_seconds` measures elapsed
time from logger creation, including evaluation. For exploratory searches
across mixed configs and unfinished runs, use `scripts/summarize_pinn_runs.py`.
