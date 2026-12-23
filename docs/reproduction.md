# Reproducing the benchmarks

Use a clean checkout of the commit being evaluated. Keep the generated
manifest, configs and JSONL logs together. Record any external datasets and
[reference solutions](../experiments/reference_solutions/README.md) used.

```bash
git rev-parse HEAD
git status --short
uv sync --locked --extra experiments --extra ssbroyden
uv run --no-sync python scripts/sweep.py --suite pinns --seeds 0 1 2
```

The preview checks the configs without starting training or writing snapshots.
The full PINN matrix has 17 problems, four optimizer presets and three seeds.
Review the [SS-Broyden memory requirements](soap_ssbroyden.md) before launching.
The inverse Hessian alone uses roughly eight bytes per squared parameter count.

For a smaller comparison, select problems and optimizers explicitly.

```bash
uv run --no-sync python scripts/sweep.py --suite pinns \
  --experiments poisson_pinn convection_pinn --optimizers gnome soap \
  --seeds 0 1 2 --execute --output runs/sweeps/transport-check
```

To launch the full matrix, use a new output directory.

```bash
uv run --no-sync python scripts/sweep.py --suite pinns --seeds 0 1 2 \
  --execute --output runs/sweeps/pinns
```

The runner saves all configs before launching jobs sequentially. Each job
uses its own output folder. The manifest records the method, seed, config
hash, snapshot checksum and exit code. For the neural operators, use
`--suite operators` and prepare the data specified by each preset.

The presets preserve problem-specific hyperparameters. Check `dtype`,
`fixed_dataset`, `fix_after`, `steps` and the SOAP warm-start budget before
making comparisons. SS-Broyden requires fixed points and double precision
by the handoff. A zero warm-start budget selects pure SS-Broyden.

For each PINN seed, initialization, training points, auxiliary samples,
curvature probes and validation points have separate random streams.
Matched sampling settings on the same device and dtype produce the same
main batches. Changing validation frequency leaves training draws unchanged.
The new streams change trajectories relative to older commits.

See [results](results.md) for aggregation and metric definitions.
