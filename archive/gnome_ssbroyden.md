# Historical Gnome warm-start comparison

The Gnome + SS-Broyden experiment option and its pilot configs were removed
when the [PINN options were standardized](../docs/pinn_options.md). The results below
are retained as a historical record. Current runners use SOAP + SS-Broyden.

## Paired fixed-dataset pilot

We reran **both** warm starts with `fixed_dataset=True` to give them the same
initial network and PDE/IC/BC training points, including the SS-Broyden phase.
The setup was seed 0, one CPU thread, Scimba 1.4.1, float64, plain MLP
`hidden=20, depth=4` (921 parameters), 1,024 PDE points, 128 IC and BC points,
soft periodic BC, all residual weights one, and 500 warm-start iterations plus
500 SS-Broyden updates. Gnome used the pilot's warmup of 50 and the benchmark's
Gnome settings; SOAP used its existing pilot settings. This compares complete
warm-start recipes; it does not isolate initial error from all differences in
the learned weights or optimization trajectories.

| Problem | Warm start | Relative L2 at handoff | Final relative L2 | Loss at first SS-Broyden step |
| --- | --- | ---: | ---: | ---: |
| Convection, beta=50 | SOAP | 1.1962 | 0.8287 | 0.3964 |
| Convection, beta=50 | Gnome | 1.0044 | 1.0236 | 0.4582 |
| Reaction, rho=5 | SOAP | 0.9934 | 0.9977 | 0.2397 |
| Reaction, rho=5 | Gnome | 0.2304 | 0.003642 | 0.0004933 |

For reaction, Gnome supplied both a substantially lower training loss and lower
solution error, and SS-Broyden refined it to a much better final solution.
The SOAP run reduced its fixed-batch training loss while fresh-point PDE error
and analytic-grid relative L2 stayed poor. For convection, neither warm start
solved the problem; Gnome did not improve the final relative L2. These are
single-seed, small-network pilots, not evidence that lower initial error alone
causes better quasi-Newton convergence.

Exact config snapshots and full logs are saved locally under
`runs/ssbroyden_warm_start_comparison/`, with the table's full-precision values
and run paths in `summary.json`. Those historical snapshots use the former config schema.
