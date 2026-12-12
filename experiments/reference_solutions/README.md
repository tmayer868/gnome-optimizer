# Reference solutions

Numerically generated and downloaded benchmark reference solutions are cached
here so every experiment reads the same reproducible artifact. The artifacts
are intentionally gitignored: a fresh clone downloads or generates them on
first use, and subsequent runs reuse the matching local cache.

Closed-form analytic references remain defined in their experiment source, and
training datasets remain under `experiments/data/`.

## Allen–Cahn

The existing `allen_cahn_highres.mat` contains 4,095 periodic Fourier points
plus a duplicated endpoint, at 201 times on `[0, 1]`. A refinement study on
2026-11-07 generated `allen_cahn_highres_8191.mat` and
`allen_cahn_highres_8191_tight.mat`, each with 8,191 periodic points plus the
duplicated endpoint. The original cache is retained; `reference="highres"`
now selects `allen_cahn_highres_8191_tight.mat` for evaluation during training.

Both refined solves use the existing Fourier-collocation/DOP853 solver.
The standard solve uses `rtol=2e-11`, `atol=2e-13`; the tight solve uses
`rtol=2e-13`, `atol=2e-15`. They use the same 201 time samples as the original.
Results and artifact hashes are recorded in
[`allen_cahn_8191_validation.json`](allen_cahn_8191_validation.json).

| Comparison | Relative L2 difference |
| --- | ---: |
| 2,047 vs 4,095 points, excluding initial time | 5.84794e-7 |
| 4,095 vs 8,191 points, excluding initial time | 1.44738e-7 |
| 4,095 vs 8,191 points, times at least 0.1 | 3.78184e-8 |
| Worst individual time slice, 4,095 vs 8,191, at t=0.005 | 1.77828e-6 |
| Standard vs tight integration tolerances at 8,191 points | 4.82010e-14 |

Spatial comparisons interpolate the coarse solution onto the fine periodic
grid with Fourier resampling. Initial time is excluded because its exact
analytic values are available; interpolating its nonsmooth periodic extension
would introduce a separate interpolation error. On the original runner's
201-by-4,096 grid, the difference from the refined tight solution is about
1.55527e-7, using analytic values at initial time and the duplicated endpoint.

The spatial refinement differences shrink by a factor of 4.04. Assuming that
trend continues gives an estimated remaining aggregate relative L2 error of
about 4.76e-8 for the 8,191-point reference. This is an asymptotic estimate,
not a certified error bound or a guarantee for individual early-time slices.
The tolerance check shows negligible sensitivity to the requested integration
tolerances compared with the spatial refinement differences.

For evaluation of an already available model, load the tight artifact with
`allen_cahn_reference(cache_path="experiments/reference_solutions/allen_cahn_highres_8191_tight.mat", reference="highres")`.
The runner's `reference="highres"` setting loads this same tight artifact by
default. If missing, it generates 8,191 points at `rtol=2e-13`, `atol=2e-15`,
with a 4,095-point convergence check. The standalone generator has matching
defaults. Historical 4,095-point results remain tied to the original cache.

## Lid-driven cavity

`experiments.pinns.lid_driven_cavity_pinn.solve_cavity()` solves steady
incompressible flow in the unit square with a vorticity-streamfunction Newton
method: central differences, ψ = 0 on the walls, and Thom wall vorticity.
The training cache uses the smoothed lid from Wang et al. (arXiv:2502.00604),

```text
u(x, 1) = 1 - cosh(C0 (x - 1/2)) / cosh(C0 / 2),    C0 = 50,
```

on a 129×129 grid at Re = 5000. The cache name starts with
`lid_driven_cavity_v1_` and includes Reynolds number, grid size, and `C0`.
Generation is a continuation in Reynolds number. The default 129×129 field
takes well under a minute; later runs read the cache. Relative L2 during
training scores velocity magnitude on this grid.

The classical Ghia, Ghia & Shin (1982) centerline is a different boundary
condition: a unit lid with discontinuous corners. `solve_cavity(..., lid="constant")`
is that problem, and `ghia_centerline_error` compares vertical-centerline `u`
with their Table I. On 2026-12-03 a 33×33 Re=100 solve differed from that
table by at most 8.9e-3. A 129×129 Re=5000 solve, the resolution of the
training grid, differed by 0.050 RMS and 0.083 at the worst tabulated point.
Ghia's own high-Re profiles used 257 points, so this second-order field is a
coarser reference than theirs. It is the training target only for the
smoothed lid, not for the classical corner singularity.

## Burgers

`experiments.pinns.burgers_pinn.burgers_reference()` generates the solution via
the Cole–Hopf integral with 256-point Gauss–Hermite quadrature. Coordinates and
values default to float64 on the existing 101-time × 1024-space evaluation grid.
Generation takes seconds on CPU and requires the `experiments` dependencies.
To generate or load the default cache without training:

```bash
uv run --extra experiments python -c 'from experiments.pinns.burgers_pinn import burgers_reference; burgers_reference()'
```

The cache name starts with `burgers_cole_hopf_v1_` and includes grid size,
viscosity, quadrature order, and dtype. Matching metadata is required even for
an explicit cache path. Old `burgers_reference_nx*.pt` spectral caches are not
used by this generator.

For `nu = 0.01/pi` and `t` in `[0, 1]`, orders 256 and 512 agree within `1e-14`
absolute error across the default grid. Independent 90-digit Fourier/Bessel
spot checks agree within `1e-14`, including near the shock. These are numerical
validation results, not a rigorous uniform error bound. Other viscosities or
time intervals need separate convergence checks. Regression checks live in
`tests/test_burgers_reference.py`.

The previous 1024-point spectral cache had about `1.3993e-6` relative L2 error
and `1.9391e-5` maximum absolute error. The cached original JAXPI `burgers.mat`
has about `4.0053e-5` relative L2 error against Cole–Hopf on its own grid.

New Burgers runs use the float64 Cole–Hopf reference for `rel_l2`, perform error
arithmetic in float64 on CPU, and log `reference_method`, `reference_dtype`,
quadrature order, and grid size. Model inference retains the training dtype:
pass `float64` for double-precision training and inference. The optional
`rel_l2_jaxpi` still measures against the original JAXPI dataset. Historical
logs retain their previous reference and should not be compared at the
`1e-6` scale without rescoring saved models.

Integral formulation: [Burkardt's Burgers exact solution implementation](https://people.sc.fsu.edu/~jburkardt/py_src/burgers_exact/burgers_exact.py),
which cites Basdevant et al., *Spectral and finite difference solutions of the
Burgers equation* (1986). This generator uses converged high-order quadrature,
rather than that implementation's default order of eight.

## Kuramoto–Sivashinsky

`ks_pinn` builds a float64 Fourier pseudospectral reference with ETDRK4 and
two-thirds dealiasing. The cache name records the regime coefficients, the
spatial interval, `t_end`, the mode count, the requested step, and the number
of stored frames. The trajectory always starts at physical time 0, including
when training starts later and takes its initial condition from a later frame.
The periodic grid does not repeat the endpoint. Regression checks live in
`tests/test_ks_pinn.py`.
