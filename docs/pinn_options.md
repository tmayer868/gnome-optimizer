# Shared PINN options

Every runnable experiment in `experiments/pinns/` exposes the same five
optimizer choices in its Python `CONFIG`:

```python
'optimizer': 'gnome',  # adamw, soap, gnome, soap+ssbroyden, engdw
'embedding': 'none',  # none, periodic, fourier
'embed_dim': 32,      # even Fourier feature count
'embed_scale': 1.0,   # Fourier projection initialization scale
'fixed_dataset': False,
'fix_after': None,
```

Each optimizer has its own block in `CONFIG['optimizers']`. Gnome + SS-Broyden,
AdamW + L-BFGS, ENGD, and Woodbury are no longer experiment optimizer options.
The standalone optimizer implementations remain available outside these runners.

`embedding='none'` uses raw coordinates. `periodic` uses deterministic spatial
sine/cosine harmonics; time remains a raw input. `fourier` adds a frozen random
Fourier projection of these features, retaining the base features. The same
embedding is used by every optimizer, including functional ENGD-W evaluation.
For periodic problems the harmonic period equals the spatial domain length.
For Dirichlet, Neumann, and wake problems the period is twice the domain
width (the larger spatial width for the wake), keeping opposite faces
distinguishable. Their original boundary/data residuals remain in the objective.
Helmholtz's former deterministic `fourier` setting is now named `periodic`;
its default features and parameter count are preserved.

`fixed_dataset=True` reuses the complete training batch from the start.
Otherwise, `fix_after=N` resamples for N iterations and freezes the next
complete batch. `None` keeps resampling for standalone optimizers. The SOAP
hybrid always freezes by the SS-Broyden handoff, so its effective freeze step
is the earlier of `fix_after` and `soap_steps`. Validation uses independent
points. Gnome samples auxiliary subsets of the frozen main batch while
preserving coordinate tuples and residual blocks. Navier–Stokes always keeps
its sparse observations fixed; these controls apply to PDE collocation.

Set the existing `float64=True` or `dtype='float64'` precision field in the
experiment's config. Wave and Navier–Stokes now also expose `float64`.
Float64 uses CPU when the selected device is MPS. ENGD-W uses float64
throughout; SOAP + SS-Broyden also uses float64 throughout except Allen–Cahn,
which retains its optional float32 warm start and promotes by the handoff.
Allen–Cahn and KdV retain `float64_after` for staged precision. Precision
changes are local to a training invocation and do not leak into later runs.

For `soap+ssbroyden`, `steps` includes both phases. Its block supplies
`soap_steps`, `ssbroyden_lr`, and `ssbroyden_tolerance_grad`; zero SOAP steps
runs pure refinement. The SOAP schedule spans only its warm-start budget.
Install the optional Scimba backend with `uv sync --extra ssbroyden`.
See [SOAP + SS-Broyden](soap_ssbroyden.md) for pilots and memory requirements.

ENGD-W exposes `engdw_damping`, `engdw_momentum`, `engdw_line_search`, and
`engdw_chunk`. The compatibility flag `engdw_fixed` also fixes its training
dataset from the start; new configs should use the common `fixed_dataset`.
New ENGD-W paths use chunked batched autograd Jacobians of the same weighted
residuals as the other optimizers. Existing specialized per-point Jacobians
are retained where available.
