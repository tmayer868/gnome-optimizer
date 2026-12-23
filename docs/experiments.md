# Experiments

Run modules from the repository root. Each runner reads a Python dictionary
from [experiments/configs](../experiments/configs/README.md). Use
`--config path/to/config.py` to supply a complete replacement.

## Physics-informed neural networks

All 17 PINNs support `gnome`, `soap`, `soap+ssbroyden` and `adamw`.
Choose the optimizer at the top level. Edit its block under `optimizers` to
change the schedule or hyperparameters. See [PINN options](pinn_options.md),
[SS-Broyden](soap_ssbroyden.md) and [reproduction](reproduction.md).

**PINNs** (need the `experiments` extra; references are generated or downloaded
automatically on first run):

```bash
# Edit experiments/configs/pinns/poisson_pinn.py: optimizer='gnome', steps=50000
uv run --no-sync python -m experiments.pinns.poisson_pinn
# Edit experiments/configs/pinns/burgers_pinn.py: optimizer='gnome', steps=75000
uv run --no-sync python -m experiments.pinns.burgers_pinn
# Edit experiments/configs/pinns/heat2d_pinn.py: optimizer='gnome', dtype='float64'
uv run --no-sync python -m experiments.pinns.heat2d_pinn
# Edit experiments/configs/pinns/heat5d_pinn.py: optimizer='gnome', dtype='float64'
uv run --no-sync python -m experiments.pinns.heat5d_pinn
# Edit experiments/configs/pinns/navier_stokes_pinn.py: optimizer='gnome', steps=200000
uv run --no-sync python -m experiments.pinns.navier_stokes_pinn
# Edit experiments/configs/pinns/lid_driven_cavity_pinn.py: optimizer='gnome', re=5000
uv run --extra experiments -m experiments.pinns.lid_driven_cavity_pinn
# Edit experiments/configs/pinns/ks_pinn.py: regime, t_start, and t_end
uv run --extra experiments -m experiments.pinns.ks_pinn
```

`lid_driven_cavity_pinn.py` is the steady cavity at Re = 5000 from
[Wang et al., Table 3](https://arxiv.org/html/2502.00604v2). The top wall uses
their smoothed lid with `C0=50`; the other walls are no-slip. Relative L2
scores velocity magnitude against a cached vorticity-streamfunction reference,
generated on first use. The loss pins `p(0, 0) = 0` because pressure is only
fixed up to a constant. The network, batch sizes, and static block weights are local defaults.
Reaching the paper's 3.99e-2 SOAP figure also requires its PirateNet trunk
and gradient-norm balancing.

`ks_pinn.py` is the one-dimensional Kuramoto–Sivashinsky equation from
[Wang, Sankaran, and Perdikaris](https://arxiv.org/abs/2203.07404). `regime`
selects the regular or chaotic coefficients and initial condition. `t_start`
and `t_end` set the training window without changing those coefficients. The
default periodic embedding enforces the spatial period, and the loss is the
PDE residual plus the initial condition over that whole window. A Fourier
ETDRK4 reference is generated from physical time zero on first use.

Heat 2D implements the benchmark from [Wang et al., Table 2](https://arxiv.org/html/2502.00604v2#S5.T2).
Here "2D" counts time and one spatial coordinate: `u_t = 0.25 u_xx` on
`(t, x) ∈ [0, 1]²`, with initial value `sin(πx)` and zero spatial boundary values.
The exact reference is `exp(-π²t/4) sin(πx)`, as specified in
[Müller & Zeinhofer, §4.3](https://proceedings.mlr.press/v202/muller23b/muller23b.pdf).
The default MLP is `[2, 256, 256, 256, 1]`; sampling counts, schedules, and training
budget are local defaults rather than a reproduction of the full paper protocol.

`heat5d_pinn.py` implements the **four-spatial-dimensional heat equation** from
[Dangel et al., NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/3d27d607586984908900eaa8ce19c96c-Abstract-Conference.html).
Its five inputs are `(t, x1, x2, x3, x4)`, all in `[0, 1]`, and the PDE is
`u_t = 0.25 Σ_i u_xixi`. The initial value is `Σ_i sin(2x_i)`, with
nonhomogeneous Dirichlet values `exp(-t) Σ_i sin(2x_i)` on all eight spatial
faces. Relative L2 uses that analytic reference over the full space-time domain.
Evaluation uses `n_eval=30000` fixed, uniformly random space-time points,
with a separate `eval_seed=1234`. The same points are reused throughout
training and across runs, without consuming the training random stream.
The sample count, seed, and `eval_sampling="fixed_uniform"` are recorded in logs.
Architecture, training budgets, and equal PDE/IC/BC loss weights are local
choices; the K-FAC paper supplies the benchmark problem.

`fokker_planck9d_pinn.py` implements the **nine-spatial-dimensional logarithmic
Fokker–Planck equation** from the same paper. Inputs are `(t, x1, ..., x9)`,
with time in `[0, 1]` and each spatial coordinate in `[-5, 5]`. The unknown is
the log-density of an isotropic Ornstein–Uhlenbeck process,
`q_t = 9/2 + (1/2) ∇q·x + ||∇q||² + Δq`, and the exact density is
`Normal(0, v(t) I)` with `v(t) = exp(-t) + 2(1 - exp(-t))`. The loss is the
PDE residual plus the initial condition; the cube faces have no boundary
condition. Relative L2 uses 30,000 fixed uniform points and `eval_seed=1234`.
Batch counts match the paper (`n_pde=3000`, `n_ic=1000`). The uniform MLP and
step budget are local, and batches are redrawn every step.

```bash
# Edit experiments/configs/pinns/fokker_planck9d_pinn.py: optimizer='gnome', dtype='float64'
uv run --no-sync python -m experiments.pinns.fokker_planck9d_pinn
```

`heat_6d.py` uses six inputs `(t, x1, x2, x3, x4, x5)` for a
forced heat equation on the 5D unit ball with time in `[0,1]`. Its exact
solution is `exp(||x||²/2+t)`, diffusivity is `1/5`, and the
boundary condition is the outward Neumann flux `exp(1/2+t)`. Interior
and evaluation points are uniform in ball volume; boundary points are uniform
on the sphere. It supports the same optimizers and residual partitions as Heat 5D.

```bash
# Edit experiments/configs/pinns/heat_6d.py
uv run --extra experiments -m experiments.pinns.heat_6d
```

Burgers uses a float64 Cole–Hopf reference for `rel_l2`. Set `dtype="float64"` for
double-precision training and inference as well. The additional `rel_l2_jaxpi`
metric uses the original JAXPI dataset. See the
[reference documentation](../experiments/reference_solutions/README.md) for
accuracy checks and differences from historical spectral-reference results.

## Neural operators

The [operator configs](../experiments/configs/operators/) cover Darcy flow,
airfoil and pipe flow. Preview their presets with
`uv run --no-sync python scripts/sweep.py --suite operators`.

## Language, vision and tabular tasks

**WikiText-103 GPT** (needs the `llm` extra + a GPU; downloads the dataset on first run):

```bash
# Edit experiments/configs/transformers/wikitext_gpt.py: optimizer='gnome_hutchinson', max_steps=30000
uv run --no-sync python -m experiments.transformers.wikitext_gpt
```

`optimizer` is `gnome_hutchinson`, `gnome_fisher`, `soap`, or `adamw`. Cross-entropy
gradients don't vanish at the optimum, so here *every* optimizer (Gnome included) uses a
cosine schedule.

**Modded-NanoGPT optimization benchmark** (Track 3; automatic CUDA/MPS/CPU selection):

```bash
# Tiny offline development check, using MPS when available.
# Edit experiments/configs/transformers/modded_nanogpt.py: preset='dev', synthetic=True
uv run --no-sync -m experiments.transformers.modded_nanogpt

# Full benchmark model/data on one CUDA GPU, with gradient accumulation.
# Edit experiments/configs/transformers/modded_nanogpt.py: optimizer='muon', download_shards=20, steps=3250, save_checkpoint=True
uv run --extra nanogpt -m experiments.transformers.modded_nanogpt
```

Choose `muon`, `gnome_hutchinson`, `gnome_fisher`, `soap`, or `adamw`.
The full preset preserves the upstream model, FineWeb token stream, global
batch, and validation budget. Initialization follows WikiText: std 0.02
embeddings/linear weights, depth-scaled residual projections, zero biases,
and unit normalization gains. Gnome uses an additional curvature pass, so its
results are research comparisons and **do not qualify for the official track's
single-pass rule**. The development preset is also distinct from the benchmark.
See [protocol, Thunder Compute commands, and validation notes](modded_nanogpt.md).

**CUB-200-2011 bird classification** (needs the `vision` extra):

```bash
# Edit experiments/configs/resnets/cub200.py: optimizer='gnome_hutchinson', download=True, save_checkpoint=True
uv run --extra vision -m experiments.resnets.cub200
```

The [official dataset](https://www.vision.caltech.edu/datasets/cub_200_2011/)
contains 200 bird species. `download` retrieves the approximately 1.2 GB archive
from [CaltechDATA](https://data.caltech.edu/records/65de6-vp158), verifies its MD5,
and extracts it under `experiments/data`. For existing data, `data_dir` accepts
the `CUB_200_2011` directory or its parent; subsequent runs need no download flag.

The experiment uses the official train/test split and only species labels.
It trains from scratch with the shared GELU ResNet trunk, a 7×7 stride-2 stem
and max-pool for larger images, and GroupNorm by default. Defaults are ResNet-18,
224×224 crops, batch size 32, and 100 epochs. CUB owns its augmentation policy:
random resized crops (area fraction 0.2–1.0, aspect ratio 3/4–4/3), horizontal
flips (p=0.5), and color jitter (brightness/contrast 0.2, saturation 0.1, no hue
shift). Crops resize to `image_size` (224 by default). Evaluation uses
resize/center-crop. `no_augment` disables all three random transformations.
The full policy is recorded in run metadata.
All images use fixed ImageNet channel normalization.

To fine-tune an ImageNet-pretrained ResNet-18:

```bash
# Edit experiments/configs/resnets/cub200.py: optimizer='gnome_hutchinson', model='resnet18_pretrained', save_checkpoint=True
uv run --extra vision -m experiments.resnets.cub200
```

`arch` is an alias for `model`. This option uses torchvision's standard
ReLU ResNet-18 with `IMAGENET1K_V1` weights, retains BatchNorm by default, and
replaces the classifier with a fresh 200-class head. All layers are fine-tuned.
Weights download automatically once into the PyTorch cache, independently of
the dataset's `download` flag. Explicit `norm=gn` converts BatchNorm to
GroupNorm, copying affine parameters and discarding running statistics.
Run metadata records the weight source and normalization. Existing model
choices continue to train from scratch with GroupNorm by default.

Choose `gnome_hutchinson`, `gnome_fisher`, `soap`, or `adamw`; all receive the
same warmup/cosine schedule. All support GroupNorm or BatchNorm. Gnome draws its auxiliary
samples from the intact main batch. Its auxiliary forward uses batch statistics
without updating BatchNorm's running mean, variance, or batch counter; only the
main forward updates those buffers. CUB owns its optimizer factory and
convolution-factor partition settings, with no dependency on the CIFAR-100 module.
`merge_dims` selects `none`, `greedy`, `spatial`, or `patch` partitions.
`model=resnet12` selects a smaller model; `workers=4` enables parallel image
loading. `max_steps=10, warmup_steps=0` is useful for a short diagnostic run.

Runs write to `runs/cub200/`. Each epoch reports test cross-entropy, top-1 and
top-5 as `val` metrics; metadata explicitly identifies the official test split.
`train_eval_loss`, `train_eval_top1`, and `train_eval_top5` score the training
set with the same deterministic evaluation transform, exposing the generalization
gap. Accuracy values are fractions. `training_seconds` excludes evaluation time;
the final record also includes total wall time. `save_checkpoint` saves the
final model, optimizer state, and configuration alongside the JSONL. The test
set does not select the saved checkpoint or control early stopping.

**Covertype tabular classification** (no additional dependencies):

```bash
# Edit experiments/configs/tabular/covertype.py: optimizer='gnome', save_checkpoint=True
uv run --no-sync python -u -m experiments.tabular.covertype
```

Choices are `gnome` (Hutchinson), `gnome_hutchinson`, `gnome_fisher`, `adamw`,
`soap`, and `muon`. A width-256 residual MLP trains with a fixed stratified
70/15/15 split, training-only feature standardization, and warmup + cosine decay.
The dataset downloads once and is cached locally. Device selection prefers CUDA,
then MPS, then CPU. See [docs/covertype.md](covertype.md) for commands,
optimizer routing, and the split protocol.

**Otto Group product classification** (same tabular model and optimizer choices):

```bash
# Edit experiments/configs/tabular/otto.py: optimizer='gnome', save_checkpoint=True
uv run --no-sync python -u -m experiments.tabular.otto
```

Automatically downloads the labeled data from OpenML, or accepts Kaggle
`train.csv` via `data_file`. The 93 count features receive `log1p` and
training-only standardization; the nine-class model reports cross-entropy and
accuracy on a fixed 70/15/15 split. See [docs/otto.md](otto.md).



### CUB-200 vision transformer (Python configuration)

The ViT experiment supports AdamW, SOAP, Gnome, and Muon. Edit
[`experiments/configs/transformers/cub200_vit.py`](../experiments/configs/transformers/cub200_vit.py)
to select the optimizer and configure the model, dataset, training, and outputs:

```bash
uv run --extra vision -m experiments.transformers.cub200_vit
```

Set `data.data_dir` to your CUB directory or set `data.download` to `True`.
The default is a ViT-Tiny-sized model trained from scratch. Muon updates the
encoder's attention/MLP matrices, with AdamW for embeddings, normalization,
biases, and the output head. Each optimizer has its own settings dictionary.
The only runner option is `--config path/to/run.py` for a different complete
config. See [the experiment documentation](cub200_vit.md) for details.
