# Modded-NanoGPT optimization experiment

This experiment ports the [Track 3 optimization benchmark](https://github.com/KellerJordan/modded-nanogpt/tree/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_3_optimization).
The pinned reference is revision `4ea6b937337a4889b8cfe3f38a93d120048d8f71`.
The unmodified source and MIT license are in
`experiments/transformers/modded_nanogpt_reference/`.

The published tuned Muon + auxiliary AdamW baseline (result #36) reports
3.2787 validation loss at 3,250 steps over ten trials. Our `optimizer=muon`
uses its architecture, optimizer settings, LR schedule, and reference
zero-projection initialization described below.
The port has not yet been validated with a full CUDA training run; a local
plumbing check is not a reproduction of that result.

## Protocol

| Setting | Benchmark default |
|---|---|
| Data | `kjj0/fineweb10B-gpt2`, official pretokenized FineWeb shards |
| Vocabulary | 50,304 output classes |
| Model | 12 layers, width 768, 6 attention heads of width 128 |
| Context | 1,024 tokens |
| Global training batch | 524,288 tokens = 512 sequences |
| Validation | Fixed first 10,485,760 tokens from the validation stream |
| Target | Validation cross-entropy below 3.28 |
| Schedule | Constant LR, then linear decay over the final 70%; no warmup |
| Default budget | 3,250 steps, fixed in advance |

The architecture uses trainable RMSNorm gains, Q/K RMS normalization,
half-truncated rotary embeddings, attention scale 0.12, ReLU-squared MLPs,
untied input/output embeddings, and the reference soft-capped logits.
The default reference initialization starts all biases at zero.
The portable model's forward loss and gradients are checked against the saved
upstream architecture with identical weights loaded into both models.

All optimizers see the same sequential batches. Training drops shard tails
using the reference boundary rule, then advances to the next shard. It never
wraps: insufficient tokens fail before allocating the model. Validation always
uses the same slice and includes partial evaluation microbatches with token
weighting. There is no validation-based early stopping or checkpoint selection.

## Gnome comparisons and eligibility

The official track prohibits additional forward/backward passes. Existing
Gnome computes an additional curvature pass, so **Gnome results from this runner
do not qualify for that leaderboard**. They are useful comparisons on the same
model/data/global batch, with extra compute explicitly recorded. Changing the
optimizer to meet that rule is separate research work.

The official statistical criterion is
`(3.28 - mean_final_loss) * sqrt(number_of_trials) >= 0.004`, using
non-cherry-picked trials and a common stopping step. A single threshold crossing
does not establish an accepted result. Submissions also require all source code
inline in the upstream logfile format. This runner instead produces the project's
JSONL logs plus a source ZIP, and marks every run `submission_ready=false`.

Gnome Fisher/Hutchinson and SOAP apply to all model parameters by default.
GNOME-H uses auxiliary AdamW as described below. Gnome and
SOAP spend their first call initializing preconditioners. That call counts toward
the step and data budgets. Their starting hyperparameters are exploratory,
not claimed to be tuned benchmark baselines. The standalone AdamW option is
also an exploratory baseline, not a reproduction of an accepted Adam record.

Muon applies only to hidden matrices, with the reference's separate AdamW groups
for token embeddings, output weights, and all 1D parameters. It retains summed
token gradients, as upstream does. Gnome uses token-mean gradients to match
its curvature normalization. Clipping is off by default.

## Thunder hybrid GNOME-H

Run this from the repository root on a CUDA instance with `uv` installed.

```bash
./scripts/run_thunder_hybrid.sh
```

The default is the full 162,354,816-parameter model with 512 sequences of
1,024 tokens per step, microbatch size 16 and 1,638,400,000 training tokens.
Use `./scripts/run_thunder_hybrid.sh --small` for the 49,326,720-parameter
comparison with 256 sequences of 128 tokens, microbatch size 8 and 102,400,000
training tokens. Both presets run 3,125 steps with BF16 and compilation.
The runner downloads missing FineWeb shards automatically.

| Parameters | Optimizer | Initial LR | Schedule |
|---|---|---:|---|
| Attention and MLP matrices | GNOME-H by default, GNOME with `--gnome` | 0.018 by default, 0.002 with `--gnome` | Polynomial over 3,200 steps (3,072 with `--3k`) |
| Output projection weight | GNOME | 0.003 (default), 0.002 (other presets) | Linear cooldown by default, polynomial with `--3k` and `--gnome` |
| Embeddings | AdamW | 0.3 | Linear cooldown |
| Biases and RMSNorm gains | AdamW | 0.01 | Linear cooldown |

Run `./scripts/run_thunder_hybrid.sh --gnome` for the full-size ablation with
ordinary GNOME on both hidden matrices and the output weight. Both groups
can change norm and use `0.002 * (1 - t / 3200) ** 1.25` for all 3,125 updates.
This preset inherits SOAP basis transport and the AdamW schedule from `--3k`.
The configuration lives in
`experiments/configs/transformers/modded_nanogpt_hybrid_gnome.py`.

Use `./scripts/run_thunder_hybrid.sh --3k` to target validation loss below
3.28 within 3,000 steps (1,572,864,000 training tokens). This preset sets
`head_uses_hidden_schedule=True`. The GNOME-H hidden matrices and ordinary
GNOME head multiply their initial rates (0.018 and 0.002, respectively)
by `(1 - t / 3072) ** 1.25`. Both groups use `basis_transport='soap'`
to move their moments when the basis changes. They still build the basis
from the Hutchinson surrogate (`use_soap_basis=False`).
The AdamW embeddings and scalars keep the
published SOAP-H schedule with `aux_lr_steps=3125` and `cooldown_frac=0.4`.
The trust radius reaches 1 at step 700.
The default launch keeps the 3,125-step schedule.

The linear cooldown multiplies each initial rate by `min(1, (1 - t / 3125) / 0.4)`
at zero-based update `t`. It starts at 1,875 and reaches zero at 3,125.
The last update of a 3,000-step run uses 10.08% of the initial AdamW rates.
All groups use zero weight decay. The GNOME groups share one five-sequence
Hutchinson pass and use token-mean gradients, epsilon 1e-24 and coordinate
clipping at ±1 for `--gnome`, `--3k` and `--resume-3k`, or ±0.2 for the other Thunder
presets. With `--gnome`, `--3k` and `--resume-3k`, both GNOME groups use fixed
`(beta1, beta2, shampoo_beta) = (0.9, 0.95, 0.95)` and `norm_free=True`.
GNOME normalizes each tensor's squared, rotated surrogate gradients by their
L2 norm before updating the curvature average. Other Thunder presets keep
`(0.9, 0.99, 0.99)` and `norm_free=False`.
On the full model, both GNOME groups use log-cosine trust radius decay from
100 at step 0 to 10 at step 350 and 1 at step 700, then hold at 1.
The small preset keeps the radius fixed at 1 throughout training.
In the default, small and 3k presets, only the hidden matrices preserve their Frobenius norms. Both GNOME
groups initialize their bases on the first update. AdamW uses summed gradients,
betas (0.8, 0.95) and epsilon 1e-10.

Each launch starts a fresh run with its own rolling checkpoint. Set
`resume_from` in the matching hybrid config to continue a hybrid run.
Checkpoints with an AdamW head lack the GNOME head state required to resume.

To continue from an existing `--3k` checkpoint, run
`./scripts/run_thunder_hybrid.sh --resume-3k path/to/checkpoint.pt`.
Both GNOME groups continue the original `(1 - t / 3072) ** 1.25` schedule.
For a checkpoint with `s` completed updates, the first resumed update uses
`t = s`. AdamW uses the SOAP-H cooldown at that same index. Resuming an older
checkpoint keeps its optimizer moments and applies the current preset's betas
and schedules at the saved step. The resumed run writes a separate rolling checkpoint.

## Experimental GNOME-H

From the repository root, run the GNOME-H config on one GPU.

```bash
uv run --extra nanogpt python -u -m experiments.transformers.modded_nanogpt \
  --config experiments/configs/transformers/modded_nanogpt_gnome_h.py
```

The preset follows [Track 3 #27, SOAP-H trial 1](https://github.com/KellerJordan/modded-nanogpt/blob/master/records/track_3_optimization/results/20260518_soaph/SOAPH_run1.txt#L430-L612)
with GNOME-H on the hidden matrices. It uses seed 1, CUDA compilation, BF16
embeddings, and 32 microbatches of 16 sequences. Validation runs before
training, every 125 steps until the last 10%, every 25 steps thereafter, and
at step 3,125. The published trial used a single H100 NVL. If memory is tight,
lowering `microbatch_size` preserves the global token budget but changes
accumulation order.

| Parameters | Optimizer | Initial LR | Schedule (zero-based step t) |
|---|---|---:|---|
| Attention and MLP matrices | GNOME-H | 0.018 | Multiply by `(1 - t / 3200) ** 1.25` |
| Token embeddings | AdamW | 0.3 | Constant, then linear decay over final 40% |
| Output head weight | AdamW | 0.003125 | Same AdamW schedule |
| Biases and RMSNorm gains | AdamW | 0.01 | Same AdamW schedule |

All groups use zero weight decay. AdamW uses betas (0.8, 0.95), epsilon
1e-10, and summed token gradients from the shared main backward pass. AdamW
updates on the first step while Gnome initializes its basis. For Gnome only,
the runner divides the accumulated gradients by the global token count to
match its GGN normalization. Gnome uses betas (0.9, 0.99), factor decay 0.99,
epsilon 1e-8 and a basis refresh every step. With `use_soap_basis=False`,
the Hutchinson surrogate gradient supplies both the Kronecker factors and
the diagonal curvature estimate. This pass uses five sequences before either
optimizer updates. The GNOME-H preset enables `coordinate_clip=True` to
clamp the damped direction to ±1 in the rotated basis before Hyperball
rescales the update and restores each weight norm.

### Trust-region schedule

The GNOME-H config uses `trust_region_max=100.0`, `trust_region_min=1.0`
and `trust_region_decay_steps=500`. At zero-based step `k`, set
`t = min(k / 500, 1)` and `alpha = (1 + cos(pi * t)) / 2`. The radius is
`min_radius * (max_radius / min_radius) ** alpha`. It is 100 at initialization,
10 at step index 250 and 1 from index 500 onward. Training logs count completed
steps starting at 1, so these correspond to rows 1, 251 and 501. Each training
row records the applied `trust_region` and all four learning rates.

The schedule changes only Gnome's damping constraint. The AdamW groups and
learning-rate schedules are independent. To repeat a fixed-radius run, set
`trust_region_decay_steps=0` and set `trust_region` to the desired radius.
With scheduling off, `trust_region=0` skips the solve. Coordinate clipping
remains independently configurable.

With `hyperball=True`, `hyperball_lr`, `hyperball_lr_steps` and `lr_pow`
control hidden updates. The auxiliary groups use `embed_lr`, `head_lr`,
`scalar_lr`, `lr_schedule` and `cooldown_frac`. The base `lr` is unused.
Disabling Hyperball restores the original all-Gnome optimizer path.

The `soap_h` option starts with PyTorch's default linear initialization and
scales attention output weights by 1.25, MLP input weights by 1.5, and MLP output
weights by 3. Projection biases and the language-model head start at zero,
unless `head_init_std` overrides the head weights. Q, K, V and MLP input biases
retain their default random draws. RMSNorm gains start at one. The model resets
on the training device after casting the embedding, as in SOAP-H.
Hyperball requires nonzero hidden projections because a matrix initialized at
zero would be constrained to remain zero.

### RTX 3070 memory test

To try the full model on an 8 GiB card, use the smaller microbatch preset.

```bash
uv run --extra nanogpt python -u -m experiments.transformers.modded_nanogpt \
  --config experiments/configs/transformers/modded_nanogpt_gnome_h_3070.py
```

Each step processes 512 sequences one at a time. The curvature pass still
samples five sequences. With `aux_microbatch_size=1`, GNOME sums five
surrogate gradients scaled by `1/sqrt(5120)` before computing curvature.
`aux_vocab_chunk_size=4096` limits temporary tensors for the random signs
and projection. The logits, softmax and projection coefficient still cover
the full vocabulary. Chunking can change random draws and rounding.

With either option enabled, CUDA training logs include the process's peak
PyTorch allocations and allocator reservations in GiB. Check both after
several steps so the optimizer state and update workspace are included.
CUDA overhead and other applications also use VRAM. An 8 GiB fit is unverified.

## Compare SOAP-H and GNOME-H on the 49M model

On the 8 GB RTX 3070, run one preset at a time from the repository root.
Both CUDA presets use BF16 and compile the model.

```bash
uv run --extra nanogpt python -u -m experiments.transformers.modded_nanogpt \
  --config experiments/configs/transformers/modded_nanogpt_soap_h_local_cuda.py

uv run --extra nanogpt python -u -m experiments.transformers.modded_nanogpt \
  --config experiments/configs/transformers/modded_nanogpt_gnome_h_local_cuda.py
```

On Apple Silicon, use these FP32 presets for eager execution on MPS.

```bash
uv run --extra nanogpt python -u -m experiments.transformers.modded_nanogpt \
  --config experiments/configs/transformers/modded_nanogpt_soap_h_local.py

uv run --extra nanogpt python -u -m experiments.transformers.modded_nanogpt \
  --config experiments/configs/transformers/modded_nanogpt_gnome_h_local.py
```

All four configs share the model and FineWeb data settings in
`modded_nanogpt_gnome_h_local.py`. Each run writes its own rolling checkpoint.
The separate `modded_nanogpt_gnome_h_3070.py` preset still uses the full 162M model.

| Setting | Both local runs |
|---|---|
| Model | 49,326,720 parameters, 6 blocks, width 384, 3 heads of width 128 |
| Vocabulary and context | 50,304 classes, 128 tokens |
| Training batch | 32,768 tokens in 32 microbatches of eight sequences (256 sequences per step) |
| Validation | Fixed first 655,360 tokens, 20 times the training batch |
| Budget | 3,125 steps, 102,400,000 training tokens |
| Shared settings | Seed 1, SOAP-H initialization, AdamW groups and LR schedules from #27 |

The [published SOAP-H implementation](https://github.com/KellerJordan/modded-nanogpt/blob/master/records/track_3_optimization/results/20260518_soaph/SOAPH_run1.txt#L145-L362)
uses summed gradients for all parameters. `optimizer='soap_h'` applies SOAP-H
to the six hidden matrices per block, starting on the first backward pass.
It keeps momentum in parameter coordinates with `beta1=0.95` and uses
`beta2=shampoo_beta=0.90` for both the rotated squares and the two matrix
factors. A QR iteration refreshes each basis after computing the direction,
every step by default. MPS runs the eigendecompositions and QR on CPU.
Ordinary `optimizer='soap'` is a separate baseline.

GNOME-H uses token-mean hidden gradients and five extra curvature sequences
per step. The small GNOME-H presets set `coordinate_clip_limit=0.15`, bounding
the damped coordinates at ±0.15. The full-size default remains ±1. SOAP-H does
not clip coordinates. Compare validation losses at equal training steps and check elapsed
training time separately. These smaller runs have a different token budget
and context from the published benchmark.

## Local MPS development

Offline check (no optional dependencies or data downloads):

```bash
# Edit experiments/configs/transformers/modded_nanogpt.py: preset='dev', synthetic=True, optimizer='gnome_hutchinson'
uv run -m experiments.transformers.modded_nanogpt
```

Automatic device selection prefers CUDA, then MPS, then CPU. `device=mps`,
`device=cuda`, and `device=cpu` force a device and fail if unavailable.
Auto precision is FP32 on MPS/CPU and BF16 on CUDA hardware supporting it.
Use `dtype=float32` to force FP32. BF16 mode mirrors upstream: the embedding
is BF16, other parameters remain FP32, and linear operations cast their weights
to activation precision; logits and cross-entropy are FP32. MPS/CPU Muon uses
FP32 Newton–Schulz iterations, while CUDA uses the reference BF16 iterations.
Gnome/SOAP already handle unsupported MPS eigendecompositions on CPU.

For Gnome BF16 runs, `fp32_embedding` keeps the embedding parameter and its
optimizer state in FP32, casting the gathered activations to BF16 for the model.
Initialization is drawn in FP32. Without this flag, embedding weights are then
cast to the compute dtype; with the flag, the FP32 draws are retained.
This lets small updates accumulate
instead of rounding away on every BF16 parameter update. Other parameter
tensors were already stored in FP32. The option is explicit so the default
Muon reference path retains its original parameter precision.

### Reference initialization

With `initialization='reference'`, all optimizer choices use the strategy from the pinned
`modded_nanogpt_reference/train_gpt_simple.py`:

- Token embeddings: zero-mean Gaussian with std 1.
- Attention and MLP output projections, and the language-model output head: zero.
- Other linear weights: zero-mean Gaussian with std `sqrt(0.33 / fan_in)`.
- Biases: zero. RMSNorm gains: one.
- The output head remains untied. `head_init_std` defaults to zero and can
  override just that matrix; the residual output projections remain zero.

This restores the benchmark strategy in place of the previous WikiText-style
initialization. No additional flag is needed. Initial logits are zero, giving
uniform token probabilities; gradients reach earlier layers as the zero
projections begin to learn. Gnome's update normalization preserves zero updates
without dividing by zero. Tests compare the FP32 initialization against the
saved reference initialization code and exercise the first training updates.

Logs record `initialization=reference`, `head_init_std`, `residual_init_std=0`,
and `reference_initialization_matches=true` for the default zero head. A nonzero
head override sets the match flag to false. The flag describes the initialization
strategy, not bitwise equality across devices or dtypes: draws are made in FP32
before an optional embedding cast. The architecture/data-budget match is recorded
separately, and Gnome's extra backward pass still falls outside the track's rules.
For Gnome BF16 runs, `fp32_embedding` remains useful for preserving small updates.

`preset=dev` uses two layers of width 128, context 64, 256 training tokens per
step, 512 validation tokens, and five steps. Synthetic mode also shrinks the
vocabulary to 256. These runs are explicitly marked as having a different
configuration from the benchmark. They verify code paths, not benchmark quality.

For a local run with real data:

```bash
# Edit experiments/configs/transformers/modded_nanogpt.py: preset='dev', microbatch_size=1, steps=20
uv run --extra nanogpt -m experiments.transformers.modded_nanogpt
```

## FineWeb cache

By default (`download_shards=None`), the runner downloads missing files into
`experiments/data/fineweb10B/` before training. It checks the validation shard
and walks training shards in order, counting complete batches after dropping
each shard's tail. The example above needs one training shard and one validation
shard. The default 3,250-step benchmark needs 18 training shards plus validation
(about 3.8 GB total). A complete cache works offline without Hugging Face Hub.

- Set `data_dir` to reuse an existing cache, including a persistent directory on Colab.
- Set `download_only=True` to populate the cache and exit. Reset it to `False` to train.
- Set `download_shards=N` (1–103) to fetch exactly N training shards plus validation
  in download-only mode. During training N is a minimum.
- Set `download_shards=0` to disable downloads and use local files matching
  `fineweb_train_*.bin` and `fineweb_val_*.bin`. Synthetic runs always stay offline.

The runner checks headers and byte counts. It reports malformed files without
overwriting them. These checks cannot authenticate custom data.

## Thunder Compute run

On a provisioned CUDA machine, copy/clone this project and install `uv`. No
Thunder-specific API or cloud provisioning is required. Use one GPU; this runner
does not implement multi-rank training, and rejects multi-rank `torchrun`.
Gradient accumulation preserves the global batch on one GPU. Choose enough
VRAM for model/optimizer state; reducing microbatch size only reduces activation
memory. Gnome/SOAP also store curvature factors and rotated states.

```bash
uv sync --extra nanogpt

# Muon reference optimizer settings and initialization.
# Edit experiments/configs/transformers/modded_nanogpt.py: optimizer='muon', steps=3250, microbatch_size=4, seed=0, save_checkpoint=True
uv run --extra nanogpt -m experiments.transformers.modded_nanogpt

# Gnome research comparison, including its additional curvature pass.
# Edit experiments/configs/transformers/modded_nanogpt.py: optimizer='gnome_hutchinson', steps=3250, microbatch_size=4, aux_batch_size=1, lr=0.001, fp32_embedding=True, seed=0, save_checkpoint=True
uv run --extra nanogpt -m experiments.transformers.modded_nanogpt
```

The upstream quickstart pins PyTorch 2.11 and reports a compiled A100 issue with
2.10. Use 2.11 for an initial upstream-version comparison (for example add
`--with 'torch==2.11.0'` to `uv run`). Compilation is opt-in via `compile`,
CUDA only. This port runs eagerly by default. Changing microbatch size preserves
tokens and the objective, although floating-point accumulation order can affect
numerical results. There is no claim of bitwise identity across devices.

Use multiple seeds and the same preselected step budget when assessing target
attainment. Longer runs automatically fetch additional shards as needed.

## Learning-rate schedules

`lr_schedule=linear` (default) preserves the reference schedule: optional
linear warmup, a constant learning rate, and linear decay during the final
`cooldown_frac` of training.

For linear warmup followed immediately by cosine decay, use:

```bash
--lr 0.002 --warmup-steps 30 --lr-schedule cosine --min-lr-frac 0.10
```

Warmup uses `lr / warmup_steps` on the first update and reaches `lr` on update
30 in this example. Cosine decay spans the remaining updates, reaching exactly
`0.10 * lr = 0.0002` on the last training update. `cooldown_frac` is ignored
in cosine mode; there is no constant-LR plateau. Without warmup, cosine starts
at the configured LR (a single-update run uses the final floor).

`min_lr_frac` defaults to 0.1 and must be between 0 and 1. It affects only
cosine decay, not warmup or the linear schedule. Every optimizer group receives
the same multiplier relative to its own initial LR. Schedule settings are saved
in the run configuration, and training logs contain the applied learning rate.

## Artifacts and controls

Runs write to `runs/modded_nanogpt/` and appear in `experiments.viewer`.
`scripts/sweep.py` accepts the experiment name `modded_nanogpt`.

Each JSONL captures the full resolved configuration, actual device/precision,
upstream revision, data filenames/counts, source hashes, token loss, validation
loss/perplexity, main/auxiliary token counts, and synchronized training time.
Training time excludes validation and model setup, but includes data loading,
optimizer work, and compilation encountered during training. The recorded
forward/backward token ratio describes additional input-token processing, not
an exact FLOP measurement. Gnome's auxiliary sequences are sampled without
replacement from the intact main batch using a separate RNG.

A companion source ZIP captures the experiment and optimizer code, including
uncommitted local changes. Use a Python config file to override training settings.
Architecture/data-budget overrides are reflected in
`reference_configuration_matches`; this flag is not a certification of submission
eligibility or a verification of data provenance.

### Branch from a validation checkpoint

The GNOME-H and local SOAP-H presets enable `save_checkpoint=True`. Each successful validation
replaces `runs/modded_nanogpt/<run_id>.pt` with the latest state, even if loss
increases. The console and JSONL validation records give its path.
The file contains the model, all optimizer
states, resolved configuration, completed steps, validation loss, training time,
training cursor and random generator states. Training time excludes checkpoint
writes. Older final-only files lack the stream and RNG states needed for resume.

Allow roughly 4.1 GB per trained GNOME-H run and another 4.1 GB temporarily
during each save. The runner finishes writing a temporary file before replacing
the previous checkpoint. To keep a particular step while training continues,
copy the file before the next validation.

To test a slower hidden LR decay for the last 300 updates, copy the checkpoint
at step 2,825 to `step2825.pt`. Copy the original config and add these overrides
after its `CONFIG` definition.

```python
CONFIG.update(
    resume_from="runs/modded_nanogpt/step2825.pt",
    steps=3125,
    lr_pow=1.0,
)
```

Run the module with `--config` pointing to the copy. It creates a new run ID,
log and rolling checkpoint, records the parent run and starts at update 2,826.
The parent stays intact. To save disk for a trial, set `save_checkpoint=False`
in the copy. You can still load the parent and log validation losses.

Schedules use the absolute step. `steps` is the total target. New rates,
betas, clipping, trust region and preconditioner settings take effect on the
next update with the existing moments and basis. Changing a schedule can cause
an immediate LR jump. For an unchanged control, keep the same config, including
microbatch sizes and chunking. Resume requires compatible architecture, optimizer
layout, seed, token budgets, device type, precision and training shards.
Changing GPU models or kernels can introduce numerical differences.
