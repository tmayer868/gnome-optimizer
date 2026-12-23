# Gnome

Gnome is a second-order PyTorch optimizer. It estimates Gauss–Newton
curvature in a Kronecker-factored eigenbasis and takes a damped diagonal
Newton step. See [the method](docs/method.md) for the derivation.

## Install

Dependencies are managed with [uv](https://docs.astral.sh/uv/). Clone the repo and sync:

```bash
git clone https://github.com/tmayer868/gnome-optimizer
cd gnome-optimizer
uv sync                        # the optimizer only (torch + numpy)
```

The optimizer core needs only `torch` and `numpy`. The experiments need extra packages,
installed as optional-dependency groups:

| Extra | Command | For |
|---|---|---|
| *(base)* | `uv sync` | the `gnome` optimizer package |
| `experiments` | `uv sync --extra experiments` | the PINN benchmarks (scipy, matplotlib) |
| `ssbroyden` | `uv sync --extra experiments --extra ssbroyden` | SOAP + SS-Broyden refinement |
| `llm` | `uv sync --extra llm` | the WikiText GPT benchmark (datasets, transformers) |
| `nanogpt` | `uv sync --extra nanogpt` | the Modded-NanoGPT FineWeb benchmark (huggingface-hub) |
| `vision` | `uv sync --extra vision` | image classification, including CUB-200-2011 (torchvision, Pillow) |
| `dev` | `uv sync --extra dev` | tests + notebooks (pytest, jupyter) |

Requires Python ≥ 3.10. The code auto-selects a device: CUDA if available, else Apple MPS,
else CPU.

## Using the optimizer

Gnome is closure-based. Unlike a normal optimizer, it computes the loss *internally* (it
needs to build the curvature surrogate from the model outputs), so your closures return the
model's `(y_hat, y)` — **not** a scalar loss. You pass two: a `main_closure` over the full
batch, and an `aux_closure` over a smaller batch used to estimate curvature.
The example reuses a subset of the main batch. A separate auxiliary batch also works.

```python
import torch
from gnome import Gnome

model = ...  # any nn.Module
opt = Gnome(model.parameters(), lr=1e-2, loss="mse")

for x, y in loader:
    idx = torch.randperm(x.shape[0])[:10]      # small auxiliary slice for curvature

    def main_closure():
        return model(x), y                     # (y_hat, y) on the full batch

    def aux_closure():
        return model(x[idx]), y[idx]           # (y_hat, y) on the K-sample aux slice

    loss = opt.step(main_closure, aux_closure) # returns the main loss
```

See the [usage guide](docs/usage.md) for classification losses, partitioned
residuals and diagnostics.

## Experiments

Edit the [experiment config](experiments/configs/README.md), then run the
corresponding module from the repository root.

```bash
uv sync --locked --extra experiments --extra ssbroyden
uv run --no-sync python -m experiments.pinns.poisson_pinn
```

Each PINN supports `gnome`, `soap`, `soap+ssbroyden` and `adamw`.
Setting `soap_steps=0` runs SS-Broyden alone.

- [Benchmark guide](docs/experiments.md) and [shared PINN options](docs/pinn_options.md)
- [Reproduce a sweep](docs/reproduction.md) and [report results](docs/results.md)
- [Curvature estimator variance](docs/variance.md)

## License

MIT — see [`LICENSE`](LICENSE).
