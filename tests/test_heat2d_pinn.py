import json
import math
from pathlib import Path

import pytest
import torch
from torch import nn

from experiments.pinns import heat2d_pinn as heat


class Exact(nn.Module):
    def forward(self, t, x):
        return torch.exp(-math.pi**2 * t / 4) * torch.sin(math.pi * x)


def test_paper_solution_satisfies_pde_and_conditions():
    torch.manual_seed(0)
    pde, ic, bc = heat.sample_batch(31, 13, 20, torch.device('cpu'), torch.float64)
    model = Exact()
    torch.testing.assert_close(heat.exact_solution(*pde), model(*pde))
    for residual in (heat.pde_residual(model, *pde),
                     heat.ic_residual(model, *ic), heat.bc_residual(model, *bc)):
        assert residual.abs().max() < 1e-14
    # A nonzero residual independently checks the derivative directions/coefficient.
    class Polynomial(nn.Module):
        def forward(self, t, x):
            return t**2 + 3*x**2
    torch.testing.assert_close(heat.pde_residual(Polynomial(), *pde), 2*pde[0] - 1.5)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_sampling_and_equal_loss_blocks(dtype):
    torch.manual_seed(1)
    batch = heat.sample_batch(17, 7, 30, torch.device('cpu'), dtype)
    for block, count in zip(batch, (17, 7, 30)):
        for value in block:
            assert value.shape == (count, 1) and value.dtype == dtype
            assert ((value >= 0) & (value <= 1)).all()
    assert set(batch[2][1].flatten().tolist()) == {0, 1}
    model = heat.PINN(hidden=4, depth=3).to(dtype=dtype)
    residual = heat.stacked_residuals(model, batch)
    loss = residual.square().mean()
    assert loss.item() == pytest.approx(sum(heat.term_losses(model, batch).values()), rel=1e-6)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_eval_grid_reference_and_mode():
    coords, ref = heat.make_eval_set(5, 9, torch.device('cpu'), torch.float64)
    assert ref.shape == (45, 1)
    assert ref.reshape(5, 9)[0, 4] == 1
    assert ref.reshape(5, 9)[-1, 4].item() == pytest.approx(math.exp(-math.pi**2 / 4))
    model = Exact()
    for training in (True, False):
        model.train(training)
        assert heat.eval_rel_l2(model, coords, ref, batch_size=7) < 1e-15
        assert model.training == training


@pytest.mark.parametrize('optimizer', ['gnome', 'soap', 'adamw'])
@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_training_smoke(tmp_path, monkeypatch, optimizer, dtype):
    monkeypatch.setattr(heat, 'pick_device', lambda: torch.device('cpu'))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        args = heat.parse_args(dict(
            optimizer=optimizer, dtype=dtype, hidden=4, depth=3, steps=3,
            n_pde=12, n_ic=5, n_bc=6, n_eval_t=5, n_eval_x=9,
            log_every=0, warmup_steps=0, quiet=True, runs_dir=str(tmp_path),
            diagnostics_every=1 if optimizer == 'gnome' else 0,
        ))
        records = [json.loads(line) for line in Path(heat.train(args)).read_text().splitlines()]
    finally:
        torch.set_num_threads(threads)
    assert records[0]['hyperparameters']['diffusivity'] == 0.25
    assert records[0]['hyperparameters']['spatial_dimensions'] == 1
    assert records[-1]['completed']
    assert math.isfinite(records[-1]['final_rel_l2'])
    assert math.isfinite(records[-1]['final_avg_train'])
    if optimizer == 'gnome':
        assert list(tmp_path.rglob('*.diag.jsonl'))


@pytest.mark.parametrize('overrides', [
    {'n_pde': 0}, {'steps': 0}, {'depth': 1}, {'n_eval_t': 1},
    {'aux_frac': 0}, {'cosine_decay': 1.1},
    {'optimizer': 'soap', 'diagnostics_every': 1},
])
def test_invalid_config(overrides):
    with pytest.raises(SystemExit):
        heat.parse_args(overrides)
