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


@pytest.mark.parametrize('chunk', [1, 3, 32])
def test_engdw_jacobian_and_update(chunk):
    from torch.nn.utils import parameters_to_vector

    torch.manual_seed(42)
    model = heat.PINN(hidden=3, depth=3).double()
    batch = heat.sample_batch(5, 3, 2, torch.device('cpu'), torch.float64)
    residual, jacobian = heat.make_engdw_functions(model, chunk)
    params = dict(model.named_parameters())
    stacked = heat.stacked_residuals(model, batch)
    expected = stacked.flatten() / math.sqrt(stacked.numel())
    torch.testing.assert_close(residual(params, batch).flatten(), expected,
                               rtol=1e-12, atol=1e-12)
    J = torch.stack([
        torch.cat([g.flatten() for g in torch.autograd.grad(
            row, tuple(params.values()), retain_graph=True)]) for row in expected
    ])
    actual = jacobian(params, batch)
    torch.testing.assert_close(torch.cat([actual[k].flatten(1) for k in params], 1),
                               J, rtol=1e-10, atol=1e-11)
    theta = parameters_to_vector(model.parameters()).detach().clone()
    damping, lr = 1e-3, 0.05
    # Independent parameter-space least squares vs ENGD-W's sample-space solve.
    matrix = torch.cat((J, math.sqrt(damping) * torch.eye(theta.numel(), dtype=theta.dtype)))
    rhs = torch.cat((expected.detach(), torch.zeros_like(theta)))
    delta = torch.linalg.lstsq(matrix, rhs, driver='gelsd').solution
    opt = heat.ENGDW(model, residual, jacobian_fn=jacobian, lr=lr, damping=damping)
    assert opt.step(batch) == pytest.approx(expected.square().sum().item())
    torch.testing.assert_close(parameters_to_vector(model.parameters()), theta - lr * delta,
                               rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize('fixed', [False, True])
@pytest.mark.parametrize('line_search', [False, True])
def test_engdw_training(tmp_path, monkeypatch, fixed, line_search):
    monkeypatch.setattr(heat, 'pick_device', lambda: torch.device('mps'))
    training, validation = [], []
    original_step, original_terms = heat.ENGDW.step, heat.term_losses

    def step(self, batch):
        training.append(tuple(t.clone() for block in batch for t in block))
        return original_step(self, batch)

    def terms(model, batch):
        validation.append(batch[0][0].clone())
        return original_terms(model, batch)

    monkeypatch.setattr(heat.ENGDW, 'step', step)
    monkeypatch.setattr(heat, 'term_losses', terms)
    args = heat.parse_args(dict(
        optimizer='engdw', dtype='float32', hidden=3, depth=3, steps=3,
        n_pde=5, n_ic=3, n_bc=2, n_eval_t=5, n_eval_x=9, log_every=2,
        engdw_chunk=3, engdw_damping=0.001, engdw_momentum=0.9,
        engdw_fixed=fixed, engdw_line_search=line_search,
        lr=0.05, quiet=True, runs_dir=str(tmp_path),
    ))
    threads, dtype = torch.get_num_threads(), torch.get_default_dtype()
    torch.set_num_threads(1)
    try:
        records = [json.loads(line) for line in Path(heat.train(args)).read_text().splitlines()]
    finally:
        torch.set_num_threads(threads)
    assert torch.get_default_dtype() == dtype
    cfg = records[0]['hyperparameters']
    assert cfg['dtype'] == 'float64' and cfg['device'] == 'cpu'
    assert cfg['opt.schedule'] == 'none' and cfg['opt.weight_decay'] == 0
    assert cfg['opt.momentum'] == 0.9 and cfg['opt.damping'] == 0.001
    assert cfg['n_pde_aux'] == cfg['n_ic_aux'] == cfg['n_bc_aux'] == 0
    assert cfg['fixed_dataset'] == fixed
    assert all(torch.equal(a, b) for a, b in zip(training[0], training[1])) == fixed
    assert all(t.dtype == torch.float64 for t in training[0])
    assert not torch.equal(validation[0], training[0][0])
    assert not torch.equal(validation[0], validation[1])
    metrics = [r['metrics'] for r in records if r['type'] == 'train']
    assert len(metrics) == 3 and all(math.isfinite(m['loss']) for m in metrics)
    assert all(m['lr'] in (cfg['opt.ls_grid'] if line_search else [0.05]) for m in metrics)
    assert [r['step'] for r in records if r['type'] == 'val'] == [2, 3]
    assert records[-1]['completed'] and math.isfinite(records[-1]['final_rel_l2'])


@pytest.mark.parametrize('overrides', [
    {'engdw_damping': 0}, {'engdw_damping': float('nan')},
    {'engdw_momentum': 1}, {'engdw_momentum': -0.1}, {'engdw_chunk': 0},
    {'lr': 0}, {'diagnostics_every': 1},
    {'optimizer': 'adamw', 'engdw_fixed': True},
])
def test_invalid_engdw_config(overrides):
    with pytest.raises(SystemExit):
        heat.parse_args({'optimizer': 'engdw', **overrides})
