"""Four-spatial-dimensional heat benchmark: independent math and runner tests."""

import json
import math
from pathlib import Path

import pytest
import torch
from torch import nn

from experiments.pinns import heat5d_pinn as heat


class Exact(nn.Module):
    def forward(self, t, x1, x2, x3, x4):
        spatial = torch.stack((x1, x2, x3, x4), dim=0)
        return torch.exp(-t) * torch.sin(2 * spatial).sum(dim=0)


def test_exact_solution_satisfies_pde_and_conditions():
    torch.manual_seed(0)
    pde, ic, bc = heat.sample_batch(31, 13, 32, torch.device('cpu'), torch.float64)
    model = Exact()
    torch.testing.assert_close(heat.exact_solution(*pde), model(*pde), rtol=1e-13, atol=1e-14)
    for residual in (heat.pde_residual(model, *pde),
                     heat.ic_residual(model, *ic), heat.bc_residual(model, *bc)):
        assert residual.abs().max() < 1e-14
    residual, _ = heat.make_engdw_functions(model, chunk_size=3)
    assert residual({}, (pde, ic, bc)).abs().max() < 1e-14


@pytest.mark.parametrize('weights', [
    (1., 0., 0., 0.), (0., 2., 0., 0.), (0., 0., 3., 0.),
    (0., 0., 0., 4.), (1., 2., 3., 4.),
])
def test_pde_uses_all_four_spatial_second_derivatives_and_time_first(weights):
    class Polynomial(nn.Module):
        def forward(self, t, *spatial):
            return t**2 + sum(w * x**2 for w, x in zip(weights, spatial))

    torch.manual_seed(1)
    batch = heat.sample_batch(11, 3, 4, torch.device('cpu'), torch.float64)
    expected = 2 * batch[0][0] - 0.5 * sum(weights)
    model = Polynomial()
    torch.testing.assert_close(heat.pde_residual(model, *batch[0]), expected,
                               rtol=1e-13, atol=1e-13)
    residual, _ = heat.make_engdw_functions(model, chunk_size=3)
    torch.testing.assert_close(residual({}, batch)[:11] * math.sqrt(11), expected,
                               rtol=1e-13, atol=1e-13)


def test_initial_condition_independently():
    # Isolated axes and mixed angles independently check the sum and frequency 2.
    x = torch.cat((torch.eye(4, dtype=torch.float64) * (math.pi/4),
                   torch.tensor([[0., math.pi/12, math.pi/4, math.pi/6],
                                 [0., 0., 0., 0.]], dtype=torch.float64)))
    spatial = x.split(1, dim=1)
    expected = torch.tensor([[1.], [1.], [1.], [1.], [1.5 + math.sqrt(3)/2], [0.]],
                            dtype=x.dtype)
    torch.testing.assert_close(heat.initial_condition(*spatial), expected, rtol=0, atol=1e-14)
    torch.testing.assert_close(heat.exact_solution(torch.zeros_like(spatial[0]), *spatial),
                               expected, rtol=0, atol=1e-14)

    class Probe(nn.Module):
        def forward(self, t, *spatial):
            return 1 + t + sum(spatial)

    torch.testing.assert_close(heat.ic_residual(Probe(), *spatial),
                               1 + x.sum(dim=1, keepdim=True) - expected)


@pytest.mark.parametrize('axis', range(4))
@pytest.mark.parametrize('face', [0., 1.])
def test_nonhomogeneous_dirichlet_on_each_of_eight_faces(axis, face):
    t = torch.tensor([[0.], [0.1], [0.5], [1.]], dtype=torch.float64)
    spatial = [torch.full_like(t, 0.5) for _ in range(4)]
    spatial[axis].fill_(face)
    expected = torch.exp(-t) * (math.sin(2 * face) + 3 * math.sin(1))
    assert (expected > 0).all()
    torch.testing.assert_close(heat.exact_solution(t, *spatial), expected,
                               rtol=1e-13, atol=1e-14)
    assert heat.bc_residual(Exact(), t, *spatial).abs().max() < 1e-14

    class Probe(nn.Module):
        def forward(self, t, *spatial):
            return 1 + t + sum(spatial)

    expected_residual = 1 + t + sum(spatial) - expected
    torch.testing.assert_close(heat.bc_residual(Probe(), t, *spatial), expected_residual)
    # ENGD-W must subtract the same time-dependent targets, including on x_i=0.
    residual, _ = heat.make_engdw_functions(Probe(), chunk_size=3)
    batch = ((t, *spatial), tuple(spatial), (t, *spatial))
    torch.testing.assert_close(residual({}, batch)[-len(t):] * math.sqrt(len(t)),
                               expected_residual)


def test_reference_decay_and_pde_independently():
    t = torch.tensor([[0.], [0.1], [0.5], [1.]], dtype=torch.float64, requires_grad=True)
    spatial = [torch.full_like(t, 0.5, requires_grad=True) for _ in range(4)]
    u = heat.exact_solution(t, *spatial)
    derivatives = torch.autograd.grad(u.sum(), (t, *spatial), create_graph=True)
    laplacian = sum(torch.autograd.grad(d.sum(), x, retain_graph=True)[0]
                    for d, x in zip(derivatives[1:], spatial))
    torch.testing.assert_close(-derivatives[0]/u, torch.ones_like(t),
                               rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(u, 4 * math.sin(1) * torch.exp(-t), rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(laplacian, -4 * u, rtol=1e-13, atol=1e-13)
    assert (derivatives[0] - 0.25 * laplacian).abs().max() < 1e-14


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_sampling_and_equal_loss_blocks(dtype):
    torch.manual_seed(1)
    batch = heat.sample_batch(17, 7, 256, torch.device('cpu'), dtype)
    for block, count, dimensions in zip(batch, (17, 7, 256), (5, 4, 5)):
        assert len(block) == dimensions
        for value in block:
            assert value.shape == (count, 1) and value.dtype == dtype
            assert value.device.type == 'cpu'
            assert ((value >= 0) & (value <= 1)).all()
    t_bc, *spatial_bc = batch[2]
    assert ((t_bc > 0) & (t_bc < 1)).all()
    on_faces = torch.cat([(x == 0) | (x == 1) for x in spatial_bc], dim=1)
    assert (on_faces.sum(dim=1) == 1).all()
    for x in spatial_bc:
        assert (x == 0).any() and (x == 1).any()

    model = heat.PINN(hidden=4, depth=3).to(dtype=dtype)
    residual = heat.stacked_residuals(model, batch)
    loss = residual.square().mean()
    assert loss.item() == pytest.approx(sum(heat.term_losses(model, batch).values()), rel=1e-6)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_eval_points_are_uniform_over_full_space_time(dtype):
    args = heat.parse_args({})
    assert args.n_eval == 30000 and args.eval_seed == 1234
    coords, ref = heat.make_eval_set(args.n_eval, torch.device('cpu'), dtype, args.eval_seed)
    assert len(coords) == 5 and ref.shape == (30000, 1)
    points = torch.cat(coords, dim=1)
    assert points.dtype == ref.dtype == dtype and points.device.type == 'cpu'
    assert ((points > 0) & (points < 1)).all()
    # Check marginal coverage and independence, catching grids, pinned faces,
    # restricted time ranges, and accidental reuse of one coordinate per point.
    for coord in coords:
        assert coord.min() < 0.01 and coord.max() > 0.99
        assert coord.mean().item() == pytest.approx(0.5, abs=0.01)
        counts = torch.histc(coord, bins=10, min=0, max=1)
        assert ((counts > 2700) & (counts < 3300)).all()
    correlation = torch.corrcoef(points.T)
    off_diagonal = correlation - torch.eye(5, dtype=dtype)
    assert off_diagonal.abs().max() < 0.03
    torch.testing.assert_close(ref, Exact()(*coords))


def test_eval_is_reproducible_and_does_not_change_training_rng():
    torch.manual_seed(17)
    state = torch.random.get_rng_state().clone()
    coords, ref = heat.make_eval_set(103, torch.device('cpu'), torch.float64, seed=1234)
    assert torch.equal(torch.random.get_rng_state(), state)
    after_eval = heat.sample_batch(11, 7, 13, torch.device('cpu'), torch.float64)
    torch.random.set_rng_state(state)
    without_eval = heat.sample_batch(11, 7, 13, torch.device('cpu'), torch.float64)
    for actual_block, expected_block in zip(after_eval, without_eval):
        for actual, expected in zip(actual_block, expected_block):
            assert torch.equal(actual, expected)

    torch.manual_seed(999)
    repeated, repeated_ref = heat.make_eval_set(103, torch.device('cpu'), torch.float64, seed=1234)
    single, _ = heat.make_eval_set(103, torch.device('cpu'), torch.float32, seed=1234)
    changed, _ = heat.make_eval_set(103, torch.device('cpu'), torch.float64, seed=4321)
    assert torch.equal(ref, repeated_ref)
    for original, repeat, low_precision, different in zip(coords, repeated, single, changed):
        assert torch.equal(original, repeat)
        assert torch.equal(original.float(), low_precision)
        assert not torch.equal(original, different)


def test_eval_relative_l2_and_model_mode():
    coords, ref = heat.make_eval_set(103, torch.device('cpu'), torch.float64)
    model = Exact()
    for training in (True, False):
        model.train(training)
        assert heat.eval_rel_l2(model, coords, ref, batch_size=7) < 1e-14
        assert model.training == training

    class TimeError(Exact):
        def forward(self, t, *spatial):
            return super().forward(t, *spatial) + t

    # Initial-time-only evaluation would miss this error entirely.
    expected = (coords[0].square().sum() / ref.square().sum()).sqrt().item()
    for batch_size in (1, 7, 1000):
        assert heat.eval_rel_l2(TimeError(), coords, ref, batch_size=batch_size) == pytest.approx(expected)


@pytest.mark.parametrize('n', [0, -1])
def test_eval_rejects_nonpositive_count(n):
    with pytest.raises(ValueError):
        heat.make_eval_set(n, torch.device('cpu'), torch.float64)


@pytest.mark.parametrize('optimizer', ['gnome', 'soap', 'adamw'])
@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_training_smoke(tmp_path, monkeypatch, optimizer, dtype):
    monkeypatch.setattr(heat, 'pick_device', lambda: torch.device('cpu'))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        args = heat.parse_args(dict(
            optimizer=optimizer, dtype=dtype, hidden=4, depth=3, steps=3,
            n_pde=12, n_ic=5, n_bc=6, n_eval=103, eval_seed=1234,
            log_every=0, warmup_steps=0, quiet=True, runs_dir=str(tmp_path),
            diagnostics_every=1 if optimizer == 'gnome' else 0,
        ))
        records = [json.loads(line) for line in Path(heat.train(args)).read_text().splitlines()]
    finally:
        torch.set_num_threads(threads)
    assert records[0]['hyperparameters']['benchmark'] == 'Dangel et al. 2024 heat (4+1D)'
    assert records[0]['hyperparameters']['diffusivity'] == 0.25
    assert records[0]['hyperparameters']['spatial_dimensions'] == 4
    assert records[0]['hyperparameters']['n_eval'] == 103
    assert records[0]['hyperparameters']['eval_seed'] == 1234
    assert records[0]['hyperparameters']['eval_sampling'] == 'fixed_uniform'
    assert records[-1]['completed']
    assert math.isfinite(records[-1]['final_rel_l2'])
    assert math.isfinite(records[-1]['final_avg_train'])
    if optimizer == 'gnome':
        assert list(tmp_path.rglob('*.diag.jsonl'))


@pytest.mark.parametrize('overrides', [
    {'n_pde': 0}, {'steps': 0}, {'depth': 1},
    {'n_eval': 0}, {'n_eval': -1},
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
    evaluations = []
    original_eval = heat.eval_rel_l2

    def evaluate(model, coords, ref):
        evaluations.append((coords, ref))
        return original_eval(model, coords, ref)

    def step(self, batch):
        training.append(tuple(t.clone() for block in batch for t in block))
        return original_step(self, batch)

    def terms(model, batch):
        validation.append(batch[0][0].clone())
        return original_terms(model, batch)

    monkeypatch.setattr(heat.ENGDW, 'step', step)
    monkeypatch.setattr(heat, 'term_losses', terms)
    monkeypatch.setattr(heat, 'eval_rel_l2', evaluate)
    args = heat.parse_args(dict(
        optimizer='engdw', dtype='float32', hidden=3, depth=3, steps=3,
        n_pde=5, n_ic=3, n_bc=2, n_eval=103, eval_seed=1234, log_every=2,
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
    assert len(evaluations) == 2
    assert evaluations[0][0] is evaluations[1][0]
    assert evaluations[0][1] is evaluations[1][1]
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
