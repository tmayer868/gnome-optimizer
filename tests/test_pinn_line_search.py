"""Backtracking reuses PINN collocation points, including second derivatives."""
import importlib
import json
from pathlib import Path

import pytest
import torch

from gnome import Gnome


@pytest.fixture(autouse=True)
def torch_settings():
    dtype, threads = torch.get_default_dtype(), torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_default_dtype(dtype)
    torch.set_num_threads(threads)


@pytest.mark.parametrize('name,optimizer', [('reaction', 'gnome'), ('convection', 'gnome'),
    ('allen_cahn', 'gnome')])
@pytest.mark.parametrize('partition', [False, True])
@pytest.mark.parametrize('fixed', [False, True])
def test_same_step_points_and_logging(tmp_path, monkeypatch, name, optimizer, partition, fixed):
    if '+' in optimizer:
        pytest.importorskip('scimba_torch')
    module = importlib.import_module(f'experiments.pinns.{name}_pinn')
    monkeypatch.setattr(module, 'pick_device', lambda: torch.device('cpu'))
    if name == 'allen_cahn':
        monkeypatch.setattr(module, 'allen_cahn_reference', lambda **kw: (
            torch.linspace(0, 1, 3), torch.linspace(-1, 1, 3), torch.ones(3, 3)))
    else:
        reference = getattr(module, name + '_reference')
        monkeypatch.setattr(module, name + '_reference', lambda c: reference(c, nt=4, nx=5))
    residuals, log_train, gnome_step = module.stacked_residuals, module.RunLogger.log_train, Gnome.step
    active = [0]
    mains, trials, auxiliaries, observations = {}, {}, {}, []

    def capture_residuals(model, batch, *args):
        if len(batch[0]) == 7 and len(batch[2]) == 4:
            data = tuple(t.detach().clone() for t in batch)
            if active[0] in mains:
                for expected, actual in zip(mains[active[0]], data):
                    torch.testing.assert_close(actual, expected)
            else:
                mains[active[0]] = data
            trials[active[0]] = trials.get(active[0], 0) + 1
        else:
            auxiliaries[active[0]] = auxiliaries.get(active[0], 0) + 1
        return residuals(model, batch, *args)

    def capture_step(opt, *args, **kwargs):
        params = opt.param_groups[0]['params']
        before = [p.detach().clone() for p in params]
        result = gnome_step(opt, *args, **kwargs)
        stats = opt.last_line_search
        assert opt._step_count == active[0] + 1
        assert opt.param_groups[0]['lr'] == 2.0
        assert all(p.grad is None for p in params)
        if not stats['accepted']:
            for p, expected in zip(params, before):
                assert torch.equal(p, expected)
        else:
            assert stats['loss_after'] <= stats['loss_before'] + opt.armijo_c * stats['scale'] * stats['slope']
        observations.append(dict(stats))
        return result

    def advance(logger, step, **metrics):
        log_train(logger, step, **metrics)
        active[0] = step + 1

    monkeypatch.setattr(module, 'stacked_residuals', capture_residuals)
    monkeypatch.setattr(module.RunLogger, 'log_train', advance)
    monkeypatch.setattr(Gnome, 'step', capture_step)
    settings = dict(optimizer=optimizer, steps=4, hidden=3, depth=3, arch='mlp',
                    embed='periodic', n_pde=7, n_ic=4, n_bc=3, aux_frac=0.5,
                    line_search=True, search_iters=4, armijo_c=0.01,
                    backtrack_factor=0.5, lr=2.0, warmup_steps=0, cosine_decay=1.0,
                    fixed_dataset=fixed, fix_after=None, float64=True,
                    partition_residuals=partition, log_every=1, diagnostics_every=0,
                    quiet=True, runs_dir=str(tmp_path))
    if name == 'allen_cahn':
        settings.update(float64_after=None, reference='jaxpi')
    elif '+' in optimizer:
        settings['gnome_steps'] = 2
    args = module.parse_args(settings)
    rows = [json.loads(line) for line in Path(module.train(args)).read_text().splitlines()]
    gnome_steps = 2 if '+' in optimizer else 4
    assert len(observations) == gnome_steps
    assert auxiliaries == {step: 1 for step in range(gnome_steps)}
    for step, stats in enumerate(observations):
        assert trials[step] == 1 + stats['attempts']
    for step in range(1, gnome_steps):
        assert torch.equal(mains[step - 1][0], mains[step][0]) == fixed
    meta = rows[0]['hyperparameters']
    assert meta['opt.line_search'] and meta['opt.search_iters'] == 4
    assert meta['opt.armijo_c'] == 0.01 and meta['opt.backtrack_factor'] == 0.5
    train = [r['metrics'] for r in rows if r['type'] == 'train']
    assert [r['ls.accepted'] for r in train[:gnome_steps]] == [s['accepted'] for s in observations]
    assert all('ls.attempts' not in r for r in train[gnome_steps:])
    assert rows[-1]['completed']


@pytest.mark.parametrize('name', ['reaction', 'convection', 'allen_cahn'])
@pytest.mark.parametrize('change', [dict(line_search='True'), dict(search_iters=0),
    dict(search_iters=True), dict(armijo_c=1), dict(backtrack_factor=0)])
def test_invalid_config_controls(name, change):
    module = importlib.import_module(f'experiments.pinns.{name}_pinn')
    with pytest.raises(SystemExit):
        module.parse_args(dict(optimizer='gnome', **change))


def test_allen_cahn_precision_switch_with_line_search(tmp_path, monkeypatch):
    from experiments.pinns import allen_cahn_pinn as ac
    monkeypatch.setattr(ac, 'pick_device', lambda: torch.device('cpu'))
    monkeypatch.setattr(ac, 'allen_cahn_reference', lambda **kw: (
        torch.linspace(0, 1, 3), torch.linspace(-1, 1, 3), torch.ones(3, 3)))
    args = ac.parse_args(dict(optimizer='gnome', steps=4, hidden=3, depth=3,
        arch='mlp', embed='periodic', n_pde=7, n_ic=4, n_bc=3, lr=0.01,
        line_search=True, search_iters=3, warmup_steps=0, float64=False,
        float64_after=2, fixed_dataset=False, fix_after=1, reference='jaxpi',
        log_every=1, quiet=True, runs_dir=str(tmp_path)))
    rows = [json.loads(line) for line in Path(ac.train(args)).read_text().splitlines()]
    assert [r['step'] for r in rows if r['type'] == 'precision'] == [2]
    assert rows[-1]['final_dtype'] == 'torch.float64'
    assert rows[-1]['completed']
    assert all('ls.attempts' in r['metrics'] for r in rows if r['type'] == 'train')
