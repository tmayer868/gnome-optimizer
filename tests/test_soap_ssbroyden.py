"""Exercise the real Scimba line search and the benchmark phase transition."""
import json
import math

import pytest
import torch

from experiments.baselines.ssbroyden import ssbroyden_class
from experiments.baselines import SOAP
from gnome import Gnome
from experiments.pinns import convection_pinn, reaction_pinn


@pytest.fixture(autouse=True)
def restore_torch():
    dtype, threads = torch.get_default_dtype(), torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_default_dtype(dtype)
    torch.set_num_threads(threads)


@pytest.mark.parametrize('module', [convection_pinn, reaction_pinn])
@pytest.mark.parametrize('embed', ['none', 'periodic'])
@pytest.mark.parametrize('first_steps', [0, 2])
@pytest.mark.parametrize('warm_start', ['soap'])
@pytest.mark.parametrize('fixed', [False, True])
def test_real_refinement(module, embed, first_steps, warm_start, fixed, tmp_path, monkeypatch):
    pytest.importorskip('scimba_torch')
    cls = ssbroyden_class()
    original_step = cls.step
    original_residuals = module.stacked_residuals
    warm_class = SOAP if warm_start == 'soap' else Gnome
    original_warm_step = warm_class.step
    original_build_refinement = module.build_ssbroyden_phase
    warm_params = []
    warm_updates = []
    batches, methods, decreases = [], [], []
    inside = False

    def warm_step(opt, *args, **kwargs):
        if warm_start == 'gnome':
            assert kwargs['surrogate_partition_sizes'] is not None
        params = opt.param_groups[0]['params']
        before = [p.detach().clone() for p in params]
        result = original_warm_step(opt, *args, **kwargs)
        warm_params[:] = [p.detach().clone() for p in params]
        warm_updates.append(any(not torch.equal(p, old) for p, old in zip(params, before)))
        return result

    def build_refinement(model, args):
        params = list(model.parameters())
        if warm_params:
            for p, expected in zip(params, warm_params):
                torch.testing.assert_close(p, expected)
        opt = original_build_refinement(model, args)
        # Warm-start weights transfer; the inverse Hessian starts from identity.
        h = opt.state[params[0]]['Hk']
        torch.testing.assert_close(h, torch.eye(h.shape[0], dtype=h.dtype, device=h.device))
        return opt

    def residuals(model, batch, *args):
        if inside:
            batches.append(tuple(t.data_ptr() for t in batch))
        return original_residuals(model, batch, *args)

    def step(opt, closure):
        nonlocal inside
        inside = True
        methods.append(opt.param_groups[0]['method'])
        # Repeated closure calls must rebuild the graph and clear gradients.
        before = float(closure().detach())
        grads = [p.grad.clone() for p in opt._params]
        closure()
        for p, expected in zip(opt._params, grads):
            torch.testing.assert_close(p.grad, expected)
        result = original_step(opt, closure)
        after = float(closure().detach())
        decreases.append(after < before)
        assert after <= before + 1e-12
        inside = False
        return result

    monkeypatch.setattr(cls, 'step', step)
    monkeypatch.setattr(warm_class, 'step', warm_step)
    monkeypatch.setattr(module, 'build_ssbroyden_phase', build_refinement)
    monkeypatch.setattr(module, 'stacked_residuals', residuals)
    monkeypatch.setattr(module, 'pick_device', lambda: torch.device('cpu'))
    reference_name = 'convection_reference' if module is convection_pinn else 'reaction_reference'
    reference = getattr(module, reference_name)
    monkeypatch.setattr(module, reference_name, lambda c: reference(c, nt=9, nx=8))
    args = module.parse_args(dict(optimizer=warm_start + '+ssbroyden', steps=5,
                                 **{warm_start + '_steps': first_steps},
                                 partition_residuals=True, diagnostics_every=int(warm_start == 'gnome'),
                                 beta1=0.8, beta2=0.96, weight_decay=0.001,
                                 hidden=3, depth=3, n_pde=7, n_ic=4, n_bc=3,
                                 embed=embed, fixed_dataset=fixed, float64=False, log_every=0,
                                 runs_dir=str(tmp_path), quiet=True))
    records = [json.loads(line) for line in open(module.train(args))]
    meta = records[0]['hyperparameters']
    assert meta['dtype'] == 'torch.float64'
    assert meta['sampling'] == ('fixed' if fixed or first_steps == 0 else f'resample_{warm_start}_then_fixed')
    assert meta['opt.weight_decay'] == 0.001
    assert meta['opt.betas'] == [0.8, 0.96]
    assert meta['opt.shampoo_beta'] == 0.96
    assert meta['opt.ssbroyden_weight_decay'] == 0
    assert meta['opt.method'] == 'ssbroyden'
    assert meta['partition_residuals'] == (warm_start == 'gnome')
    assert meta['opt.' + warm_start + '_steps'] == first_steps
    assert meta['opt.ssbroyden_steps'] == 5 - first_steps
    phases = [r['metrics']['phase'] for r in records if r['type'] == 'train']
    assert phases == [warm_start] * first_steps + ['ssbroyden'] * (5 - first_steps)
    if first_steps:
        assert any(r['type'] == 'val' and r['step'] == first_steps for r in records)
    assert methods == ['ssbroyden'] * (5 - first_steps)
    assert len(warm_updates) == first_steps
    if first_steps:
        assert any(warm_updates)
    assert len(set(batches)) == 1
    assert any(decreases)
    assert records[-1]['completed']
    assert math.isfinite(records[-1]['final_rel_l2'])


@pytest.mark.parametrize('module', [convection_pinn, reaction_pinn])
@pytest.mark.parametrize('change', [dict(soap_steps=-1), dict(soap_steps=5),
                                     dict(ssbroyden_lr=0), dict(ssbroyden_tolerance_grad=-1),
                                     dict(beta1=1.0), dict(beta2=-0.1), dict(weight_decay=-1)])
def test_invalid_phase_settings(module, change):
    with pytest.raises(SystemExit):
        module.parse_args(dict(optimizer='soap+ssbroyden', steps=5, soap_steps=2, **change)
                          if 'soap_steps' not in change else
                          dict(optimizer='soap+ssbroyden', steps=5, **change))


