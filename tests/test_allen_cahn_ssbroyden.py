"""Real line-search integration with Allen-Cahn's second derivatives and switches."""
import json
import math
from pathlib import Path

import pytest
import torch

from experiments.baselines import SOAP
from experiments.baselines.ssbroyden import ssbroyden_class
from experiments.pinns import allen_cahn_pinn as ac


@pytest.fixture(autouse=True)
def torch_settings():
    dtype, threads = torch.get_default_dtype(), torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_default_dtype(dtype)
    torch.set_num_threads(threads)


@pytest.mark.parametrize('embed', ['none', 'periodic', 'fourier'])
@pytest.mark.parametrize('fixed,fix_after,float64_after,soap_steps,float64', [
    (False, None, None, 2, False),
    (False, 1, 1, 2, False),
    (False, 4, 4, 2, False),
    (True, None, 0, 2, False),
    (False, None, None, 2, True),
    (False, None, None, 0, False),
])
def test_hybrid_switches(tmp_path, monkeypatch, embed, fixed, fix_after,
                         float64_after, soap_steps, float64):
    pytest.importorskip('scimba_torch')
    cls = ssbroyden_class()
    monkeypatch.setattr(ac, 'pick_device', lambda: torch.device('cpu'))
    monkeypatch.setattr(ac, 'allen_cahn_reference', lambda **kw: (
        torch.linspace(0, 1, 3), torch.linspace(-1, 1, 4), torch.ones(3, 4),
    ))
    original_residuals, original_terms = ac.stacked_residuals, ac.term_losses
    original_qn_step, original_soap_step = cls.step, SOAP.step
    original_log_train = ac.RunLogger.log_train
    active_step = [0]
    main, validation, soap_dtypes, qn_batches = {}, [], [], []
    soap_params = []

    def residuals(model, batch, use_bc, weights):
        assert use_bc == (embed not in ('periodic', 'fourier'))
        assert weights == [0.5, 2.0, 3.0]
        saved = tuple(t.detach().clone() for t in batch)
        if active_step[0] in main:
            for expected, current in zip(main[active_step[0]], saved):
                torch.testing.assert_close(current, expected)
        else:
            main[active_step[0]] = saved
        return original_residuals(model, batch, use_bc, weights)

    def terms(model, batch):
        validation.append(tuple(t.detach().clone() for t in batch))
        return original_terms(model, batch)

    def soap_step(opt, *args, **kwargs):
        soap_dtypes.append(opt.param_groups[0]['params'][0].dtype)
        result = original_soap_step(opt, *args, **kwargs)
        soap_params[:] = [p.detach().clone() for p in opt.param_groups[0]['params']]
        return result

    def qn_step(opt, closure):
        params = opt.param_groups[0]['params']
        assert all(p.dtype == torch.float64 for p in params)
        assert opt.state[params[0]]['Hk'].dtype == torch.float64
        assert opt.param_groups[0]['method'] == 'ssbroyden'
        if active_step[0] == soap_steps and soap_params:
            for current, previous in zip(params, soap_params):
                torch.testing.assert_close(current, previous.double())
        before = float(closure().detach())
        # Fourier embeddings include a frozen projection parameter.
        grads = [p.grad.clone() if p.grad is not None else None for p in params]
        closure()
        for p, expected in zip(params, grads):
            if expected is None:
                assert p.grad is None
            else:
                torch.testing.assert_close(p.grad, expected)
        result = original_qn_step(opt, closure)
        assert float(closure().detach()) <= before + 1e-10
        qn_batches.append(main[active_step[0]])
        return result

    def advance(logger, step, **metrics):
        original_log_train(logger, step, **metrics)
        active_step[0] = step + 1

    monkeypatch.setattr(ac, 'stacked_residuals', residuals)
    monkeypatch.setattr(ac, 'term_losses', terms)
    monkeypatch.setattr(SOAP, 'step', soap_step)
    monkeypatch.setattr(cls, 'step', qn_step)
    monkeypatch.setattr(ac.RunLogger, 'log_train', advance)
    args = ac.parse_args(dict(
        optimizer='soap+ssbroyden', steps=5, soap_steps=soap_steps,
        hidden=3, depth=3, arch='mlp', embed=embed, embed_dim=4,
        embed_scale=1.0, n_pde=7, n_ic=4, n_bc=3, weights=[0.5, 2.0, 3.0],
        fixed_dataset=fixed, fix_after=fix_after, float64=float64,
        float64_after=float64_after, reference='jaxpi', log_every=0,
        quiet=True, runs_dir=str(tmp_path), warmup_steps=0, cosine_decay=1.0,
    ))
    original_dtype = torch.get_default_dtype()
    rows = [json.loads(line) for line in Path(ac.train(args)).read_text().splitlines()]
    assert torch.get_default_dtype() == original_dtype
    fixed_from = 0 if fixed else min(fix_after, soap_steps) if fix_after is not None else soap_steps
    double_from = 0 if float64 else min(float64_after, soap_steps) if float64_after is not None else soap_steps
    assert len(main) == 5 and len(qn_batches) == 5 - soap_steps
    assert soap_dtypes == [torch.float64 if i >= double_from else torch.float32 for i in range(soap_steps)]
    for step in range(1, 5):
        for previous, current in zip(main[step - 1], main[step]):
            assert torch.equal(previous.double(), current.double()) == (step > fixed_from)
    for batch in qn_batches[1:]:
        for expected, current in zip(qn_batches[0], batch):
            torch.testing.assert_close(current, expected)
    assert len(validation) == (2 if soap_steps else 1)
    if len(validation) > 1:
        assert not torch.equal(validation[0][0].double(), validation[1][0])
    meta = rows[0]['hyperparameters']
    assert meta['fixed_from_step'] == fixed_from
    assert meta['float64_from_step'] == double_from
    assert meta['opt.precondition_frequency'] == 1
    assert meta['opt.ssbroyden_dtype'] == 'torch.float64'
    assert meta['opt.inverse_hessian_bytes'] == meta['n_params'] ** 2 * 8
    assert [r['metrics']['phase'] for r in rows if r['type'] == 'train'] == (
        ['soap'] * soap_steps + ['ssbroyden'] * (5 - soap_steps))
    assert [r['step'] for r in rows if r['type'] == 'sampling'] == [fixed_from]
    assert [r['step'] for r in rows if r['type'] == 'precision'] == ([] if double_from == 0 else [double_from])
    assert rows[-1]['completed'] and rows[-1]['final_dtype'] == 'torch.float64'
    assert math.isfinite(rows[-1]['final_rel_l2'])


@pytest.mark.parametrize('change', [dict(soap_steps=-1), dict(soap_steps=5),
                                     dict(ssbroyden_lr=0), dict(ssbroyden_tolerance_grad=-1),
                                     dict(diagnostics_every=1)])
def test_invalid_hybrid_settings(change):
    settings = dict(optimizer='soap+ssbroyden', steps=5, soap_steps=2,
                    float64_after=None)
    settings.update(change)
    with pytest.raises(SystemExit):
        ac.parse_args(settings)
