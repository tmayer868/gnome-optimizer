import copy

import pytest
import torch

from gnome import Gnome


def setup_scalar(**kwargs):
    p = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
    settings = dict(lr=4.0, betas=(0.0, 0.0), eps=1e-12,
                    weight_decay=0, trust_radius=None, line_search=True)
    settings.update(kwargs)
    opt = Gnome([p], **settings)
    calls = dict(main=0, aux=0)
    target = torch.zeros(1, 1, dtype=torch.float64)

    def main():
        calls['main'] += 1
        return p.view(1, 1) * 1, target

    def aux():
        calls['aux'] += 1
        return p.view(1, 1) * 1, target

    opt.step(main, aux)  # Build the basis without a parameter update.
    assert opt.last_line_search['reason'] == 'zero_step'
    calls.update(main=0, aux=0)
    return p, opt, calls, main, aux, target


@pytest.mark.parametrize('search_iters,accepted,attempts', [(1, False, 1), (2, False, 2),
                                                          (3, True, 3), (8, True, 3)])
def test_halving_and_exact_rejection(search_iters, accepted, attempts):
    p, opt, calls, main, aux, target = setup_scalar(search_iters=search_iters)
    before = p.detach().clone()
    loss = opt.step(main, aux)
    stats = opt.last_line_search
    assert float(loss) == 1
    assert stats['accepted'] == accepted and stats['attempts'] == attempts
    assert calls == dict(main=1 + attempts, aux=1)
    assert opt.state[p]['step'] == 1 and opt._step_count == 2
    assert opt.param_groups[0]['lr'] == 4.0
    if accepted:
        torch.testing.assert_close(p.detach(), torch.zeros_like(p), atol=1e-10, rtol=0)
        assert stats['scale'] == 0.25 and stats['accepted_lr'] == 1
        assert stats['loss_after'] <= stats['loss_before'] + opt.armijo_c * stats['scale'] * stats['slope']
        # The next iteration restarts at lr_max, rather than the accepted lr.
        target.fill_(1)
        calls.update(main=0, aux=0)
        opt.step(main, aux)
        assert opt.last_line_search['attempts'] == 3
        assert opt.last_line_search['lr_max'] == 4
    else:
        assert torch.equal(p, before)
        assert stats['reason'] == 'exhausted' and stats['accepted_lr'] == 0


def test_sufficient_decrease_is_stricter_than_loss_decrease():
    p, opt, calls, main, aux, _ = setup_scalar(armijo_c=0.8, search_iters=8)
    opt.step(main, aux)
    assert opt.last_line_search['attempts'] == 5
    assert opt.last_line_search['scale'] == 1 / 16
    torch.testing.assert_close(p.detach(), p.new_tensor([0.75]))


def test_non_descent_direction_skips_trials_but_advances_statistics():
    p, opt, calls, main, aux, _ = setup_scalar(betas=(0.9, 0.0))
    opt.state[p]['grad_m'].fill_(-100)
    before = p.detach().clone()
    opt.step(main, aux)
    assert torch.equal(p, before)
    assert opt.last_line_search['reason'] == 'non_descent'
    assert opt.last_line_search['attempts'] == 0
    assert opt.state[p]['step'] == 1
    assert calls == dict(main=1, aux=1)


def test_nonfinite_trials_backtrack_and_exception_restores_parameters():
    p, opt, calls, main, aux, _ = setup_scalar()
    def finite_domain():
        prediction, target = main()
        if p.item() < 0:
            prediction = prediction * float('nan')
        return prediction, target
    opt.step(finite_domain, aux)
    assert opt.last_line_search['accepted'] and opt.last_line_search['attempts'] == 3

    p, opt, calls, main, aux, _ = setup_scalar()
    before = p.detach().clone()
    def broken_trial():
        if calls['main'] == 1:
            raise RuntimeError('trial failed')
        return main()
    with pytest.raises(RuntimeError, match='trial failed'):
        opt.step(broken_trial, aux)
    assert torch.equal(p, before)


def test_unused_parameters_and_raw_slope_before_gradient_clipping():
    p = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
    unused = torch.nn.Parameter(torch.tensor([7.0], dtype=torch.float64))
    opt = Gnome([unused, p], line_search=True, lr=4, weight_decay=0,
                betas=(0, 0), max_grad_norm=0.5, trust_radius=None, eps=1e-12)
    closure = lambda: (p.view(1, 1) * 1, torch.zeros(1, 1, dtype=p.dtype))
    opt.step(closure, closure)
    opt.step(closure, closure)
    # Clipped gradient is .5, curvature is 2, full displacement is -1;
    # Armijo must use the raw loss gradient 2, giving slope -2, not -.5.
    assert opt.last_line_search['slope'] == pytest.approx(-2)
    assert opt.last_line_search['attempts'] == 1
    assert unused.item() == 7


@pytest.mark.parametrize('microbatches', [False, True])
def test_full_step_and_state_match_plain_gnome_with_weight_decay(microbatches):
    torch.manual_seed(42)
    model = torch.nn.Linear(2, 1).double()
    other = copy.deepcopy(model)
    x = torch.randn(5, 2, dtype=torch.float64)
    y = torch.randn(5, 1, dtype=torch.float64)
    settings = dict(lr=0.001, weight_decay=0.1, trust_radius=None)
    plain, search = Gnome(model.parameters(), **settings), Gnome(other.parameters(), line_search=True, **settings)
    for _ in range(3):
        for m, opt in [(model, plain), (other, search)]:
            main = [(lambda a=a, b=b: (m(x[a:b]), y[a:b])) for a, b in [(0, 2), (2, 5)]] if microbatches else lambda: (m(x), y)
            torch.manual_seed(9)
            opt.step(main, lambda: (m(x), y))
        for p, q in zip(model.parameters(), other.parameters()):
            torch.testing.assert_close(p, q, atol=1e-14, rtol=1e-12)
        assert plain._step_count == search._step_count
        if search.last_line_search['reason'] != 'zero_step':
            assert search.last_line_search['scale'] == 1
        for p, q in zip(model.parameters(), other.parameters()):
            for key, expected in plain.state[p].items():
                actual = search.state[q][key]
                if torch.is_tensor(expected):
                    torch.testing.assert_close(actual, expected)


def test_checkpoint_preserves_controls_and_legacy_loads():
    p, opt, _, main, aux, _ = setup_scalar(search_iters=5, armijo_c=0.01)
    opt.step(main, aux)
    saved = copy.deepcopy(opt.state_dict())
    resumed = Gnome([torch.nn.Parameter(p.detach().clone())])
    resumed.load_state_dict(saved)
    assert resumed.line_search and resumed.search_iters == 5 and resumed.armijo_c == 0.01
    assert resumed.backtrack_factor == 0.5
    saved['gnome'] = {'step_count': opt._step_count}
    resumed.load_state_dict(saved)
    assert resumed._step_count == opt._step_count


@pytest.mark.parametrize('options', [dict(line_search=1), dict(search_iters=0),
    dict(search_iters=True), dict(search_iters=2.5), dict(armijo_c=0),
    dict(armijo_c=1), dict(armijo_c=float('nan')), dict(backtrack_factor=1),
    dict(backtrack_factor=0)])
def test_invalid_controls(options):
    with pytest.raises(ValueError):
        Gnome([torch.nn.Parameter(torch.ones(1))], **options)


def test_configurable_contraction():
    _, opt, _, main, aux, _ = setup_scalar(backtrack_factor=0.25)
    opt.step(main, aux)
    assert opt.last_line_search['attempts'] == 2
    assert opt.last_line_search['scale'] == 0.25
