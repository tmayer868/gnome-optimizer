"""Checks for the simple cached-initial-norm trust budget."""

import copy

import pytest
import torch
from torch import nn

from gnome import Gnome


def make_layers():
    model = nn.Sequential(nn.Linear(3, 2), nn.Linear(2, 1)).double()
    with torch.no_grad():
        model[0].weight.fill_(0.2)
        model[1].weight.fill_(0.7)
        model[0].bias.fill_(0.03)
        model[1].bias.fill_(0.06)
    return model


def test_real_updates_obey_budget():
    model = nn.Linear(2, 1).double()
    with torch.no_grad():
        model.weight.fill_(0.01)
        model.bias.fill_(0.02)
    opt = Gnome(
        model.parameters(), lr=0.2, betas=(0, 0), weight_decay=0,
        eps=1e-10, trust_radius=0.05,
    )
    x = torch.ones(1, 2, dtype=torch.float64)
    target = torch.full((1, 1), 10.0, dtype=torch.float64)
    closure = lambda: (model(x), target)
    opt.step(closure, closure)  # Basis construction only.
    before = [p.detach().clone() for p in model.parameters()]
    budgets = [0.05 * (2 * old.square().sum()).sqrt() for old in before]
    opt.step(closure, closure)
    for p, old, budget in zip(model.parameters(), before, budgets):
        assert (p - old).norm() <= 0.2 * budget * (1 + 1e-6)
        assert (p - old).norm() > 0


def test_checkpoint_resume_reproduces_next_update():
    model = make_layers()
    opt = Gnome(model.parameters(), lr=0.1, weight_decay=0, precondition_frequency=1)
    x = torch.tensor([[0.2, 0.3, 0.4], [0.1, -0.3, 0.5]], dtype=torch.float64)
    y = torch.ones(2, 1, dtype=torch.float64)
    closure = lambda: (model(x), y)
    for _ in range(4):
        opt.step(closure, closure)
    restored = make_layers()
    with torch.no_grad():
        for p in restored.parameters():
            p.add_(3)
    resumed = Gnome(restored.parameters(), lr=0.8)
    restored.load_state_dict(model.state_dict())
    resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    rng = torch.get_rng_state()
    opt.step(closure, closure)
    torch.set_rng_state(rng)
    resumed_closure = lambda: (restored(x), y)
    resumed.step(resumed_closure, resumed_closure)
    assert resumed._step_count == opt._step_count
    for p, q in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
        torch.testing.assert_close(opt.state[p]["initial_sq_norm"], resumed.state[q]["initial_sq_norm"])


def test_reference_is_captured_lazily_once():
    p = nn.Parameter(torch.tensor([0.2], dtype=torch.float64))
    opt = Gnome([p], lr=0.1, weight_decay=0)
    assert "initial_sq_norm" not in opt.state[p]
    with torch.no_grad():
        p.fill_(0.5)
    initial = p.detach().square().sum()
    closure = lambda: (p.view(1, 1), torch.ones(1, 1, dtype=p.dtype))
    opt.step(closure, closure)
    torch.testing.assert_close(opt.state[p]["initial_sq_norm"], initial)
    for _ in range(3):
        opt.step(closure, closure)
    assert p.item() != 0.5
    torch.testing.assert_close(opt.state[p]["initial_sq_norm"], initial)


def test_legacy_checkpoint_acquires_reference_on_next_step():
    p = nn.Parameter(torch.tensor([0.2], dtype=torch.float64))
    opt = Gnome([p], lr=0.1, weight_decay=0)
    closure = lambda: (p.view(1, 1), torch.ones(1, 1, dtype=p.dtype))
    for _ in range(3):
        opt.step(closure, closure)
    legacy = copy.deepcopy(opt.state_dict())
    for state in legacy["state"].values():
        state.pop("initial_sq_norm")
    resumed = Gnome([p])
    resumed.load_state_dict(legacy)
    assert "initial_sq_norm" not in resumed.state[p]
    expected = p.detach().square().sum()
    resumed.step(closure, closure)
    torch.testing.assert_close(resumed.state[p]["initial_sq_norm"], expected)


@pytest.mark.parametrize("size", [1, 16])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_zero_initialization_stays_finite_and_can_update(size, dtype):
    p = nn.Parameter(torch.zeros(size, dtype=dtype))
    opt = Gnome([p], lr=0.2, trust_radius=0.1, weight_decay=0, betas=(0, 0))
    zero = lambda: (p.view(1, -1), torch.zeros(1, size, dtype=dtype))
    for _ in range(3):
        opt.step(zero, zero)
        assert torch.isfinite(p).all()
        assert torch.count_nonzero(p) == 0
    reference = opt.state[p]["initial_sq_norm"]
    assert reference.dtype == p.dtype
    assert reference.device == p.device
    assert reference.item() == 1.0

    nonzero = lambda: (p.view(1, -1), torch.full((1, size), 100.0, dtype=dtype))
    opt.step(nonzero, nonzero)
    assert torch.isfinite(p).all()
    assert 0 < p.detach().norm() <= 0.2 * 0.1 * (1 + 1e-5)
    opt.step(nonzero, nonzero)
    assert opt.state[p]["initial_sq_norm"].item() == 1.0

    resumed = Gnome([p])
    resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    torch.testing.assert_close(resumed.state[p]["initial_sq_norm"], reference)
