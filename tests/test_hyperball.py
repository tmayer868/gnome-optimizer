from copy import deepcopy

import pytest
import torch

from gnome import Gnome


@torch.no_grad()
def test_hyperball_uses_damped_gnome_direction_and_current_lr():
    initial = torch.tensor([[1., 2.], [-2., 3.]], dtype=torch.float64)
    ordinary, constrained = initial.clone(), initial.clone()
    opt = Gnome([dict(params=[ordinary], lr=1.0),
                 dict(params=[constrained], hyperball=True)],
                weight_decay=0, trust_radius=0.1, betas=(0., 0.))
    gradient = torch.tensor([[3., -1.], [4., 1.]], dtype=initial.dtype)
    for group in opt.param_groups:
        p, = group["params"]
        opt._param_step(p, gradient, gradient.square(), group)
        assert torch.equal(p, initial)
        opt._param_step(p, torch.zeros_like(p), gradient.square(), group)
        assert torch.equal(p, initial)
    opt.param_groups[1]["lr"] = 0.018
    for group in opt.param_groups:
        p, = group["params"]
        opt._param_step(p, gradient, gradient.square(), group)
    direction = initial - ordinary
    proposed = initial - 0.018 * direction * initial.norm() / direction.norm()
    expected = proposed * initial.norm() / proposed.norm()
    torch.testing.assert_close(constrained, expected, rtol=1e-12, atol=1e-12)


def test_hyperball_checkpoint_and_legacy_group():
    p = torch.nn.Parameter(torch.ones(2, 2))
    opt = Gnome([p], weight_decay=0, hyperball=True)
    saved = deepcopy(opt.state_dict())
    restored = Gnome([p])
    restored.load_state_dict(saved)
    assert restored.param_groups[0]["hyperball"]
    del saved["param_groups"][0]["hyperball"]
    restored.load_state_dict(saved)
    assert not restored.param_groups[0]["hyperball"]


def test_hyperball_rejects_decay_and_vectors():
    with pytest.raises(ValueError, match="weight_decay"):
        Gnome([torch.ones(2, 2)], hyperball=True, weight_decay=0.01)
    with pytest.raises(ValueError, match="matrix"):
        Gnome([torch.ones(2)], hyperball=True, weight_decay=0)
