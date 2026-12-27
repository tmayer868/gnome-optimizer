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


@pytest.mark.parametrize("limit", [1.0, 0.15])
@torch.no_grad()
def test_coordinate_clip_changes_direction_after_damping_before_hyperball(limit):
    initial = torch.tensor([[1., 2.], [-2., 3.]], dtype=torch.float64)
    clipped, full = initial.clone(), initial.clone()
    opt = Gnome([dict(params=[clipped]), dict(params=[full], coordinate_clip=False)],
                hyperball=True, lr=0.018, weight_decay=0, trust_radius=1.0, coordinate_clip_limit=limit,
                betas=(0., 0.), max_precond_dim=1)
    # Identity basis, unit curvature and a binding RMS constraint.
    gradient = torch.tensor([[10., 1.], [-0.5, 0.]], dtype=initial.dtype)
    for group in opt.param_groups:
        p, = group["params"]
        for _ in range(2):
            opt._param_step(p, gradient, torch.ones_like(p), group)
        lam = opt.state[p]["lm_lambda"]
        assert lam > group["eps"]
        direction = gradient / (1 + lam)
        assert direction.max() > 1
        if p is clipped:
            direction = direction.clamp(-limit, limit)
        proposed = initial - 0.018 * direction * initial.norm() / direction.norm()
        torch.testing.assert_close(p, proposed * initial.norm() / proposed.norm())
    assert not torch.allclose(clipped, full)
    torch.testing.assert_close(opt.state[clipped]["lm_lambda"], opt.state[full]["lm_lambda"])


def test_hyperball_checkpoint_and_legacy_group():
    p = torch.nn.Parameter(torch.ones(2, 2))
    opt = Gnome([p], weight_decay=0, hyperball=True, coordinate_clip=False, coordinate_clip_limit=0.15)
    saved = deepcopy(opt.state_dict())
    restored = Gnome([p])
    restored.load_state_dict(saved)
    assert restored.param_groups[0]["hyperball"]
    assert not restored.param_groups[0]["coordinate_clip"]
    assert restored.param_groups[0]["coordinate_clip_limit"] == 0.15
    del saved["param_groups"][0]["hyperball"]
    del saved["param_groups"][0]["coordinate_clip"]
    del saved["param_groups"][0]["coordinate_clip_limit"]
    restored.load_state_dict(saved)
    assert not restored.param_groups[0]["hyperball"]
    assert restored.param_groups[0]["coordinate_clip"]
    assert restored.param_groups[0]["coordinate_clip_limit"] == 1.0


def test_hyperball_rejects_decay_and_vectors():
    with pytest.raises(ValueError, match="weight_decay"):
        Gnome([torch.ones(2, 2)], hyperball=True, weight_decay=0.01)
    with pytest.raises(ValueError, match="matrix"):
        Gnome([torch.ones(2)], hyperball=True, weight_decay=0)
