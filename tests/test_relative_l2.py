"""Exact small-dimensional checks of the relative-L2 GGN sketch."""

import copy
import itertools

import pytest
import torch

from gnome import Gnome
from gnome.losses import relative_l2_loss
import gnome.optimizer as optimizer_module


@pytest.mark.parametrize("smoothing", [1e-4, 0.1])
@pytest.mark.parametrize("residual", [[0., 0., 0.], [1e-6, -2e-6, 3e-6], [.2, -.3, .4]])
def test_exact_output_hessian_covariance(monkeypatch, residual, smoothing):
    target = torch.tensor([[1., -2., .5]], dtype=torch.float64)
    pred = (target + torch.tensor([residual], dtype=torch.float64)).requires_grad_()
    opt = Gnome([pred], loss="relative_l2", relative_l2_smoothing=smoothing)
    hessian = torch.autograd.functional.hessian(
        lambda f: opt._compute_loss(f, target), pred,
    ).reshape(3, 3)
    probes = []
    for signs in itertools.product([-1., 1.], repeat=3):
        z = pred.new_tensor([signs])
        monkeypatch.setattr(optimizer_module, "_rademacher_like", lambda x: z)
        surrogate = opt._build_surrogate(pred, torch.arange(1), target=target)
        probes.append(torch.autograd.grad(surrogate, pred)[0].flatten())
    probes = torch.stack(probes)
    torch.testing.assert_close(probes.T @ probes / len(probes), hessian, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(probes.mean(0), torch.zeros(3, dtype=pred.dtype))
    assert torch.isfinite(hessian).all()


def test_batch_parameter_ggn_and_partitions(monkeypatch):
    torch.manual_seed(2)
    matrix = torch.randn(2, 2, 3, dtype=torch.float64)
    theta = torch.randn(3, dtype=torch.float64, requires_grad=True)
    target = torch.tensor([[1., 2.], [-2., 1.]], dtype=torch.float64)
    pred = torch.einsum("bdi,i->bd", matrix, theta)
    opt = Gnome([theta], loss="relative_l2", relative_l2_smoothing=.05)
    expected = torch.autograd.functional.hessian(
        lambda t: relative_l2_loss(torch.einsum("bdi,i->bd", matrix, t), target, .05), theta,
    )
    full, partitioned = [], []
    for signs in itertools.product([-1., 1.], repeat=4):
        z = pred.new_tensor(signs).reshape(2, 2)
        monkeypatch.setattr(optimizer_module, "_rademacher_like", lambda x: z)
        surrogate = opt._build_surrogate(pred, torch.arange(2), target=target)
        g = torch.autograd.grad(surrogate, theta, retain_graph=True)[0]
        full.append(g[:, None] * g[None, :])
        contributions = []
        for j in range(2):
            monkeypatch.setattr(optimizer_module, "_rademacher_like", lambda x, j=j: z[j:j+1])
            s = opt._build_surrogate(pred, torch.tensor([j]), target=target, normalization_size=2)
            gj = torch.autograd.grad(s, theta, retain_graph=True)[0]
            contributions.append(gj[:, None] * gj[None, :])
        partitioned.append(sum(contributions))
    torch.testing.assert_close(torch.stack(full).mean(0), expected)
    torch.testing.assert_close(torch.stack(partitioned).mean(0), expected)


def test_scale_invariance_shape_reductions_and_perfect_fit():
    torch.manual_seed(3)
    f = torch.randn(3, 2, 2, dtype=torch.float64, requires_grad=True)
    y = torch.randn_like(f)
    values = relative_l2_loss(f, y, reduction="none")
    torch.testing.assert_close(relative_l2_loss(-7*f, -7*y), values.mean())
    torch.testing.assert_close(relative_l2_loss(f, y, reduction="sum"), values.sum())
    torch.testing.assert_close(relative_l2_loss(f.flatten(1), y.flatten(1)), values.mean())
    zero = relative_l2_loss(f, f.detach())
    assert zero.item() == 0
    assert torch.autograd.grad(zero, f)[0].count_nonzero() == 0
    torch.autograd.gradcheck(lambda x: relative_l2_loss(x, y), (f,))


@pytest.mark.parametrize("value", [0., -1., float("inf"), float("nan"), True])
def test_invalid_smoothing(value):
    with pytest.raises(ValueError, match="smoothing"):
        Gnome([torch.nn.Parameter(torch.ones(1))], relative_l2_smoothing=value)
    with pytest.raises(ValueError, match="smoothing"):
        relative_l2_loss(torch.ones(1, 2), torch.ones(1, 2), value)


def test_invalid_targets_and_shapes():
    pred = torch.ones(2, 3, requires_grad=True)
    opt = Gnome([pred], loss="relative_l2")
    for target in (torch.zeros_like(pred), torch.full_like(pred, float("nan"))):
        with pytest.raises(ValueError, match="target norms"):
            opt._compute_loss(pred, target)
        with pytest.raises(ValueError, match="target norms"):
            opt._build_surrogate(pred, torch.arange(2), target=target)
    with pytest.raises(ValueError, match="shapes"):
        relative_l2_loss(pred, torch.ones(2, 1))
    with pytest.raises(ValueError, match="auxiliary targets"):
        opt._build_surrogate(pred, torch.arange(2))


def test_checkpoint_and_accumulation():
    torch.manual_seed(5)
    model = torch.nn.Linear(2, 2).double()
    other = copy.deepcopy(model)
    x, y = torch.randn(5, 2, dtype=torch.float64), torch.ones(5, 2, dtype=torch.float64)
    opt = Gnome(model.parameters(), loss="relative_l2", relative_l2_smoothing=.02)
    opt2 = Gnome(other.parameters(), loss="relative_l2", relative_l2_smoothing=.02)
    for _ in range(3):
        torch.manual_seed(10)
        a = opt.step(lambda: (model(x), y), lambda: (model(x[:2]), y[:2]))
        torch.manual_seed(10)
        b = opt2.step([lambda: (other(x[:2]), y[:2]), lambda: (other(x[2:]), y[2:])],
                      lambda: (other(x[:2]), y[:2]))
        torch.testing.assert_close(a, b)
    for p, q in zip(model.parameters(), other.parameters()):
        torch.testing.assert_close(p, q)
    restored = Gnome(other.parameters())
    restored.load_state_dict(opt.state_dict())
    assert restored._loss_mode == "relative_l2"
    assert restored._relative_l2_smoothing == .02
    legacy = copy.deepcopy(opt.state_dict())
    legacy["gnome"] = {"step_count": 3}
    restored.load_state_dict(legacy)
    assert restored._step_count == 3
