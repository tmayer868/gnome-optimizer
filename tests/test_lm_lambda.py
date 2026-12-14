"""Regression checks for the diagonal trust-region damping solve."""

import pytest
import torch

from gnome import Gnome


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("warm_start", [False, True])
def test_spectral_tensor_with_device_radius(device, warm_start):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")

    # Construct an active constraint with a known root on a 5D FNO weight.
    m = torch.linspace(-0.01, 0.01, 4096, dtype=torch.float64).reshape(8, 8, 8, 4, 2)
    v = 0.1 + 20 * m.abs()
    expected = 0.4
    radius = (m / (v + expected)).norm().to(device=device, dtype=torch.float32)
    previous = radius.new_tensor(0.35) if warm_start else None
    lam = Gnome._lm_lambda(m.float().to(device), v.float().to(device),
                           radius, 1e-12, lam_prev=previous)
    torch.testing.assert_close(lam, radius.new_tensor(expected), rtol=2e-6, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("eps", [1e-12, 1e-18])
@pytest.mark.parametrize("warm_start", [False, True])
def test_small_epsilon_does_not_pin_active_constraint_to_floor(dtype, eps, warm_start):
    # The low-curvature coordinate needs damping near 1. In FP32, forming
    # m**2 / (v + eps)**3 overflows at eps=1e-18 and freezes the old solver.
    m = torch.tensor([1.0, 1.0], dtype=dtype)
    v = torch.tensor([0.0, 10.0], dtype=dtype)
    previous = m.new_tensor(eps) if warm_start else None

    lam = Gnome._lm_lambda(m, v, T=1.0, eps=eps, lam_prev=previous)

    assert torch.isfinite(lam)
    assert lam > 1.0
    # A positive lambda with norm 1 uniquely solves this active constraint.
    torch.testing.assert_close((m / (v + lam)).norm(), m.new_tensor(1.0),
                               rtol=1e-6, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("eps", [1e-12, 1e-18])
@pytest.mark.parametrize("gradient", [[0.0, 0.0], [0.0, 0.1]])
def test_zero_or_slack_gradient_returns_epsilon(dtype, eps, gradient):
    m = torch.tensor(gradient, dtype=dtype)
    v = torch.tensor([0.0, 10.0], dtype=dtype)

    lam = Gnome._lm_lambda(m, v, T=1.0, eps=eps, lam_prev=m.new_tensor(0.1))

    torch.testing.assert_close(lam, m.new_tensor(eps), rtol=0, atol=0)
    assert (m / (v + lam)).norm() <= 1.0
