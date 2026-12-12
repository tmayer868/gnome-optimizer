import numpy as np
import pytest
import torch
from torch import nn

from experiments.pinns import burgers_pinn as burgers


def test_cole_hopf_against_independent_high_precision_values():
    # Independent 90-digit Fourier/Bessel evaluation of the heat potential,
    # using 220 modes, then u = -2*nu*phi_x/phi. Includes the shock region.
    points = [
        (0.01, 0.25, -0.7227463932960282562806007668),
        (0.3, 0.01, -0.2395406793895481648560728323),
        (0.51, 0.00390625, -0.5308193551693579430990026624),
        (0.52, -0.00390625, 0.5303381480678405528915916645),
        (0.75, 0.5, -0.4614132968586713354228604156),
        (1.0, 0.001953125, -0.1612542750712535489247471264),
    ]
    for t, x, expected in points:
        actual = burgers.burgers_cole_hopf([t], [x])[0, 0]
        assert actual == pytest.approx(expected, abs=1e-14, rel=0)


def test_full_grid_quadrature_convergence_and_conditions():
    t, x, u = burgers.burgers_reference(cache_path="")
    refined = burgers.burgers_cole_hopf(t.numpy(), x.numpy(), quadrature_order=512)
    assert all(v.dtype == torch.float64 for v in (t, x, u))
    assert u.shape == (101, 1024)
    assert np.max(np.abs(u.numpy() - refined)) < 1e-14
    np.testing.assert_allclose(u[0], -np.sin(np.pi * x.numpy()), atol=1e-15, rtol=0)
    special = burgers.burgers_cole_hopf(t.numpy(), [-1, -0.00390625, 0, 0.00390625, 1])
    assert np.max(np.abs(special[:, [0, 2, 4]])) < 1e-14
    assert np.max(np.abs(special[:, 1] + special[:, 3])) < 1e-14


def test_cache_rejects_legacy_data_and_reuses_matching_reference(tmp_path, monkeypatch):
    cache = str(tmp_path / "reference.pt")
    torch.save({"t": torch.zeros(5, dtype=torch.float64),
                "x": torch.zeros(16, dtype=torch.float64),
                "u": torch.zeros(5, 16, dtype=torch.float64)}, cache)
    fresh = burgers.burgers_reference(nx=16, nt=5, cache_path=cache)
    assert fresh[2].abs().max() > 0.9
    assert torch.load(cache, weights_only=True)["metadata"]["method"] == "cole_hopf_v1"

    def unexpected_generation(*args, **kwargs):
        raise AssertionError("matching cache should be reused")

    monkeypatch.setattr(burgers, "burgers_cole_hopf", unexpected_generation)
    reused = burgers.burgers_reference(nx=16, nt=5, cache_path=cache)
    assert all(torch.equal(a, b) for a, b in zip(fresh, reused))


def test_reference_evaluation_preserves_small_float64_errors():
    class Constant(nn.Module):
        def __init__(self):
            super().__init__()
            self.value = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        def forward(self, t, x):
            return self.value.expand_as(t)

    model = Constant()
    t = torch.tensor([0, 1], dtype=torch.float64)
    x = torch.tensor([-1, 0], dtype=torch.float64)
    reference = torch.full((2, 2), 1 + 1e-10, dtype=torch.float64)
    error = burgers.eval_rel_l2(model, t, x, reference, torch.device("cpu"), batch_size=2)
    assert error == pytest.approx(1e-10, rel=1e-6)
    assert model.training and model.value.dtype == torch.float32
