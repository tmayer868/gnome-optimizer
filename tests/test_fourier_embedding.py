import math

import pytest
import torch

from experiments.common import TrainableFourierEmbedding
from experiments.pinns import allen_cahn_pinn as ac
from experiments.pinns import wave_pinn as wave


@pytest.mark.parametrize("include_input", [False, True])
def test_fourier_projects_periodic_features_and_preserves_time(include_input):
    torch.manual_seed(0)
    embed = TrainableFourierEmbedding(2, 8, 1.0, include_input=include_input).double()
    t, x = torch.rand(2, 5, 1, dtype=torch.float64)
    z = torch.cat([t, torch.cos(math.pi * x), torch.sin(math.pi * x)], dim=1)
    projection = z @ embed.B
    expected = torch.cat([projection.sin(), projection.cos()], dim=1)
    if include_input:
        expected = torch.cat([z, expected], dim=1)
    assert embed.B.shape == (3, 4)
    assert embed.out_dim == (11 if include_input else 8)
    torch.testing.assert_close(embed(t, x), expected)
    torch.testing.assert_close(embed(t, x), embed(t, x + 2), atol=1e-13, rtol=1e-13)
    assert not torch.allclose(embed(t, x), embed(t + 2, x))


def test_custom_periodic_coordinates_and_harmonics():
    embed = TrainableFourierEmbedding(
        3, 12, 1.0, include_input=True, periodic_dims=(0, 2),
        wavenumber=2 * math.pi, n_harmonics=3,
    ).double()
    x, t, y = torch.rand(3, 4, 1, dtype=torch.float64)
    assert embed.B.shape == (13, 6)
    assert embed.out_dim == 25
    expected = embed(x, t, y)
    torch.testing.assert_close(expected, embed(x + 1, t, y), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(expected, embed(x, t, y + 1), atol=1e-12, rtol=1e-12)
    # A single periodic coordinate is supported explicitly too.
    single = TrainableFourierEmbedding(1, 4, periodic_dims=(0,)).double()
    torch.testing.assert_close(single(x), single(x + 2), atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match="coordinate tensors"):
        embed(x, t)


@pytest.mark.parametrize("arch", ["mlp", "modified", "fused", "fused-modified"])
def test_allen_cahn_periodic_values_and_derivatives_after_learning(arch):
    torch.manual_seed(4)
    model = ac.build_model(arch, ac.build_embedding("fourier", 8, 1.0), 5, 4).double()
    embedding = next(m for m in model.modules() if isinstance(m, TrainableFourierEmbedding))
    # Verify invariance under learned projections even if an experiment freezes B.
    embedding.B.requires_grad_(True)
    before = embedding.B.detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    t, x = torch.rand(2, 9, 1, dtype=torch.float64)
    for _ in range(3):
        opt.zero_grad()
        (model(t, x) - x.square()).square().mean().backward()
        assert embedding.B.grad is not None and embedding.B.grad.norm() > 0
        opt.step()
    assert not torch.equal(before, embedding.B)

    def boundary_jet(position):
        boundary = torch.full_like(t, position, requires_grad=True)
        u = model(t, boundary)
        ux = torch.autograd.grad(u.sum(), boundary, create_graph=True)[0]
        uxx = torch.autograd.grad(ux.sum(), boundary, create_graph=True)[0]
        return u, ux, uxx

    for left, right in zip(boundary_jet(-1), boundary_jet(1)):
        torch.testing.assert_close(left, right, atol=1e-11, rtol=1e-11)


def test_wave_fourier_keeps_dirichlet_output_transform():
    model = wave.MLP(wave.build_embedding("fourier", 8, 1.0), hidden=5, depth=3,
                     hard_bc=True).double()
    t = torch.linspace(0, 1, 5, dtype=torch.float64).unsqueeze(1)
    for x in (torch.zeros_like(t), torch.ones_like(t)):
        torch.testing.assert_close(model(t, x), torch.zeros_like(t), atol=1e-14, rtol=0)
