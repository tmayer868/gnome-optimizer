import pytest
import torch

from experiments.pinns import allen_cahn_pinn as ac


@pytest.mark.parametrize("use_bc", [False, True])
@pytest.mark.parametrize("weights", [(0.25, 2.0, 3.0), (0.0, 1.0, 0.0)])
def test_weighted_loss_matches_sum_of_block_mses(use_bc, weights):
    torch.manual_seed(0)
    model = ac.build_model("mlp", ac.build_embedding("none", 4, 1.0), 4, 3, 1)
    batch = ac.sample_batch(5, 3, 2, torch.device("cpu"))
    t, x, x_ic, t_bc = batch
    losses = [ac.pde_residual(model, t, x).square().mean(),
              ac.ic_residual(model, x_ic).square().mean()]
    if use_bc:
        losses.append(ac.bc_residual(model, t_bc).square().mean())
    expected = sum(w * loss for w, loss in zip(weights, losses))
    actual = ac.stacked_residuals(model, batch, use_bc, weights).square().mean()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("weights", [[1.0, -1.0, 1.0], [1.0, 1.0],
                                     [1.0, float("nan"), 1.0],
                                     [1.0, float("inf"), 1.0]])
def test_invalid_weights_are_rejected(weights):
    with pytest.raises(SystemExit):
        ac.parse_args({"weights": weights})
