import json

import pytest
import torch

from experiments.pinns import kdv_pinn as kdv
from experiments.common.pinn_options import make_autograd_engdw_functions


@pytest.mark.parametrize("weights", [(0.25, 2., 3.), (0., 1., 0.)])
def test_weighted_objective_and_engd_jacobian_agree(weights):
    torch.manual_seed(5)
    model = kdv.build_model("mlp", 3, 2, "none").double()
    batch = tuple(t.double() for t in kdv.sample_batch(3, 2, 1, torch.device("cpu")))
    t, x, xi, tb = batch
    blocks = [kdv.pde_residual(model, t, x), kdv.ic_residual(model, xi),
              kdv.bc_residual(model, tb)]
    expected = sum(w * r.square().mean() for w, r in zip(weights, blocks))
    stacked = kdv.stacked_residuals(model, batch, weights=weights)
    torch.testing.assert_close(stacked.square().mean(), expected)
    assert kdv.residual_partition_sizes(batch) == [3, 2, 3]
    residual_fn, jacobian_fn = make_autograd_engdw_functions(
        model, lambda model, batch: kdv.stacked_residuals(model, batch, weights=weights), 2)
    params = dict(model.named_parameters())
    r = residual_fn(params, batch).flatten()
    jac = jacobian_fn(params, batch)
    jac = torch.cat([jac[k].flatten(1) for k in params], 1)
    torch.testing.assert_close(r.square().sum(), expected)
    grads = torch.autograd.grad(expected, tuple(model.parameters()))
    gradient = torch.cat([g.flatten() for g in grads])
    torch.testing.assert_close(2 * jac.T @ r, gradient)



@pytest.mark.parametrize("weights", [[1., -1., 1.], [1., 1.], [1., float("nan"), 1.]])
def test_invalid_weights_rejected(weights):
    with pytest.raises(SystemExit):
        kdv.parse_args({"weights": weights})


@pytest.mark.parametrize("optimizer,partition", [
    ("gnome", True), ("gnome", False), ("soap", False),
    ("adamw", False), ("soap+ssbroyden", False), ("engdw", False),
])
def test_training_uses_weights_and_actual_auxiliary_partitions(tmp_path, monkeypatch, optimizer, partition):
    monkeypatch.setattr(kdv, "pick_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(kdv, "load_kdv_reference", lambda: (
        torch.linspace(0, 1, 2), torch.linspace(-1, 1, 3), torch.ones(2, 3)))
    seen = []
    original_step = kdv.Gnome.step
    def step(self, main, auxiliary, **kwargs):
        seen.append(kwargs.get("surrogate_partition_sizes"))
        return original_step(self, main, auxiliary, **kwargs)
    monkeypatch.setattr(kdv.Gnome, "step", step)
    args = kdv.parse_args(dict(
        optimizer=optimizer, steps=2, hidden=3, depth=2, embed="none",
        n_pde=3, n_ic=2, n_bc=1, weights=[0.5, 2., 3.],
        partition_residuals=partition, warmup_steps=0, soap_steps=1,
        log_every=1, quiet=True, runs_dir=str(tmp_path),
    ))
    path = kdv.train(args)
    records = [json.loads(line) for line in open(path)]
    hp = records[0]["hyperparameters"]
    assert hp["weights"] == [0.5, 2., 3.]
    assert hp["partition_residuals"] is partition
    assert records[-1]["completed"]
    if optimizer == "gnome":
        expected = [hp["n_pde_aux"], hp["n_ic_aux"], 3 * hp["n_bc_aux"]] if partition else None
        assert seen == [expected, expected]
