import json

import pytest
import torch
from torch import nn

from experiments.pinns import heat_6d as heat


class Exact(nn.Module):
    def forward(self, *coords):
        return heat.exact_solution(*coords)


def test_exact_solution_satisfies_forced_pde_initial_and_neumann_conditions():
    torch.manual_seed(3)
    batch = heat.sample_batch(13, 7, 11, torch.device("cpu"), torch.float64)
    pde, ic, bc = batch
    assert len(pde) == len(bc) == 6 and len(ic) == 5
    for residual in (heat.pde_residual(Exact(), *pde),
                     heat.ic_residual(Exact(), *ic),
                     heat.bc_residual(Exact(), *bc)):
        torch.testing.assert_close(residual, torch.zeros_like(residual), atol=2e-14, rtol=0)
    assert heat.residual_partition_sizes(batch) == [13, 7, 11]


def test_neumann_residual_measures_normal_derivative_not_value():
    class Linear(nn.Module):
        def forward(self, t, *xs):
            return 7 + t + sum((i + 1) * x for i, x in enumerate(xs))
    _, _, bc = heat.sample_batch(2, 2, 9, torch.device("cpu"), torch.float64)
    expected = sum((i + 1) * x for i, x in enumerate(bc[1:])) - torch.exp(.5 + bc[0])
    torch.testing.assert_close(heat.bc_residual(Linear(), *bc), expected)


def test_uniform_ball_surface_and_independent_evaluation_rng():
    torch.manual_seed(21)
    pde, ic, bc = heat.sample_batch(20000, 20000, 20000, torch.device("cpu"), torch.float64)
    for coords in (pde[1:], ic):
        x = torch.cat(coords, 1)
        r2 = x.square().sum(1)
        assert r2.max() <= 1
        assert r2.mean().item() == pytest.approx(5 / 7, abs=.006)
        torch.testing.assert_close(x.mean(0), torch.zeros(5, dtype=x.dtype), atol=.01, rtol=0)
    x = torch.cat(bc[1:], 1)
    torch.testing.assert_close(x.norm(dim=1), torch.ones(len(x), dtype=x.dtype))
    assert all(0 <= c.min() <= c.max() <= 1 for c in (pde[0], bc[0]))
    rng = torch.get_rng_state().clone()
    coords, reference = heat.make_eval_set(1000, torch.device("cpu"), torch.float64)
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    assert heat.eval_rel_l2(Exact(), coords, reference) == 0
    again, _ = heat.make_eval_set(1000, torch.device("cpu"), torch.float64)
    for a, b in zip(coords, again):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_engdw_residual_and_jacobian_match_autograd():
    torch.manual_seed(8)
    model = heat.PINN(hidden=3, depth=2).double()
    batch = heat.sample_batch(3, 2, 4, torch.device("cpu"), torch.float64)
    params = dict(model.named_parameters())
    residual, jacobian = heat.make_engdw_functions(model, chunk_size=2)
    actual = residual(params, batch)
    stacked = heat.stacked_residuals(model, batch)
    normalized = stacked / stacked.shape[0] ** .5
    torch.testing.assert_close(actual.flatten(), normalized)
    jac = jacobian(params, batch)
    # Compare all rows, including spatial derivatives in PDE and Neumann BC.
    for row in range(len(actual)):
        grads = torch.autograd.grad(normalized[row], tuple(params.values()), retain_graph=True)
        for (name, _), grad in zip(params.items(), grads):
            torch.testing.assert_close(jac[name][row], grad)


@pytest.mark.parametrize("optimizer,partition", [
    ("gnome", False), ("gnome", True), ("soap", False), ("adamw", False), ("engdw", False),
])
def test_training_smoke(tmp_path, monkeypatch, optimizer, partition):
    monkeypatch.setattr(heat, "pick_device", lambda: torch.device("cpu"))
    args = heat.parse_args(dict(
        optimizer=optimizer, fix_after=None, steps=2, hidden=3, depth=2, n_pde=4, n_ic=3, n_bc=2,
        n_eval=12, dtype="float64", warmup_steps=0, log_every=1, quiet=True,
        runs_dir=str(tmp_path), partition_residuals=partition,
        diagnostics_every=1 if optimizer == "gnome" else 0,
    ))
    path = heat.train(args)
    records = [json.loads(line) for line in open(path)]
    hp = records[0]["hyperparameters"]
    assert hp["spatial_dimensions"] == 5
    assert hp["boundary_condition"] == "Neumann"
    assert hp["partition_residuals"] == partition
    assert records[-1]["completed"]
    assert torch.isfinite(torch.tensor(records[-1]["final_rel_l2"]))


@pytest.mark.parametrize("optimizer,fix_after,engdw_fixed", [
    ("gnome", None, False), ("gnome", 0, False), ("gnome", 2, False),
    ("soap", 2, False), ("adamw", 2, False), ("engdw", 2, False),
    ("engdw", 2, True),
])
def test_fix_after_keeps_training_batch_and_auxiliary_subsets(
    tmp_path, monkeypatch, optimizer, fix_after, engdw_fixed,
):
    monkeypatch.setattr(heat, "pick_device", lambda: torch.device("cpu"))
    training, validation = [], []

    def snapshot(batch):
        return [torch.cat(coords, 1).detach().clone() for coords in batch]

    original_residuals = heat.stacked_residuals
    original_step = heat.ENGDW.step
    original_terms = heat.term_losses

    def residuals(model, batch):
        training.append(snapshot(batch))
        return original_residuals(model, batch)

    def engdw_step(self, batch):
        training.append(snapshot(batch))
        return original_step(self, batch)

    def terms(model, batch):
        validation.append(snapshot(batch))
        return original_terms(model, batch)

    monkeypatch.setattr(heat, "stacked_residuals", residuals)
    monkeypatch.setattr(heat.ENGDW, "step", engdw_step)
    monkeypatch.setattr(heat, "term_losses", terms)
    args = heat.parse_args(dict(
        optimizer=optimizer, fix_after=fix_after, engdw_fixed=engdw_fixed,
        steps=4, hidden=3, depth=2, n_pde=4, n_ic=3, n_bc=2,
        n_eval=12, dtype="float64", warmup_steps=0, log_every=1, quiet=True,
        runs_dir=str(tmp_path), partition_residuals=True,
    ))
    path = heat.train(args)
    main = training[::2] if optimizer == "gnome" else training
    assert len(main) == len(validation) == 4
    fixed_from = 0 if engdw_fixed else fix_after
    for step in range(4):
        for block in range(3):
            if step > 0:
                is_fixed = fixed_from is not None and step > fixed_from
                assert torch.equal(main[step][block], main[step - 1][block]) == is_fixed
            assert not torch.equal(validation[step][block], main[step][block])
            if optimizer == "gnome" and fixed_from is not None and step >= fixed_from:
                aux = training[2 * step + 1][block]
                # Compare whole coordinate rows, including time; no replacement.
                matches = (aux[:, None, :] == main[step][block][None, :, :]).all(-1)
                assert matches.sum(1).eq(1).all()
                assert matches.sum(0).le(1).all()
    records = [json.loads(line) for line in open(path)]
    assert records[0]["hyperparameters"]["fixed_from_step"] == fixed_from
    events = [record for record in records if record["type"] == "sampling"]
    assert [record["step"] for record in events] == ([] if fixed_from is None else [fixed_from])


@pytest.mark.parametrize("value", [-1, 4, 1.5, True, "later"])
def test_fix_after_validation(value):
    with pytest.raises(SystemExit):
        heat.parse_args(dict(steps=4, fix_after=value))
