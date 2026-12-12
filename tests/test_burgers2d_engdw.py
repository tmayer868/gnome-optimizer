import json
import math

import pytest
import torch
from torch.nn.utils import parameters_to_vector

from experiments.baselines import ENGDW
from experiments.common.config import default_config_path, load_config_dict, write_config
from experiments.pinns import burgers2d_pinn as burgers


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("chunk", [1, 3, 32])
def test_residual_jacobian_and_parameter_space_update(chunk):
    model = burgers.PINN(hidden=3, depth=3).double()
    batch = burgers.sample_batch(5, 3, 4, torch.device("cpu"), torch.float64)
    # Exercise each boundary face, including non-negligible exact targets.
    batch[2][0][:] = 0.7
    batch[2][1][:] = torch.tensor([[0.0], [1.0], [0.4], [0.4]])
    batch[2][2][:] = torch.tensor([[0.4], [0.4], [0.0], [1.0]])
    residual, jacobian = burgers.make_engdw_functions(model, chunk)
    params = dict(model.named_parameters())
    stacked = burgers.stacked_residuals(model, batch)
    expected = stacked.flatten() / math.sqrt(stacked.numel())
    torch.testing.assert_close(residual(params, batch).flatten(), expected, rtol=1e-12, atol=1e-12)
    J = torch.stack([
        torch.cat([g.flatten() for g in torch.autograd.grad(row, tuple(params.values()), retain_graph=True)])
        for row in expected
    ])
    actual = jacobian(params, batch)
    actual = torch.cat([actual[k].flatten(1) for k in params], 1)
    torch.testing.assert_close(actual, J, rtol=1e-10, atol=1e-11)
    theta = parameters_to_vector(model.parameters()).detach().clone()
    damping, lr = 1e-3, 0.05
    # An independent parameter-space least-squares solve checks the full step.
    matrix = torch.cat((J, math.sqrt(damping) * torch.eye(theta.numel(), dtype=theta.dtype)))
    rhs = torch.cat((expected.detach(), torch.zeros_like(theta)))
    delta = torch.linalg.lstsq(matrix, rhs, driver="gelsd").solution
    opt = ENGDW(model, residual, jacobian_fn=jacobian, lr=lr, damping=damping)
    assert opt.step(batch) == pytest.approx(expected.square().sum().item())
    torch.testing.assert_close(parameters_to_vector(model.parameters()), theta - lr * delta,
                               rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("line_search", [False, True])
def test_training_config_metadata_and_sampling(tmp_path, monkeypatch, fixed, line_search):
    # Verify forced float64 falls back from MPS without changing global dtype.
    monkeypatch.setattr(burgers, "pick_device", lambda: torch.device("mps"))
    training, validation = [], []
    original_step, original_terms = ENGDW.step, burgers.term_losses

    def clone(batch):
        return tuple(t.clone() for block in batch for t in block)

    def step(self, batch):
        training.append(clone(batch))
        return original_step(self, batch)

    def terms(model, batch):
        validation.append(clone(batch))
        return original_terms(model, batch)

    monkeypatch.setattr(ENGDW, "step", step)
    monkeypatch.setattr(burgers, "term_losses", terms)
    config = load_config_dict(default_config_path(burgers.__file__))
    config.update(optimizer="engdw", hidden=3, depth=3, steps=3,
                  n_pde=5, n_ic=3, n_bc=4, n_eval_t=3, n_eval_x=5,
                  log_every=2, dtype="float32", runs_dir=str(tmp_path), quiet=True)
    config["optimizers"]["engdw"].update(
        engdw_chunk=3, engdw_damping=0.001, engdw_momentum=0.9,
        lr=0.05, engdw_fixed=fixed, engdw_line_search=line_search)
    config_path = write_config(tmp_path / "config.py", config)
    args = burgers.parse_args(["--config", str(config_path)])
    original_dtype = torch.get_default_dtype()
    with open(burgers.train(args)) as file:
        records = [json.loads(line) for line in file]
    assert torch.get_default_dtype() == original_dtype
    cfg = records[0]["hyperparameters"]
    assert cfg["device"] == "cpu" and cfg["dtype"] == "float64"
    assert cfg["opt.schedule"] == "none" and cfg["opt.weight_decay"] == 0
    assert cfg["opt.momentum"] == 0.9 and cfg["opt.damping"] == 0.001
    assert cfg["opt.residual_scaling"] == "1/sqrt(N_block)"
    assert cfg["n_pde_aux"] == cfg["n_ic_aux"] == cfg["n_bc_aux"] == 0
    assert cfg["fixed_dataset"] == fixed
    assert all(torch.equal(a, b) for a, b in zip(training[0], training[1])) == fixed
    assert all(t.dtype == torch.float64 for t in training[0])
    assert not torch.equal(validation[0][0], training[0][0])
    assert not torch.equal(validation[0][0], validation[1][0])
    metrics = [r["metrics"] for r in records if r["type"] == "train"]
    assert len(metrics) == 3 and all(math.isfinite(m["loss"]) for m in metrics)
    assert all(m["lr"] in cfg["opt.ls_grid"] if line_search else m["lr"] == 0.05 for m in metrics)
    assert [r["step"] for r in records if r["type"] == "val"] == [2, 3]
    assert records[-1]["completed"] and math.isfinite(records[-1]["final_rel_l2"])


@pytest.mark.parametrize("change", [
    {"engdw_damping": 0}, {"engdw_damping": float("nan")},
    {"engdw_momentum": 1}, {"engdw_momentum": -0.1},
    {"engdw_chunk": 0}, {"lr": -1}, {"n_ic": 0},
    {"diagnostics_every": 1},
])
def test_invalid_engdw_options(change):
    with pytest.raises(SystemExit):
        burgers.parse_args({"optimizer": "engdw", **change})


@pytest.mark.parametrize("optimizer", ["gnome", "soap", "adamw"])
def test_existing_optimizer_smoke(tmp_path, monkeypatch, optimizer):
    monkeypatch.setattr(burgers, "pick_device", lambda: torch.device("cpu"))
    args = burgers.parse_args(dict(
        optimizer=optimizer, hidden=3, depth=3, steps=1, n_pde=5, n_ic=3, n_bc=4,
        n_eval_t=3, n_eval_x=5, log_every=0, runs_dir=str(tmp_path), quiet=True,
    ))
    with open(burgers.train(args)) as file:
        records = [json.loads(line) for line in file]
    assert records[-1]["completed"] and math.isfinite(records[-1]["final_rel_l2"])
