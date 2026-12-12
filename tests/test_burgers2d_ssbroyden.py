"""Exercise Burgers2D's SOAP handoff with Scimba's real line search."""
import json
import math

import pytest
import torch

from experiments.baselines import SOAP
from experiments.common.config import default_config_path, load_config_dict, write_config
from experiments.baselines.ssbroyden import ssbroyden_class
from experiments.pinns import burgers2d_pinn as burgers


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("soap_steps,fixed,fix_after", [
    (0, False, None), (2, False, None), (2, True, None),
    (2, False, 0), (2, False, 1), (2, False, 3),
])
def test_real_refinement(tmp_path, monkeypatch, soap_steps, fixed, fix_after):
    pytest.importorskip("scimba_torch")
    cls = ssbroyden_class()
    original_step, original_soap_step = cls.step, SOAP.step
    original_build = burgers.build_ssbroyden_phase
    original_residuals, original_terms = burgers.stacked_residuals, burgers.term_losses
    warm_params, warm_updates, refinement_batches, validation_batches = [], [], [], []
    warm_batches, decreases = [], []
    inside_refinement = False

    def flatten(batch):
        return tuple(t for block in batch for t in block)

    def soap_step(opt, *args, **kwargs):
        params = opt.param_groups[0]["params"]
        before = [p.detach().clone() for p in params]
        result = original_soap_step(opt, *args, **kwargs)
        warm_params[:] = [p.detach().clone() for p in params]
        warm_updates.append(any(not torch.equal(p, old) for p, old in zip(params, before)))
        return result

    def build_refinement(model, args):
        params = list(model.parameters())
        for p, expected in zip(params, warm_params):
            torch.testing.assert_close(p, expected)
        opt = original_build(model, args)
        h = opt.state[params[0]]["Hk"]
        torch.testing.assert_close(h, torch.eye(h.shape[0], dtype=h.dtype, device=h.device))
        assert opt.param_groups[0]["method"] == "ssbroyden"
        return opt

    def residuals(model, batch):
        # Keep references alive so address reuse cannot hide resampling.
        (refinement_batches if inside_refinement else warm_batches).append(flatten(batch))
        return original_residuals(model, batch)

    def terms(model, batch):
        validation_batches.append(flatten(batch))
        return original_terms(model, batch)

    def step(opt, closure):
        nonlocal inside_refinement
        inside_refinement = True
        before = float(closure().detach())
        grads = [p.grad.clone() for p in opt._params]
        repeated = closure()
        assert float(repeated.detach()) == pytest.approx(before)
        for p, expected in zip(opt._params, grads):
            torch.testing.assert_close(p.grad, expected)
        result = original_step(opt, closure)
        after = float(closure().detach())
        decreases.append(after < before)
        assert after <= before + 1e-12
        inside_refinement = False
        return result

    monkeypatch.setattr(burgers, "pick_device", lambda: torch.device("mps"))
    monkeypatch.setattr(SOAP, "step", soap_step)
    monkeypatch.setattr(cls, "step", step)
    monkeypatch.setattr(burgers, "build_ssbroyden_phase", build_refinement)
    monkeypatch.setattr(burgers, "stacked_residuals", residuals)
    monkeypatch.setattr(burgers, "term_losses", terms)
    config = load_config_dict(default_config_path(burgers.__file__))
    config.update(optimizer="soap+ssbroyden", steps=5, hidden=3, depth=3,
                  n_pde=7, n_ic=4, n_bc=3, n_eval_t=3, n_eval_x=5,
                  fixed_dataset=fixed, fix_after=fix_after, dtype="float32",
                  log_every=0, runs_dir=str(tmp_path), quiet=True)
    config["optimizers"]["soap+ssbroyden"].update(
        soap_steps=soap_steps, beta1=0.8, beta2=0.96, weight_decay=0.001,
        warmup_steps=0, cosine_decay=0.1,
    )
    path = write_config(tmp_path / "config.py", config)
    args = burgers.parse_args(["--config", str(path)])
    previous_dtype = torch.get_default_dtype()
    with open(burgers.train(args)) as file:
        records = [json.loads(line) for line in file]
    assert torch.get_default_dtype() == previous_dtype
    meta = records[0]["hyperparameters"]
    freeze = 0 if fixed else min(soap_steps, fix_after if fix_after is not None else soap_steps)
    assert meta["dtype"] == "float64" and meta["device"] == "cpu"
    assert meta["fixed_dataset"] == fixed
    assert meta["fixed_from_step"] == freeze
    assert meta["sampling"] == ("fixed" if freeze == 0 else
                                "resample_then_fixed" if fix_after is not None else
                                "resample_soap_then_fixed")
    assert meta["opt.soap_steps"] == soap_steps
    assert meta["opt.ssbroyden_steps"] == 5 - soap_steps
    assert meta["opt.betas"] == [0.8, 0.96]
    assert meta["opt.shampoo_beta"] == 0.96
    assert meta["opt.weight_decay"] == 0.001
    assert meta["opt.ssbroyden_weight_decay"] == 0
    assert meta["opt.ssbroyden_schedule"] == "none"
    assert meta["opt.method"] == "ssbroyden"
    assert meta["opt.scimba_version"]
    assert meta["opt.inverse_hessian_bytes"] == 8 * meta["n_params"] ** 2
    train = [r["metrics"] for r in records if r["type"] == "train"]
    assert [m["phase"] for m in train] == ["soap"] * soap_steps + ["ssbroyden"] * (5 - soap_steps)
    if soap_steps:
        assert any(warm_updates)
        # The two-step cosine schedule reaches its midpoint on the second SOAP step.
        assert [m["lr"] for m in train[:soap_steps]] == pytest.approx([1e-3, 5.5e-4])
    assert all(m["lr"] == args.ssbroyden_lr for m in train[soap_steps:])
    assert [r["step"] for r in records if r["type"] == "val"] == ([soap_steps, 5] if soap_steps else [5])
    assert any(decreases)
    assert all(t.dtype == torch.float64 for t in refinement_batches[0])
    assert len({tuple(t.data_ptr() for t in batch) for batch in refinement_batches}) == 1
    all_training = warm_batches + [refinement_batches[0]]
    for i, batch in enumerate(all_training):
        same = all(a is b for a, b in zip(batch, refinement_batches[0]))
        assert same == (i >= freeze)
    assert all(not torch.equal(batch[0], refinement_batches[0][0]) for batch in validation_batches)
    assert records[-1]["completed"] and math.isfinite(records[-1]["final_rel_l2"])


@pytest.mark.parametrize("change", [
    {"soap_steps": -1}, {"soap_steps": 5}, {"ssbroyden_lr": 0},
    {"ssbroyden_tolerance_grad": -1}, {"beta1": 1.0}, {"beta2": -0.1},
    {"weight_decay": -1}, {"lr": 0}, {"diagnostics_every": 1},
    {"fix_after": -1}, {"fix_after": 5},
])
def test_invalid_settings(change):
    settings = dict(optimizer="soap+ssbroyden", steps=5, soap_steps=2)
    settings.update(change)
    with pytest.raises(SystemExit):
        burgers.parse_args(settings)


def test_pilot_config():
    path = default_config_path(burgers.__file__).with_name("burgers2d_soap_ssbroyden_pilot.py")
    args = burgers.parse_args(["--config", str(path)])
    assert args.optimizer == "soap+ssbroyden"
    assert args.soap_steps == 500 and args.steps == 1000


@pytest.mark.parametrize("fix_after", [0, 1])
def test_fixed_gnome_auxiliary_coordinates(tmp_path, monkeypatch, fix_after):
    monkeypatch.setattr(burgers, "pick_device", lambda: torch.device("cpu"))
    original_sample = burgers.sample_aux_from_batch
    calls = []

    def sample(batch, *counts):
        aux = original_sample(batch, *counts)
        for main_block, aux_block in zip(batch, aux):
            main_rows = torch.cat(main_block, dim=1)
            aux_rows = torch.cat(aux_block, dim=1)
            assert all(any(torch.equal(row, main) for main in main_rows) for row in aux_rows)
        calls.append(batch)
        return aux

    monkeypatch.setattr(burgers, "sample_aux_from_batch", sample)
    args = burgers.parse_args(dict(
        optimizer="gnome", steps=2, hidden=3, depth=3, n_pde=9, n_ic=4, n_bc=4,
        n_eval_t=3, n_eval_x=5, fix_after=fix_after, partition_residuals=True,
        log_every=0, runs_dir=str(tmp_path), quiet=True,
    ))
    with open(burgers.train(args)) as file:
        records = [json.loads(line) for line in file]
    assert len(calls) == 2 - fix_after
    assert records[-1]["completed"] and math.isfinite(records[-1]["final_rel_l2"])
