import copy
import json

import pytest
import torch

from experiments.pinns import kdv_pinn as kdv


def assert_promoted(before, after):
    if isinstance(before, torch.Tensor):
        torch.testing.assert_close(after.cpu(), before.cpu().to(after.dtype), rtol=0, atol=0)
    elif isinstance(before, dict):
        assert before.keys() == after.keys()
        for key in before:
            assert_promoted(before[key], after[key])
    elif isinstance(before, (tuple, list)):
        assert len(before) == len(after)
        for x, y in zip(before, after):
            assert_promoted(x, y)
    else:
        assert before == after


@pytest.mark.parametrize("optimizer", ["gnome", "soap", "adamw"])
def test_training_switch_preserves_state_and_reference(tmp_path, monkeypatch, optimizer):
    monkeypatch.setattr(kdv, "pick_device", lambda: torch.device("cpu"))
    t = torch.tensor([0., .123456789012345, 1.], dtype=torch.float64)
    x = torch.tensor([-1., .123456789012345, 1.], dtype=torch.float64)
    u = torch.ones(3, 3, dtype=torch.float64)
    monkeypatch.setattr(kdv, "load_kdv_reference", lambda: (t, x, u))
    original_switch, evaluate, factory = kdv.switch_to_float64, kdv.eval_rel_l2, kdv.build_optimizer
    schedulers, dtypes, transitions = [], [], []
    def build(*args, **kwargs):
        result = factory(*args, **kwargs)
        schedulers.append(result[2])
        return result
    def switch(model, opt):
        weights = copy.deepcopy(model.state_dict())
        state = copy.deepcopy(opt.state_dict()) if hasattr(opt, "state_dict") else dict(vars(opt))
        schedule = copy.deepcopy(schedulers[0].state_dict()) if schedulers[0] else None
        device = original_switch(model, opt)
        assert_promoted(weights, model.state_dict())
        if hasattr(opt, "state_dict"):
            assert_promoted(state, opt.state_dict())
            for values in opt.state.values():
                for key in ("grad_m", "gnd_m", "exp_avg", "exp_avg_sq"):
                    if key in values:
                        assert values[key].dtype == torch.float64
                for key in ("GG", "Q"):
                    for value in values.get(key, []):
                        if isinstance(value, torch.Tensor):
                            assert value.dtype == torch.float64
        else:
            assert opt.damping == state["damping"]
            assert all(p.dtype == torch.float64 for p in opt.params)
        if schedule is not None:
            assert schedulers[0].state_dict() == schedule
        transitions.append(device)
        return device
    def eval_model(model, tr, xr, ur, device):
        torch.testing.assert_close(tr, t, rtol=0, atol=0)
        torch.testing.assert_close(xr, x, rtol=0, atol=0)
        dtypes.append(next(model.parameters()).dtype)
        return evaluate(model, tr, xr, ur, device)
    monkeypatch.setattr(kdv, "build_optimizer", build)
    monkeypatch.setattr(kdv, "switch_to_float64", switch)
    monkeypatch.setattr(kdv, "eval_rel_l2", eval_model)
    args = kdv.parse_args(dict(
        optimizer=optimizer, float64=False, float64_after=2, steps=4,
        hidden=3, depth=2, embed="periodic", n_pde=3, n_ic=2, n_bc=1,
        warmup_steps=3, log_every=1,
        partition_residuals=True, quiet=True, runs_dir=str(tmp_path)))
    original_dtype = torch.get_default_dtype()
    path = kdv.train(args)
    assert torch.get_default_dtype() == original_dtype
    assert transitions == [torch.device("cpu")]
    assert dtypes[:4] == [torch.float32] * 2 + [torch.float64] * 2
    assert all(dtype == torch.float64 for dtype in dtypes[4:])
    records = [json.loads(line) for line in open(path)]
    assert records[0]["hyperparameters"]["float64_after"] == 2
    assert [r["step"] for r in records if r["type"] == "precision"] == [2]
    assert records[-1]["final_dtype"] == "torch.float64"


@pytest.mark.parametrize("overrides", [
    {"float64_after": -1}, {"float64_after": 4, "steps": 4},
    {"float64_after": 0, "float64": True},
])
def test_invalid_transition_rejected(overrides):
    with pytest.raises(SystemExit):
        kdv.parse_args(overrides)


@pytest.mark.parametrize("after,dtype", [(None, torch.float32), (0, torch.float64)])
def test_starting_dtype_and_cleanup(monkeypatch, after, dtype):
    args = kdv.parse_args({"float64": False, "float64_after": after})
    original = torch.get_default_dtype()
    def train(args):
        assert torch.get_default_dtype() == dtype
        raise RuntimeError("test cleanup")
    monkeypatch.setattr(kdv, "_train", train)
    with pytest.raises(RuntimeError, match="test cleanup"):
        kdv.train(args)
    assert torch.get_default_dtype() == original
