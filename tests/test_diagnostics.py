from copy import deepcopy

import pytest
import torch
from torch import nn

from gnome import Gnome
from gnome.diagnostics import lm_damping


def make_run(trust_radius=0.05):
    torch.manual_seed(7)
    model = nn.Linear(2, 1).double()
    opt = Gnome(model.parameters(), trust_radius=trust_radius,
                precondition_frequency=1, weight_decay=0)
    x = torch.ones(3, 2, dtype=torch.float64)
    target = torch.full((3, 1), 10.0, dtype=torch.float64)
    return model, opt, lambda: (model(x), target)


@pytest.mark.parametrize("trust_radius", [None, 0.05])
def test_reports_last_damping_without_changing_state_or_rng(trust_radius):
    model, opt, closure = make_run(trust_radius)
    assert opt.get_diagnostics() == []
    assert not opt.state
    opt.step(closure, closure)
    assert all(record["lam"] is None for record in opt.get_diagnostics())
    opt.step(closure, closure)
    saved = deepcopy(opt.state_dict())
    rng = torch.get_rng_state().clone()
    records = opt.get_diagnostics()
    for p, record in zip(model.parameters(), records):
        assert record["lam"] == pytest.approx(float(opt.state[p]["lm_lambda"]))
        if trust_radius is None:
            assert record["lam"] == opt.param_groups[0]["eps"]
    current = opt.state_dict()
    assert current["param_groups"] == saved["param_groups"]
    assert current["gnome"] == saved["gnome"]
    torch.testing.assert_close(current["state"], saved["state"], rtol=0, atol=0)
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)

    # Turning off trust damping must report epsilon rather than the old lambda.
    opt.param_groups[0]["trust_radius"] = None
    opt.step(closure, closure)
    assert all(r["lam"] == opt.param_groups[0]["eps"] for r in opt.get_diagnostics())
    opt.param_groups[0]["trust_radius"] = 0.05
    opt.step(closure, closure)
    assert all(torch.isfinite(torch.tensor(r["lam"])) for r in opt.get_diagnostics())


def test_custom_metrics_filter_parameters_and_survive_checkpoint():
    model, opt, closure = make_run()
    for _ in range(3):
        opt.step(closure, closure)
    calls = []
    def curvature(context):
        calls.append(context["param"])
        assert not torch.is_grad_enabled()
        return {"curvature_max": context["state"]["gnd_m"].max()}
    records = opt.get_diagnostics([lm_damping, curvature], params=[1])
    assert calls == [1]
    assert records[0]["param"] == 1
    assert isinstance(records[0]["curvature_max"], float)
    assert len(opt.get_diagnostics([])) == 2
    assert all("lam" not in record for record in opt.get_diagnostics([]))

    restored = Gnome(model.parameters())
    restored.load_state_dict(deepcopy(opt.state_dict()))
    assert restored.get_diagnostics() == opt.get_diagnostics()


def test_observing_state_does_not_change_training():
    model, opt, closure = make_run()
    clone = deepcopy(model)
    other = Gnome(clone.parameters(), trust_radius=0.05,
                  precondition_frequency=1, weight_decay=0)
    x = torch.ones(3, 2, dtype=torch.float64)
    target = torch.full((3, 1), 10.0, dtype=torch.float64)
    other_closure = lambda: (clone(x), target)
    for step in range(4):
        torch.manual_seed(step)
        opt.step(closure, closure, surrogate_partition_sizes=[2, 1])
        opt.get_diagnostics([lm_damping, lambda c: {"grad_norm": c["state"]["grad_m"].norm()}])
        torch.manual_seed(step)
        other.step(other_closure, other_closure, surrogate_partition_sizes=[2, 1])
        for p, q in zip(model.parameters(), clone.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
