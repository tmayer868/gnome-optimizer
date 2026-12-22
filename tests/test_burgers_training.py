from config_helpers import config_overrides

import json
import math

import pytest
import torch

from experiments.pinns import burgers_pinn as burgers


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("optimizer", ["gnome", "soap", "adamw"])
@pytest.mark.parametrize("fixed", [False, True])
def test_existing_optimizers_and_fixed_sampling(tmp_path, monkeypatch, optimizer, fixed):
    monkeypatch.setattr(burgers, "pick_device", lambda: torch.device("cpu"))
    reference = burgers.burgers_reference
    monkeypatch.setattr(burgers, "burgers_reference", lambda: reference(nx=16, nt=5, cache_path=""))
    calls = []
    residual = burgers.stacked_residuals

    def capture(model, batch):
        calls.append(tuple(t.clone() for t in batch))
        return residual(model, batch)

    monkeypatch.setattr(burgers, "stacked_residuals", capture)
    args = burgers.parse_args(config_overrides(burgers, [
        "--optimizer", optimizer, "--hidden", "3", "--depth", "3", "--steps", "2",
        "--n-pde", "12", "--n-ic", "5", "--n-bc", "4", "--log-every", "0",
        "--warmup-steps", "0", "--runs-dir", str(tmp_path), "--no-jaxpi-ref", "--quiet",
    ] + (["--fixed-dataset"] if fixed else [])))
    with open(burgers.train(args)) as file:
        records = [json.loads(line) for line in file]
    main = [b for b in calls if len(b[0]) == 12]
    assert len(main) == 2
    assert all(torch.equal(a, b) for a, b in zip(*main)) == fixed
    if optimizer == "gnome" and fixed:
        aux = [b for b in calls if len(b[0]) == 8]
        assert len(aux) == 2
        for child, parent in zip(aux, main):
            groups = [(torch.cat(child[:2], 1), torch.cat(parent[:2], 1)),
                      (child[2], parent[2]), (child[3], parent[3])]
            for subset, full in groups:
                assert (subset[:, None] == full[None]).all(-1).any(-1).all()
    assert records[-1]["completed"] and math.isfinite(records[-1]["final_rel_l2"])
    assert [r["step"] for r in records if r["type"] == "val"] == [2]
