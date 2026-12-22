import json
import math

import pytest
import torch

from experiments.pinns import burgers2d_pinn as burgers


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    yield
    torch.set_num_threads(previous)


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
