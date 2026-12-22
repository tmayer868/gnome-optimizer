from config_helpers import config_overrides

import json
import math

import pytest
import torch

from experiments.pinns import reaction_pinn as reaction


@pytest.fixture(autouse=True)
def double_cpu():
    dtype, threads = torch.get_default_dtype(), torch.get_num_threads()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    yield
    torch.set_default_dtype(dtype)
    torch.set_num_threads(threads)


@pytest.mark.parametrize("optimizer", ["gnome", "soap", "adamw"])
def test_training_and_metadata(tmp_path, monkeypatch, optimizer):
    torch.set_default_dtype(torch.float32)
    monkeypatch.setattr(reaction, "pick_device", lambda: torch.device("cpu"))
    reference = reaction.reaction_reference
    monkeypatch.setattr(reaction, "reaction_reference",
                        lambda rho: reference(rho, nt=9, nx=8))
    args = reaction.parse_args(config_overrides(reaction, [
        "--optimizer", optimizer, "--rho", "5", "--steps", "3", "--hidden", "3", "--depth", "3",
        "--n-pde", "7", "--n-ic", "4", "--n-bc", "3", "--lr", "0.05",
        "--log-every", "0", "--runs-dir", str(tmp_path),
        "--quiet",
    ]))
    args.weights = [0.25, 2.0, 3.0]
    args.fixed_dataset = False
    path = reaction.train(args)
    with open(path) as file:
        records = [json.loads(line) for line in file]
    meta = records[0]["hyperparameters"]
    assert meta["weights"] == args.weights
    assert meta["init_bound"] == args.init_bound
    assert meta["rho"] == 5 and meta["sampling"] == "resample_each_step"
    train = [r["metrics"] for r in records if r["type"] == "train"]
    assert len(train) == 3
    assert all(math.isfinite(r["loss"]) for r in train)
    assert train[-1]["training_seconds"] >= train[0]["training_seconds"] > 0
    end = records[-1]
    assert end["completed"] and math.isfinite(end["final_rel_l2"])
    assert end["training_seconds"] <= end["wall_time_seconds"]


@pytest.mark.parametrize("weights", [[1.0, -1.0, 1.0], [1.0, 1.0],
                                     [1.0, float("nan"), 1.0],
                                     [1.0, float("inf"), 1.0]])
def test_invalid_weights(weights):
    with pytest.raises(SystemExit):
        reaction.parse_args({"weights": weights})
