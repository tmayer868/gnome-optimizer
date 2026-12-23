from config_helpers import config_overrides

import json
import math

import pytest
import torch

from experiments.pinns import convection_pinn as convection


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
@pytest.mark.parametrize("embed", ["none", "periodic"])
def test_training_and_metadata(tmp_path, monkeypatch, optimizer, embed):
    torch.set_default_dtype(torch.float32)
    monkeypatch.setattr(convection, "pick_device", lambda: torch.device("cpu"))
    reference = convection.convection_reference
    monkeypatch.setattr(convection, "convection_reference",
                        lambda beta: reference(beta, nt=9, nx=8))
    args = convection.parse_args(config_overrides(convection, [
        "--optimizer", optimizer, "--embed", embed, "--steps", "2",
        "--hidden", "3", "--depth", "3", "--n-pde", "7", "--n-ic", "4",
        "--n-bc", "3",
        "--log-every", "1", "--runs-dir", str(tmp_path), "--quiet",
    ]))
    args.fixed_dataset = False
    args.weights = [0.25, 2.0, 3.0]
    path = convection.train(args)
    with open(path) as file:
        records = [json.loads(line) for line in file]
    meta = records[0]["hyperparameters"]
    assert meta["weights"] == args.weights
    assert meta["init_bound"] == args.init_bound
    assert meta["sampling"] == "resample_each_step"
    assert meta["blocks"] == (["pde", "ic", "bc"] if embed == "none" else ["pde", "ic"])
    train = [r["metrics"] for r in records if r["type"] == "train"]
    assert len(train) == 2
    assert all(math.isfinite(r["loss"]) for r in train)
    assert records[-1]["completed"]
    assert math.isfinite(records[-1]["final_rel_l2"])


@pytest.mark.parametrize("weights", [[1.0, -1.0, 1.0], [1.0, 1.0],
                                     [1.0, float("nan"), 1.0],
                                     [1.0, float("inf"), 1.0]])
def test_invalid_weights(weights):
    with pytest.raises(SystemExit):
        convection.parse_args({"weights": weights})
