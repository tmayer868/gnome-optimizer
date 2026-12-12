import json
import math
from pathlib import Path

import pytest
import torch

from experiments.common.config import default_config_path, load_config_dict, write_config
from experiments.pinns import poisson5d_pinn as poisson


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("depth,fuse_every,chunks", [
    (2, 0, []), (7, 0, [5]), (7, 1, [1] * 5), (7, 2, [2, 2, 1]), (7, 9, [5]),
])
def test_fusing_preserves_function_and_laplacian(depth, fuse_every, chunks):
    torch.manual_seed(12)
    control = poisson.build_model("fused", 5, hidden=3, depth=depth, fuse_every=1).double()
    torch.manual_seed(12)
    fused = poisson.build_model("fused", 5, hidden=3, depth=depth, fuse_every=fuse_every).double()
    assert fused.chunks == chunks
    assert len(list(fused.parameters())) == len(chunks) + 2
    assert sum(p.numel() for p in fused.parameters()) == sum(p.numel() for p in control.parameters())
    x = torch.rand(4, 5, dtype=torch.float64, requires_grad=True)
    torch.testing.assert_close(fused(x), control(x), rtol=0, atol=0)
    torch.testing.assert_close(poisson.laplacian_exact(fused, x),
                               poisson.laplacian_exact(control, x), rtol=0, atol=0)


@pytest.mark.parametrize("bc_volume_weight", [False, True])
def test_fused_functional_residual_matches_autograd(bc_volume_weight):
    model = poisson.build_model("fused", 5, hidden=3, depth=5, fuse_every=2).double()
    interior = torch.rand(3, 5, dtype=torch.float64, requires_grad=True)
    boundary = poisson.sample_boundary(2, 5, torch.device("cpu"), torch.float64)
    residual = poisson.make_functional_residual(model, 5, bc_volume_weight)
    expected = torch.cat([
        poisson.pde_residual(model, interior) / math.sqrt(3),
        poisson.bc_residual(model, boundary) / math.sqrt(2) * (math.sqrt(10) if bc_volume_weight else 1),
    ])
    actual = residual(dict(model.named_parameters()), interior.detach(), boundary)
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("optimizer", ["gnome", "soap", "adamw", "engdw"])
@pytest.mark.parametrize("arch", ["mlp", "fused"])
def test_training_from_config_with_each_optimizer(tmp_path, monkeypatch, optimizer, arch):
    monkeypatch.setattr(poisson, "pick_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = load_config_dict(default_config_path(poisson.__file__))
    config.update(optimizer=optimizer, arch=arch, fuse_every=2, d=5, hidden=3, depth=5,
                  steps=3, n_int=3, n_bc=2, n_eval=8, dtype="float64", log_every=1,
                  diagnostics_every=0, quiet=True, runs_dir=str(tmp_path / "runs"))
    block = config["optimizers"][optimizer]
    block["lr"] = 1e-3
    if optimizer == "engdw":
        block.update(engdw_chunk=2, engdw_damping=0.1, engdw_line_search=False)
    else:
        block["warmup_steps"] = 0
    config["optimizers"]["gnome"].update(aux_n_int=2, aux_n_bc=2)
    path = write_config(tmp_path / "config.py", config)
    args = poisson.parse_args(["--config", str(path)])
    records = [json.loads(line) for line in Path(poisson.train(args)).read_text().splitlines()]
    meta = records[0]["hyperparameters"]
    assert meta["arch"] == arch
    assert meta["fuse_every"] == ([2, 1] if arch == "fused" else None)
    training = [r for r in records if r["type"] == "train"]
    assert len(training) == 3 and all(math.isfinite(r["metrics"]["loss"]) for r in training)
    assert records[-1]["completed"] and math.isfinite(records[-1]["final_rel_l2"])


@pytest.mark.parametrize("overrides", [
    {"arch": "unknown"}, {"fuse_every": -1}, {"fuse_every": 1.5},
    {"depth": 1}, {"hidden": 0}, {"d": 0},
])
def test_rejects_invalid_model_config(overrides):
    with pytest.raises(SystemExit):
        poisson.parse_args(overrides)
