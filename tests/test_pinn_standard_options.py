"""The same optimizer/embedding/sampling contract across every PINN runner."""
import importlib
import json
import math
from pathlib import Path

import pytest
import torch

from experiments.common.config import ConfigParser, default_config_path, load_config_dict
from experiments.common.pinn_options import OPTIMIZERS, BatchSampler, build_embedding


RUNNERS = sorted(p.stem for p in Path("experiments/pinns").glob("*.py")
                 if not p.name.startswith("generate_") and p.stem != "__init__")


@pytest.fixture(autouse=True)
def torch_settings():
    dtype, threads = torch.get_default_dtype(), torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_default_dtype(dtype)
    torch.set_num_threads(threads)


def small_problem(name, monkeypatch, tmp_path, **changes):
    module = importlib.import_module("experiments.pinns." + name)
    monkeypatch.setattr(module, "pick_device", lambda: torch.device("cpu"))
    fields = ConfigParser(module.__file__).schema["fields"]
    settings = dict(steps=3, hidden=3, depth=3, log_every=0, quiet=True,
                    runs_dir=str(tmp_path), embedding="none", embed_dim=4, embed_scale=0.5,
                    fixed_dataset=False, fix_after=1, float64_after=None,
                    n_pde=4, n_ic=3, n_bc=3, n_bc_per_edge=2, n_int=4,
                    n_eval=5, n_eval_t=3, n_eval_x=5, no_jaxpi_ref=True,
                    dtype="float64", arch="mlp", aux_n_int=2, aux_n_bc=2,
                    warmup_steps=0, cosine_decay=1.0, soap_steps=1,
                    n_data=4)
    settings = {k: v for k, v in settings.items() if k in fields}
    settings.update(changes)

    def reference(*args, **kwargs):
        t = torch.linspace(0, 1, 3, dtype=torch.float64)
        x = torch.linspace(-1, 1, 5, dtype=torch.float64)
        return t, x, torch.cos(math.pi * x).expand(3, 5).clone()

    for attribute in ("allen_cahn_reference", "burgers_reference", "burgers_reference_jaxpi",
                      "load_kdv_reference", "kdv_reference"):
        if hasattr(module, attribute):
            monkeypatch.setattr(module, attribute, reference)
    if hasattr(module, "poisson_reference"):
        original = module.poisson_reference
        monkeypatch.setattr(module, "poisson_reference", lambda: original(5, 5))
    for attribute in ("convection_reference", "reaction_reference", "wave_reference"):
        if hasattr(module, attribute):
            original = getattr(module, attribute)
            monkeypatch.setattr(module, attribute, lambda *a, _ref=original, **kw: _ref(*a, nt=3, nx=5, **kw))
    if name == "navier_stokes_pinn":
        t, x = torch.linspace(0, 1, 3), torch.linspace(1, 8, 5)
        values = torch.sin(t[:, None] + x[None, :])
        ref = dict(t=t, x=x, y=torch.linspace(-2, 2, 5),
                   u=values, v=values.cos(), p=values.sin())
        monkeypatch.setattr(module, "load_reference", lambda: ref)
    if name == "ks_pinn":
        def ks_reference(problem, **_kwargs):
            modes = 8
            t = torch.linspace(0, float(problem.t_end), 3, dtype=torch.float64)
            x = problem.x_min + problem.length * torch.arange(modes, dtype=torch.float64) / modes
            u0 = module.analytic_initial_condition(
                x.reshape(-1, 1), problem.regime,
            ).reshape(-1)
            return module.KSReference(t=t, x=x, u=u0.expand(3, modes).clone())

        monkeypatch.setattr(module, "ks_reference", ks_reference)
    if name == "lid_driven_cavity_pinn":
        grid = torch.linspace(0, 1, 5)
        yy, xx = torch.meshgrid(grid, grid, indexing="ij")
        flow = yy * (1 - xx)
        monkeypatch.setattr(module, "load_cavity_reference", lambda *args, **kwargs: {
            "x": grid, "y": grid, "u": flow, "v": -flow,
        })
    return module, module.parse_args(settings)


@pytest.mark.parametrize("name", RUNNERS)
def test_config_contract(name):
    module = importlib.import_module("experiments.pinns." + name)
    config = load_config_dict(default_config_path(module.__file__))
    parser = ConfigParser(module.__file__)
    assert set(config["optimizers"]) == set(OPTIMIZERS) == {"gnome", "soap", "soap+ssbroyden", "adamw"}
    assert set(parser.schema["fields"]["embedding"][2]) == {"none", "periodic", "fourier"}
    assert {"fix_after", "fixed_dataset", "embed_dim", "embed_scale"} <= config.keys()
    assert config["dtype"] in ("float32", "float64")
    for removed in ("gnome+ssbroyden", "adamw+lbfgs", "woodbury", "engd"):
        with pytest.raises(SystemExit):
            module.parse_args(dict(optimizer=removed))


@pytest.mark.parametrize("name", RUNNERS)
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("embedding", ["none", "periodic", "fourier"])
def test_all_optimizers_and_embeddings(name, optimizer, embedding, monkeypatch, tmp_path):
    if optimizer == "soap+ssbroyden":
        pytest.importorskip("scimba_torch")
    module, args = small_problem(name, monkeypatch, tmp_path,
                                 optimizer=optimizer, embedding=embedding, partition_residuals=True)
    previous = torch.get_default_dtype()
    with open(module.train(args)) as file:
        records = [json.loads(line) for line in file]
    assert torch.get_default_dtype() == previous
    meta = records[0]["hyperparameters"]
    assert meta["embedding"] == embedding
    assert meta["fix_after"] == 1 and meta["fixed_from_step"] == 1
    assert "float64" in meta["dtype"]
    train = [r["metrics"] for r in records if r["type"] == "train"]
    assert len(train) == 3 and all(math.isfinite(m["loss"]) for m in train)
    if optimizer == "soap+ssbroyden":
        assert [m["phase"] for m in train] == ["soap", "ssbroyden", "ssbroyden"]
        assert any(r["type"] == "val" and r["step"] == 1 for r in records)
    assert records[-1]["completed"]
    assert any(r["type"] == "val" and r["step"] == 3 for r in records)
    assert math.isfinite(records[-1].get("final_rel_l2", records[-1].get("final_rel_l2_u", float("nan"))))


def test_nonperiodic_faces_stay_distinguishable():
    for name in ("periodic", "fourier"):
        embedding = build_embedding(name, 2, spatial_dims=(1,), embed_dim=4).double()
        zero = torch.zeros(1, 1, dtype=torch.float64)
        assert not torch.allclose(embedding(zero, zero), embedding(zero, zero + 1))


@pytest.mark.parametrize("fixed,after,soap_steps,freeze", [
    (False, None, None, None), (False, 0, None, 0), (False, 2, None, 2),
    (True, 2, None, 0), (False, None, 2, 2), (False, 3, 2, 2),
    (False, 1, 2, 1), (True, 1, 2, 0), (False, None, 0, 0),
])
def test_complete_batch_freezing(fixed, after, soap_steps, freeze):
    from argparse import Namespace
    args = Namespace(fixed_dataset=fixed, fix_after=after, soap_steps=soap_steps,
                     optimizer="adamw" if soap_steps is None else "soap+ssbroyden")
    draws = []

    def draw():
        batch = ((torch.randn(4, 1), torch.randn(4, 1)), (torch.randn(3, 1),))
        draws.append(batch)
        return batch

    sampler = BatchSampler(args, draw)
    batches = [sampler.batch(step) for step in range(5)]
    for i in range(1, 5):
        assert (batches[i] is batches[i - 1]) == (freeze is not None and i > freeze)
    assert len(draws) == (5 if freeze is None else freeze + 1)
    if freeze is not None:
        sampler.to(torch.device("cpu"), torch.float64)
        promoted = sampler.batch(5)
        assert len(draws) == freeze + 1
        for old_block, new_block in zip(batches[-1], promoted):
            for old, new in zip(old_block, new_block):
                torch.testing.assert_close(new, old.double(), rtol=0, atol=0)


@pytest.mark.parametrize("name", RUNNERS)
def test_pure_ssbroyden(name, monkeypatch, tmp_path):
    pytest.importorskip("scimba_torch")
    module, args = small_problem(name, monkeypatch, tmp_path,
                                 optimizer="soap+ssbroyden", soap_steps=0, fix_after=None)
    with open(module.train(args)) as file:
        records = [json.loads(line) for line in file]
    assert records[0]["hyperparameters"]["fixed_from_step"] == 0
    assert all(r["metrics"]["phase"] == "ssbroyden" for r in records if r["type"] == "train")
    assert records[-1]["completed"]


def test_rng_streams_and_step_metrics(tmp_path, monkeypatch):
    from experiments.common.pinn_training import PinnRun

    batches = []
    original = PinnRun.begin_step

    def capture(self, *args):
        batch = original(self, *args)
        batches.append(tuple(t.clone() for t in batch))
        return batch

    monkeypatch.setattr(PinnRun, "begin_step", capture)

    module, args = small_problem("convection_pinn", monkeypatch, tmp_path,
                                 optimizer="gnome", steps=5, fix_after=None,
                                 n_pde=16, n_ic=8, n_bc=8, hidden=6, warmup_steps=2)

    def run(optimizer, interval):
        batches.clear()
        args.optimizer, args.log_every = optimizer, interval
        records = [json.loads(line) for line in Path(module.train(args)).read_text().splitlines()]
        train = [r for r in records if r["type"] == "train"]
        assert [r["step"] for r in train] == list(range(1, 6))
        assert records[-1]["total_closure_evaluations"] == 5
        assert 0 < records[-1]["training_seconds"] <= records[-1]["wall_time_seconds"]
        for r in records:
            if r["type"] == "val":
                m = r["metrics"]
                assert m["lr"] == train[r["step"] - 1]["metrics"]["lr"]
                assert m["val_loss"] == pytest.approx(m["pde"] + m["ic"] + m["bc"])
        return list(batches), [r["metrics"]["train_loss"] for r in train]

    expected, losses = run("gnome", 1)
    for optimizer in ("gnome", "soap", "adamw"):
        actual, values = run(optimizer, 3)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if optimizer == "gnome":
            assert values == losses
