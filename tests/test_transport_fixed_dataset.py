import importlib
import json
from pathlib import Path

import pytest
import torch

from experiments.common.config import default_config_path, load_config_dict, write_config
from experiments.common.sampling import sample_aux_from_batch


@pytest.fixture(autouse=True)
def torch_settings():
    dtype, threads = torch.get_default_dtype(), torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_default_dtype(dtype)
    torch.set_num_threads(threads)


@pytest.mark.parametrize("name", ["reaction", "convection"])
@pytest.mark.parametrize("embed", ["none", "periodic"])
@pytest.mark.parametrize("optimizer,fixed,legacy", [
    *[(opt, fixed, False) for opt in ("gnome", "soap", "adamw", "engdw") for fixed in (False, True)],
    ("engdw", False, True),
])
def test_fixed_sampling_across_optimizers(tmp_path, monkeypatch, name, embed, optimizer, fixed, legacy):
    module = importlib.import_module(f"experiments.pinns.{name}_pinn")
    monkeypatch.setattr(module, "pick_device", lambda: torch.device("cpu"))
    reference_name = f"{name}_reference"
    reference = getattr(module, reference_name)
    monkeypatch.setattr(module, reference_name, lambda value: reference(value, nt=4, nx=5))
    training, validation = [], []
    residuals, terms, step = module.stacked_residuals, module.term_losses, module.ENGDW.step

    def capture_residuals(model, batch, *args):
        training.append(tuple(t.clone() for t in batch))
        return residuals(model, batch, *args)

    def capture_step(self, batch):
        training.append(tuple(t.clone() for t in batch))
        return step(self, batch)

    def capture_terms(model, batch, *args):
        validation.append(tuple(t.clone() for t in batch))
        return terms(model, batch, *args)

    monkeypatch.setattr(module, "stacked_residuals", capture_residuals)
    monkeypatch.setattr(module.ENGDW, "step", capture_step)
    monkeypatch.setattr(module, "term_losses", capture_terms)
    config = load_config_dict(default_config_path(module.__file__))
    config.update(optimizer=optimizer, embedding=embed, arch="mlp", hidden=3, depth=3, steps=3,
                  n_pde=5, n_ic=3, n_bc=2, fixed_dataset=fixed, float64=True,
                  log_every=1, diagnostics_every=0, quiet=True, runs_dir=str(tmp_path / "runs"))
    config["optimizers"]["engdw"].update(engdw_fixed=legacy, engdw_damping=0.01,
                                           engdw_line_search=False, engdw_chunk=2)
    config["optimizers"][optimizer]["lr"] = 1e-3
    config["optimizers"]["gnome"]["aux_frac"] = 0.5
    path = write_config(tmp_path / "fixed.py", config)
    args = module.parse_args(["--config", str(path)])
    records = [json.loads(line) for line in Path(module.train(args)).read_text().splitlines()]
    effective_fixed = fixed or legacy
    main = training[::2] if optimizer == "gnome" else training
    assert len(main) == len(validation) == 3
    for batch in main[1:]:
        for original, current in zip(main[0], batch):
            assert torch.equal(original, current) == effective_fixed
    for batch in validation:
        assert not any(torch.equal(batch[0], b[0]) for b in main)
    assert not torch.equal(validation[0][0], validation[1][0])
    if optimizer == "gnome":
        for batch, aux in zip(main, training[1::2]):
            if effective_fixed:
                pairs, subset_pairs = torch.cat(batch[:2], 1), torch.cat(aux[:2], 1)
                assert (subset_pairs[:, None] == pairs[None]).all(-1).any(-1).all()
                for points, subset in zip(batch, aux):
                    assert torch.isin(subset, points).all()
                    assert len(subset.unique()) == len(subset)
            else:
                assert not torch.isin(aux[0], batch[0]).all()
    meta = records[0]["hyperparameters"]
    assert meta["fixed_dataset"] == effective_fixed
    assert meta["sampling"] == ("fixed" if effective_fixed else "resample_each_step")
    assert meta["aux_sampling"] == (
        ("subsample_fixed_main_each_step" if effective_fixed else "resample_each_step")
        if optimizer == "gnome" else None
    )
    assert records[-1]["completed"]


def test_auxiliary_sampling_varies_and_preserves_pairs():
    torch.manual_seed(2)
    t = torch.arange(30).reshape(-1, 1)
    batch = (t, -t, t + 100, t + 200)
    first, second = [sample_aux_from_batch(batch, 10, 5, 5) for _ in range(2)]
    torch.testing.assert_close(first[1], -first[0])
    assert not torch.equal(first[0], second[0])
    with pytest.raises(ValueError):
        sample_aux_from_batch(batch, 31, 5, 5)


@pytest.mark.parametrize("name", ["reaction", "convection"])
@pytest.mark.parametrize("overrides", [
    {"fixed_dataset": "True"}, {"fixed_dataset": 1}, {"aux_frac": 0},
    {"aux_frac": 1.1}, {"n_pde": 0},
])
def test_invalid_fixed_configuration(name, overrides):
    module = importlib.import_module(f"experiments.pinns.{name}_pinn")
    with pytest.raises(SystemExit):
        module.parse_args({"optimizer": "gnome", "fixed_dataset": True, **overrides})


@pytest.mark.parametrize("name", ["reaction", "convection"])
@pytest.mark.parametrize("optimizer", ["gnome", "soap", "adamw", "engdw",
                                       "soap+ssbroyden"])
@pytest.mark.parametrize("fix_after,fixed", [(0, False), (1, False), (2, False),
                                           (4, False), (2, True)])
def test_delayed_freezing(tmp_path, monkeypatch, name, optimizer, fix_after, fixed):
    if "+ssbroyden" in optimizer:
        pytest.importorskip("scimba_torch")
    module = importlib.import_module(f"experiments.pinns.{name}_pinn")
    monkeypatch.setattr(module, "pick_device", lambda: torch.device("cpu"))
    reference = getattr(module, f"{name}_reference")
    monkeypatch.setattr(module, f"{name}_reference", lambda c: reference(c, nt=4, nx=5))
    main, auxiliary, validation = {}, {}, []
    active_step = [0]
    residuals, terms = module.stacked_residuals, module.term_losses
    engdw_step, log_train = module.ENGDW.step, module.RunLogger.log_train

    def capture_main(batch):
        saved = tuple(t.detach().clone() for t in batch)
        if active_step[0] in main:
            # Every closure call within a line search uses the same points.
            for expected, current in zip(main[active_step[0]], saved):
                torch.testing.assert_close(expected, current)
        else:
            main[active_step[0]] = saved

    def capture_residuals(model, batch, *args):
        if len(batch[0]) == 7:
            capture_main(batch)
        else:
            auxiliary[active_step[0]] = tuple(t.detach().clone() for t in batch)
        return residuals(model, batch, *args)

    def capture_engdw_step(opt, batch):
        capture_main(batch)
        return engdw_step(opt, batch)

    def capture_terms(model, batch, *args):
        validation.append(tuple(t.detach().clone() for t in batch))
        return terms(model, batch, *args)

    def advance_step(logger, step, **metrics):
        log_train(logger, step, **metrics)
        active_step[0] = step + 1

    monkeypatch.setattr(module, "stacked_residuals", capture_residuals)
    monkeypatch.setattr(module.ENGDW, "step", capture_engdw_step)
    monkeypatch.setattr(module, "term_losses", capture_terms)
    monkeypatch.setattr(module.RunLogger, "log_train", advance_step)
    args = module.parse_args(dict(
        optimizer=optimizer, fix_after=fix_after, fixed_dataset=fixed,
        engdw_fixed=False, steps=5, soap_steps=3,
        arch="mlp", hidden=3, depth=3, n_pde=7, n_ic=4, n_bc=3,
        aux_frac=0.5, lr=1e-3, warmup_steps=0, cosine_decay=1.0,
        engdw_line_search=False, engdw_chunk=2, engdw_damping=0.01,
        float64=True, log_every=1, diagnostics_every=0, quiet=True,
        runs_dir=str(tmp_path),
    ))
    rows = [json.loads(line) for line in Path(module.train(args)).read_text().splitlines()]
    fixed_from = 0 if fixed else min(fix_after, 3) if "+ssbroyden" in optimizer else fix_after
    assert len(main) == len(validation) == 5
    for step in range(1, 5):
        for previous, current in zip(main[step - 1], main[step]):
            assert torch.equal(previous, current) == (step > fixed_from)
    for step, aux in auxiliary.items():
        if step >= fixed_from:
            pairs, subset = torch.cat(main[step][:2], 1), torch.cat(aux[:2], 1)
            assert (subset[:, None] == pairs[None]).all(-1).any(-1).all()
            for points, sampled in zip(main[step], aux):
                assert torch.isin(sampled, points).all()
        else:
            assert not torch.isin(aux[0], main[step][0]).all()
    assert all(not torch.equal(a[0], b[0]) for a, b in zip(validation, validation[1:]))
    assert all(not torch.equal(v[0], main[step][0]) for step, v in enumerate(validation))
    meta = rows[0]["hyperparameters"]
    assert meta["fix_after"] == fix_after
    assert meta["fixed_dataset"] == fixed
    assert meta["fixed_from_step"] == fixed_from
    assert meta["sampling"] == ("fixed" if fixed_from == 0 else "resample_then_fixed")
    transitions = [r["step"] for r in rows if r["type"] == "sampling"]
    assert transitions == [fixed_from]
    assert rows[-1]["completed"]


@pytest.mark.parametrize("name", ["reaction", "convection"])
@pytest.mark.parametrize("fix_after", [-1, 4, 5, 1.5, True, "2"])
def test_invalid_fix_after(name, fix_after):
    module = importlib.import_module(f"experiments.pinns.{name}_pinn")
    with pytest.raises(SystemExit):
        module.parse_args(dict(optimizer="adamw", steps=4, fix_after=fix_after))


@pytest.mark.parametrize("name", ["reaction", "convection"])
def test_delayed_freezing_validates_gnome_aux_fraction(name):
    module = importlib.import_module(f"experiments.pinns.{name}_pinn")
    with pytest.raises(SystemExit):
        module.parse_args(dict(optimizer="gnome", steps=4, fixed_dataset=False,
                               fix_after=2, aux_frac=1.1))


@pytest.mark.parametrize("name", ["reaction", "convection"])
def test_legacy_fixed_flag_overrides_delay(name, tmp_path, monkeypatch):
    module = importlib.import_module(f"experiments.pinns.{name}_pinn")
    reference = getattr(module, f"{name}_reference")
    monkeypatch.setattr(module, f"{name}_reference", lambda c: reference(c, nt=4, nx=5))
    args = module.parse_args(dict(optimizer="engdw", steps=3, fix_after=2,
                                 fixed_dataset=False, engdw_fixed=True, float64=True,
                                 hidden=3, depth=3, n_pde=5, n_ic=3, n_bc=2,
                                 log_every=0, quiet=True, runs_dir=str(tmp_path)))
    rows = [json.loads(line) for line in Path(module.train(args)).read_text().splitlines()]
    assert rows[0]["hyperparameters"]["fixed_from_step"] == 0
    assert [r["step"] for r in rows if r["type"] == "sampling"] == [0]
