import json
from types import MethodType

import pytest
import torch

from experiments.common.config import default_config_path, load_config_dict, write_config
from experiments.operators import darcy_fno, supervised
from experiments.operators.darcy_fno import DarcyFNO, parse_args, refinement_step, run


def test_darcy_architecture_defaults():
    args = parse_args({"arch": "fno", "normalize": None})
    assert args.arch == "fno" and not args.normalize
    assert isinstance(darcy_fno.build_model(args), DarcyFNO)
    args = parse_args({"arch": "dseno", "normalize": None})
    assert args.normalize
    model = darcy_fno.build_model(args)
    assert sum(p.numel() for p in model.parameters()) == 505_121
    assert [block.spatial[0].dilation[0] for block in model.blocks] == [1, 3, 5, 9, 13, 19]
    assert model(torch.zeros(1, 85, 85)).shape == (1, 85, 85)
    assert not parse_args({"arch": "dseno", "normalize": False}).normalize
    assert parse_args({"arch": "fno", "normalize": True}).normalize


@pytest.mark.parametrize("overrides", [
    {"arch": "unknown"}, {"arch": "dseno", "dseno_width": 0},
    {"arch": "dseno", "dseno_dilations": []}, {"arch": "dseno", "dseno_dilations": [1, 0]},
    {"arch": "dseno", "normalize": True, "n_train": 1, "optimizer": "adamw", "batch_size": 1},
])
def test_invalid_architecture_settings(overrides):
    with pytest.raises(SystemExit):
        parse_args(overrides)


def test_normalization_uses_train_statistics_and_decodes_before_loss():
    x = torch.tensor([[[1., 3.]], [[1., 5.]], [[1., 7.]]], dtype=torch.float64)
    y = torch.tensor([[[0., 2.]], [[0., 8.]], [[0., 5.]]], dtype=torch.float64)
    model = darcy_fno.NormalizedDarcy(torch.nn.Identity(), (x, y))
    held_out = torch.tensor([[[1., 9.]]], dtype=x.dtype, requires_grad=True)
    prediction = model(held_out)
    expected_scale = (3 + 1e-5) / (2 + 1e-5)
    torch.testing.assert_close(prediction, x.new_tensor([[[0., 5 + 4 * expected_scale]]]))
    prediction.sum().backward()
    torch.testing.assert_close(held_out.grad, x.new_tensor([[[1., expected_scale]]]))


@pytest.mark.parametrize("cuda,mps,dtype,expected", [
    (True, True, torch.float32, "cuda"),
    (True, True, torch.float64, "cuda"),
    (False, True, torch.float32, "mps"),
    (False, True, torch.float64, "cpu"),
    (False, False, torch.float32, "cpu"),
])
def test_auto_device(monkeypatch, cuda, mps, dtype, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert darcy_fno.resolve_device("auto", dtype).type == expected


def test_explicit_mps_float64_falls_back(capsys):
    assert darcy_fno.resolve_device("mps", torch.float64).type == "cpu"
    assert "does not support float64" in capsys.readouterr().out
    assert darcy_fno.resolve_device("mps", torch.float32).type == "mps"
    assert parse_args({"device": "mps"}).device == "mps"


@pytest.mark.parametrize("loss", ["mse", "relative_l2"])
@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_refinement_microbatches_match_full_objective(loss, batch_size):
    torch.manual_seed(0)
    model = DarcyFNO(2, 2, 1).double()
    x, y = torch.randn(3, 5, 7, dtype=torch.float64), torch.randn(3, 5, 7, dtype=torch.float64)
    pred = model(x)
    smoothing = 0.15
    if loss == "mse":
        expected = (pred - y).square().mean()
    else:
        error = (pred - y).flatten(1).norm(dim=1) / y.flatten(1).norm(dim=1)
        expected = (torch.sqrt(error.square() + smoothing**2) - smoothing).mean()
    grads = torch.autograd.grad(expected, tuple(model.parameters()))
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    if loss == "mse":
        # Keep the original four-argument API covered.
        actual, evaluations = refinement_step(opt, model, (x, y), batch_size)
    else:
        actual, evaluations = refinement_step(opt, model, (x, y), batch_size, loss, smoothing)
    assert evaluations == 1
    torch.testing.assert_close(actual, expected)
    for parameter, grad in zip(model.parameters(), grads):
        assert not parameter.is_complex()
        torch.testing.assert_close(parameter.grad, grad)


@pytest.mark.parametrize("arch", ["fno", "dseno"])
@pytest.mark.parametrize("loss", ["mse", "relative_l2"])
@pytest.mark.parametrize("optimizer", ["gnome", "soap", "adamw", "soap+ssbroyden"])
def test_darcy_smoke(tmp_path, monkeypatch, capsys, arch, optimizer, loss):
    scipy = pytest.importorskip("scipy.io")
    if optimizer == "soap+ssbroyden":
        pytest.importorskip("scimba_torch.optimizers.ssbroyden")
    gen = torch.Generator().manual_seed(1)
    for name in ("train", "test"):
        coeff = torch.rand(4, 9, 9, generator=gen)
        scipy.savemat(tmp_path / f"{name}.mat", {"coeff": coeff.numpy(), "sol": (0.1 * coeff).numpy()})
    config = load_config_dict(default_config_path(darcy_fno.__file__))
    config.update(train_mat=tmp_path / "train.mat", test_mat=tmp_path / "test.mat",
                  runs_dir=str(tmp_path / "runs"), optimizer=optimizer, device="cpu",
                  arch=arch, normalize=None, width=2, layers=1, stride=2, steps=2, batch_size=2,
                  dseno_width=2, dseno_dilations=[1, 3],
                  n_train=4, n_test=3, log_every=1, loss=loss, relative_l2_smoothing=0.025)
    if arch == "fno":
        config["modes"] = 2
    config["optimizers"]["gnome"]["aux_size"] = 1
    config["optimizers"]["soap+ssbroyden"]["soap_steps"] = 1
    config["optimizers"][optimizer]["lr"] = 0.002
    path = write_config(tmp_path / "config.py", config)
    args = parse_args(["--config", str(path)])
    assert args.lr == 0.002
    assert args.loss == loss
    assert args.relative_l2_smoothing == 0.025
    selected_losses = []
    original_loss = darcy_fno.training_loss

    def record_loss(pred, target, loss="mse", relative_l2_smoothing=1e-4):
        if torch.is_grad_enabled():
            selected_losses.append((loss, relative_l2_smoothing))
        return original_loss(pred, target, loss, relative_l2_smoothing)

    monkeypatch.setattr(supervised, "training_loss", record_loss)
    gnome_settings = []
    closure_calls = []
    original_gnome = supervised.Gnome
    model_type = darcy_fno.NormalizedDarcy if args.normalize else DarcyFNO
    original_forward = model_type.forward
    last_prediction = []

    def record_forward(model, coeff):
        pred = original_forward(model, coeff)
        last_prediction[:] = [pred]
        return pred

    def record_gnome(params, **kwargs):
        gnome_settings.append(kwargs)
        opt = original_gnome(params, **kwargs)
        original_step = opt.step
        scale = 5.0 if loss == "mse" else 1.0
        train_target = darcy_fno.load_split(args.train_mat, 4, 2, torch.float32)[1]

        def checked(closure):
            def invoke():
                pred, target = closure()
                torch.testing.assert_close(pred, last_prediction[0] / scale)
                for field in target * scale:
                    assert any(torch.allclose(field, candidate) for candidate in train_target)
                closure_calls.append(len(target))
                return pred, target
            return invoke

        def step(_opt, main_closure, aux_closure):
            return original_step(checked(main_closure), checked(aux_closure))

        opt.step = MethodType(step, opt)
        return opt

    if optimizer == "gnome":
        monkeypatch.setattr(model_type, "forward", record_forward)
        monkeypatch.setattr(supervised, "Gnome", record_gnome)
    with open(run(args)) as stream:
        records = [json.loads(line) for line in stream]
    assert records[0]["hyperparameters"]["grid"] == [5, 5]
    assert records[0]["hyperparameters"]["arch"] == arch
    assert records[0]["hyperparameters"]["normalize"] == (arch == "dseno")
    assert records[0]["hyperparameters"]["loss"] == loss
    assert records[0]["hyperparameters"]["relative_l2_smoothing"] == 0.025
    train_events = [r for r in records if r["type"] == "train"]
    assert [r["step"] for r in train_events] == [0, 1, 2]
    assert capsys.readouterr().out.count("train_loss=") == 3
    for event in train_events:
        metrics = event["metrics"]
        assert all(torch.isfinite(torch.tensor(metrics[key])) for key in ("loss", "rel_l2", "mse"))
        if loss == "mse":
            assert metrics["loss"] == pytest.approx(metrics["mse"])
        else:
            assert metrics["loss"] < metrics["rel_l2"]
    if optimizer == "gnome":
        assert len(gnome_settings) == 1
        assert gnome_settings[0]["loss"] == loss
        assert gnome_settings[0]["relative_l2_smoothing"] == 0.025
        assert closure_calls == [2, 1, 2, 1]
    else:
        assert selected_losses
        assert all(selected == (loss, 0.025) for selected in selected_losses)
    assert records[-1]["completed"]
    final = records[-2]
    assert final["type"] == "val" and final["step"] == 2
    assert torch.isfinite(torch.tensor(final["metrics"]["rel_l2"]))
    if optimizer == "soap+ssbroyden":
        assert final["metrics"]["refinement_closure_evals"] >= 1
        assert train_events[-1]["metrics"]["training_phase"] == "ssbroyden"


@pytest.mark.parametrize("loss", ["mse", "relative_l2"])
def test_train_metrics_weight_uneven_batches(loss):
    pred = torch.tensor([[[1.0]], [[3.0]], [[9.0]]], dtype=torch.float64)
    target = torch.ones_like(pred)
    metrics = darcy_fno.evaluate(torch.nn.Identity(), (pred, target), 2,
                                 loss=loss, relative_l2_smoothing=0.5)
    expected = darcy_fno.training_loss(pred, target, loss, relative_l2_smoothing=0.5)
    assert metrics["loss"] == pytest.approx(expected.item())
    assert metrics["rel_l2"] == pytest.approx(10 / 3)
    assert metrics["mse"] == pytest.approx(68 / 3)


@pytest.mark.parametrize("optimizer", ["gnome", "soap", "adamw", "soap+ssbroyden"])
def test_loss_defaults_shared_across_optimizers(optimizer):
    config = load_config_dict(default_config_path(darcy_fno.__file__))
    args = parse_args({"optimizer": optimizer})
    assert args.loss == config["loss"]
    assert args.relative_l2_smoothing == config["relative_l2_smoothing"]


@pytest.mark.parametrize("loss", ["rel_l2", "mae", "MSE", "", None])
def test_invalid_loss_choice(loss, capsys):
    with pytest.raises(SystemExit):
        parse_args({"loss": loss})
    assert "loss" in capsys.readouterr().err


@pytest.mark.parametrize("smoothing", [0, -1e-4, float("nan"), float("inf"), "1e-4", None])
def test_invalid_relative_l2_smoothing(smoothing, capsys):
    with pytest.raises(SystemExit):
        parse_args({"relative_l2_smoothing": smoothing})
    assert "relative_l2_smoothing" in capsys.readouterr().err


def test_relative_l2_rejects_zero_norm_target():
    pred, target = torch.ones(2, 3, 4), torch.ones(2, 3, 4)
    target[1].zero_()
    with pytest.raises(ValueError):
        darcy_fno.training_loss(pred, target, "relative_l2")


@pytest.mark.parametrize("loss", ["mse", "relative_l2"])
def test_evaluation_always_unsmoothed(loss):
    pred = torch.tensor([[[2.0, 4.0]], [[6.0, 8.0]]], dtype=torch.float64)
    target = pred / 2
    metrics = darcy_fno.evaluate(torch.nn.Identity(), (pred, target), 1)
    assert metrics["rel_l2"] == pytest.approx(1.0)
    assert metrics["mse"] == pytest.approx((pred - target).square().mean().item())
    selected = darcy_fno.training_loss(pred, target, loss, relative_l2_smoothing=0.5)
    expected = (pred - target).square().mean() if loss == "mse" else pred.new_tensor(5**0.5 / 2 - 0.5)
    torch.testing.assert_close(selected, expected)
