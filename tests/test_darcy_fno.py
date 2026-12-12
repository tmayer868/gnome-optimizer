import json
from types import MethodType

import pytest
import torch

from experiments.common.config import default_config_path, load_config_dict, write_config
from experiments.operators import darcy_fno
from experiments.operators.darcy_fno import DarcyFNO, parse_args, refinement_step, run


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


@pytest.mark.parametrize("loss", ["mse", "relative_l2"])
@pytest.mark.parametrize("optimizer", ["gnome", "soap", "adamw", "soap+ssbroyden"])
def test_darcy_smoke(tmp_path, monkeypatch, optimizer, loss):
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
                  width=2, modes=2, layers=1, stride=2, steps=2, batch_size=2,
                  n_train=4, n_test=3, loss=loss, relative_l2_smoothing=0.025)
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
        selected_losses.append((loss, relative_l2_smoothing))
        return original_loss(pred, target, loss, relative_l2_smoothing)

    monkeypatch.setattr(darcy_fno, "training_loss", record_loss)
    gnome_settings = []
    closure_calls = []
    original_gnome = darcy_fno.Gnome
    original_forward = DarcyFNO.forward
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
        monkeypatch.setattr(DarcyFNO, "forward", record_forward)
        monkeypatch.setattr(darcy_fno, "Gnome", record_gnome)
    with open(run(args)) as stream:
        records = [json.loads(line) for line in stream]
    assert records[0]["hyperparameters"]["grid"] == [5, 5]
    assert records[0]["hyperparameters"]["loss"] == loss
    assert records[0]["hyperparameters"]["relative_l2_smoothing"] == 0.025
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


@pytest.mark.parametrize("optimizer", ["gnome", "soap", "adamw", "soap+ssbroyden"])
def test_loss_defaults_shared_across_optimizers(optimizer):
    args = parse_args({"optimizer": optimizer})
    assert args.loss == "mse"
    assert args.relative_l2_smoothing == 1e-4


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
