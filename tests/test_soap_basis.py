from copy import deepcopy
import importlib

import pytest
import torch

from gnome import Gnome


@torch.no_grad()
def test_changing_betas_corrects_moments_and_refreshes_shampoo_decay():
    p = torch.zeros(1, 1, dtype=torch.float64)
    opt = Gnome([p], lr=1., weight_decay=0., trust_radius=None, coordinate_clip=False,
                use_soap_basis=False, eps=1e-12)
    group, = opt.param_groups
    g = torch.full_like(p, 2.)
    surrogate = torch.full_like(p, 3.)
    factor = 0.
    for step, (b1, b2, shampoo) in enumerate([(0.9, 0.99, 0.99), (0.9, 0.99, 0.99),
                                              (0.925, 0.97, 0.97), (0.95, 0.95, 0.95)]):
        group.update(betas=(b1, b2), shampoo_beta=shampoo)
        opt._param_step(p, g, surrogate, group)
        factor = shampoo * factor + (1 - shampoo) * 9
        for gg in opt.state[p]["GG"]:
            assert gg.item() == pytest.approx(factor)
        # Constant inputs should give the same corrected direction on every update.
        assert p.item() == pytest.approx(-step * 2 / (9 + 1e-12))


@pytest.mark.parametrize("option", [None, False, True])
def test_basis_factors_and_curvature_use_their_respective_gradients(option):
    parameter = torch.nn.Parameter(torch.ones(2, 3, dtype=torch.float64))
    kwargs = {} if option is None else {"use_soap_basis": option}
    opt = Gnome([parameter], lr=0, shampoo_beta=0.6, betas=(0, 0),
                precondition_frequency=1, **kwargs)
    group = opt.param_groups[0]
    left, right = torch.zeros(2, 2, dtype=torch.float64), torch.zeros(3, 3, dtype=torch.float64)
    for step in range(3):
        g = torch.tensor([[1., 2., 0.], [3., -1., 4.]], dtype=torch.float64) + step
        surrogate = torch.tensor([[2., -3., 1.], [0., 4., 2.]], dtype=torch.float64) - step
        if step:
            q_left, q_right = [q.clone() for q in opt.state[parameter]["Q"]]
            expected_curvature = (q_left.T @ surrogate @ q_right).square()
        with torch.no_grad():
            opt._param_step(parameter, g, surrogate, group)
        basis = g if option else surrogate
        left = 0.6 * left + 0.4 * (basis @ basis.T)
        right = 0.6 * right + 0.4 * (basis.T @ basis)
        state = opt.state[parameter]
        torch.testing.assert_close(state["GG"][0], left)
        torch.testing.assert_close(state["GG"][1], right)
        if step:
            a = state["Q"][0].T @ q_left
            b = q_right.T @ state["Q"][1]
            expected_curvature = a.square() @ expected_curvature @ b.square()
            torch.testing.assert_close(state["gnd_m"], expected_curvature)
        else:
            for factor, q in zip((left, right), state["Q"]):
                rotated = q.T @ factor @ q
                torch.testing.assert_close(rotated, torch.diag(rotated.diag()))


def test_soap_basis_uses_accumulated_clipped_main_gradient():
    parameter = torch.nn.Parameter(torch.tensor([[1., 2.], [-1., 3.]], dtype=torch.float64))
    x = torch.tensor([[1., 0.], [2., -1.], [0., 3.]], dtype=torch.float64)
    target = torch.ones(3, 2, dtype=torch.float64)
    g, = torch.autograd.grad(((x @ parameter.T - target).square()).sum() / len(x), parameter)
    g = g * (0.2 / (g.norm() + 1e-6))
    opt = Gnome([parameter], use_soap_basis=True, shampoo_beta=0, max_grad_norm=0.2)
    closures = [lambda: (x[:1] @ parameter.T, target[:1]),
                lambda: (x[1:] @ parameter.T, target[1:])]
    opt.step(closures, lambda: (x[:1] @ parameter.T, target[:1]))
    left, right = opt.state[parameter]["GG"]
    torch.testing.assert_close(left, g @ g.T)
    torch.testing.assert_close(right, g.T @ g)


def test_group_override_checkpoint_and_legacy_default():
    parameters = [torch.nn.Parameter(torch.ones(2, 2)) for _ in range(2)]
    opt = Gnome([{"params": [parameters[0]]},
                 {"params": [parameters[1]], "use_soap_basis": False}], use_soap_basis=True)
    assert [g["use_soap_basis"] for g in opt.param_groups] == [True, False]
    checkpoint = deepcopy(opt.state_dict())
    restored = Gnome([{"params": [p]} for p in parameters])
    restored.load_state_dict(checkpoint)
    assert [g["use_soap_basis"] for g in restored.param_groups] == [True, False]
    for group in checkpoint["param_groups"]:
        del group["use_soap_basis"]
    restored.load_state_dict(checkpoint)
    assert all(group["use_soap_basis"] is False for group in restored.param_groups)


def test_rejects_non_boolean_basis_option():
    with pytest.raises(ValueError, match="use_soap_basis"):
        Gnome([torch.nn.Parameter(torch.ones(2, 2))], use_soap_basis="False")


def test_loads_checkpoint_with_original_spelling():
    p = torch.nn.Parameter(torch.ones(2, 2))
    opt = Gnome([p], use_soap_basis=True)
    checkpoint = deepcopy(opt.state_dict())
    group = checkpoint["param_groups"][0]
    group["use_soap_basi"] = group.pop("use_soap_basis")
    restored = Gnome([p])
    restored.load_state_dict(checkpoint)
    assert restored.param_groups[0]["use_soap_basis"] is True
    assert "use_soap_basi" not in restored.state_dict()["param_groups"][0]


@pytest.mark.parametrize("key", [
    "resnets.cifar100", "resnets.cub200", "tabular.covertype", "tabular.otto",
    "transformers.wikitext_gpt", "transformers.modded_nanogpt",
])
@pytest.mark.parametrize("optimizer", ["gnome_fisher", "gnome_hutchinson"])
@pytest.mark.parametrize("enabled", [False, True])
def test_cce_configs_forward_basis_option(key, optimizer, enabled):
    module = importlib.import_module("experiments." + key)
    assert module.parse_args({}).use_soap_basis is (key == "transformers.modded_nanogpt")
    args = module.parse_args({"optimizer": optimizer, "use_soap_basis": enabled})
    model = torch.nn.Linear(3, 2)
    if key.startswith("resnets."):
        opt, metadata = module.build_optimizer(
            args.optimizer, model.parameters(), args.lr, args.weight_decay,
            use_soap_basis=args.use_soap_basis)
        assert metadata["use_soap_basis"] is enabled
    elif key.startswith("tabular."):
        opt, = module.build_optimizers(model, args)
    elif key.endswith("wikitext_gpt"):
        opt, metadata = module.build_optimizer_and_config(
            args.optimizer, model.parameters(), args.lr, args.weight_decay,
            use_soap_basis=args.use_soap_basis)
        assert metadata["use_soap_basis"] is enabled
    else:
        opt, = module.build_optimizers(model, args, torch.device("cpu"))
    assert opt.param_groups[0]["use_soap_basis"] is enabled
    assert opt._loss_mode == ("cce" if optimizer == "gnome_fisher" else "cce_hutchinson")
    with pytest.raises(SystemExit):
        module.parse_args({"use_soap_basis": "True"})


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("loss", ["cce", "cce_hutchinson"])
def test_vit_config_forwards_basis_option(enabled, loss):
    from experiments.transformers import cub200_vit

    config = cub200_vit.load_config()
    assert config["optimizers"]["gnome"]["use_soap_basis"] is True
    config["optimizer"] = "gnome"
    config["optimizers"]["gnome"].update(use_soap_basis=enabled, loss=loss)
    cub200_vit.validate_config(config)
    opt, = cub200_vit.build_optimizers(torch.nn.Linear(3, 2), config)
    assert opt.param_groups[0]["use_soap_basis"] is enabled
    assert opt._loss_mode == loss
    config["optimizers"]["gnome"]["use_soap_basis"] = "True"
    with pytest.raises(ValueError, match="use_soap_basis"):
        cub200_vit.validate_config(config)
