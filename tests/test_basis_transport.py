from copy import deepcopy

import pytest
import torch
from torch import nn

from gnome import Gnome


def orthogonal(size):
    return torch.linalg.qr(torch.randn(size, size, dtype=torch.float64))[0]


@pytest.mark.parametrize("shape,merge_dims,max_dim,data_format", [
    ((2, 3), False, 10, "channels_first"),
    ((3,), False, 10, "channels_first"),
    ((2, 5, 3), False, 3, "channels_first"),  # Middle mode is unpreconditioned.
    ((2, 2, 2, 2), ((0, 2), (1, 3)), 10, "channels_first"),
    ((2, 2, 2, 2), True, 4, "channels_last"),
])
def test_transport_matches_full_diagonal_covariance(shape, merge_dims, max_dim, data_format):
    torch.manual_seed(4)
    p = nn.Parameter(torch.zeros(shape, dtype=torch.float64))
    opt = Gnome([p], merge_dims=merge_dims, data_format=data_format)
    variance = torch.rand_like(p)
    momentum = torch.randn_like(p)
    view, metadata = opt._reshape_for_preconditioner(variance, max_dim, merge_dims)
    mean_view, _ = opt._reshape_for_preconditioner(momentum, max_dim, merge_dims)
    old_q, factors = [], []
    for size in view.shape:
        if size > max_dim:
            old_q.append([])
            factors.append([])
        else:
            old_q.append(orthogonal(size))
            matrix = torch.randn(size, size, dtype=torch.float64)
            factors.append(matrix @ matrix.T + torch.eye(size, dtype=torch.float64))
    state = dict(Q=old_q, GG=factors, grad_m=momentum.clone(), gnd_m=variance.clone())
    opt._qr_refresh_eigenbasis(state, max_dim, merge_dims)

    # Build the full coordinate transform as an independent covariance oracle.
    overlaps = [
        new.T @ old if len(old) else torch.eye(size, dtype=torch.float64)
        for old, new, size in zip(old_q, state["Q"], view.shape)
    ]
    transform = overlaps[0]
    for overlap in overlaps[1:]:
        transform = torch.kron(transform.contiguous(), overlap.contiguous())
    covariance = transform @ torch.diag(view.flatten()) @ transform.T
    expected_v = opt._restore_merged_dims(covariance.diag().reshape(view.shape), metadata)
    expected_m = opt._restore_merged_dims((transform @ mean_view.flatten()).reshape(view.shape), metadata)
    torch.testing.assert_close(state["gnd_m"], expected_v)
    torch.testing.assert_close(state["grad_m"], expected_m)
    torch.testing.assert_close(state["gnd_m"].sum(), variance.sum())
    assert (state["gnd_m"] >= 0).all()


def test_signed_permutation_is_exact_without_double_permuting():
    p = nn.Parameter(torch.zeros(2, 3, dtype=torch.float64))
    opt = Gnome([p])
    old_l = torch.tensor([[0., -1.], [1., 0.]], dtype=torch.float64)
    old_r = torch.eye(3, dtype=torch.float64)[:, [2, 0, 1]]
    variance = torch.arange(1., 7., dtype=torch.float64).reshape(2, 3)
    state = dict(Q=[old_l, old_r], GG=[torch.diag(torch.tensor([3., 1.], dtype=torch.float64)),
                                     torch.diag(torch.tensor([2., 5., 1.], dtype=torch.float64))],
                 gnd_m=variance.clone(), grad_m=variance.clone())
    opt._qr_refresh_eigenbasis(state, 10, False)
    a = state["Q"][0].T @ old_l
    b = old_r.T @ state["Q"][1]
    torch.testing.assert_close(state["gnd_m"], a.square() @ variance @ b.square(), rtol=0, atol=0)
    torch.testing.assert_close(state["grad_m"], a @ variance @ b, rtol=0, atol=0)
    assert not torch.equal(state["gnd_m"], variance)


def test_emas_are_unchanged_between_refreshes():
    p = nn.Parameter(torch.ones(2, 3, dtype=torch.float64))
    opt = Gnome([p], precondition_frequency=3)
    g = torch.randn_like(p)
    with torch.no_grad():
        opt._param_step(p, g, g, opt.param_groups[0])
    state = opt.state[p]
    state["step"] = 1
    state["grad_m"] = torch.randn_like(p)
    state["gnd_m"] = torch.rand_like(p)
    before = deepcopy(state)
    opt._update_preconditioner(g, state, 10000, False, False)
    torch.testing.assert_close(state["grad_m"], before["grad_m"], rtol=0, atol=0)
    torch.testing.assert_close(state["gnd_m"], before["gnd_m"], rtol=0, atol=0)


def test_next_surrogate_accumulates_in_transported_basis():
    torch.manual_seed(12)
    p = nn.Parameter(torch.ones(2, 3, dtype=torch.float64))
    opt = Gnome([p], betas=(0.8, 0.7), precondition_frequency=2)
    with torch.no_grad():
        opt._param_step(p, torch.randn_like(p), torch.randn_like(p), opt.param_groups[0])
        for step in range(1, 5):
            state = opt.state[p]
            old_q = [q.clone() for q in state["Q"]]
            surrogate = torch.randn_like(p)
            rotated = old_q[0].T @ surrogate @ old_q[1]
            expected = 0.7 * state["gnd_m"] + 0.3 * rotated.square()
            opt._param_step(p, torch.randn_like(p), surrogate, opt.param_groups[0])
            if step % 2 == 0:
                a = state["Q"][0].T @ old_q[0]
                b = old_q[1].T @ state["Q"][1]
                expected = a.square() @ expected @ b.square()
            torch.testing.assert_close(state["gnd_m"], expected)


@pytest.mark.parametrize("merge_dims", [False, True, ((0,), (1,))])
def test_soap_policy_matches_previous_permutation_and_momentum_projection(merge_dims):
    torch.manual_seed(9)
    p = nn.Parameter(torch.ones(2, 3, dtype=torch.float64))
    opt = Gnome([p], basis_transport="soap", merge_dims=merge_dims,
                max_precond_dim=4, precondition_frequency=2, precondition_1d=True)
    state = dict(step=0, grad_m=torch.zeros_like(p), gnd_m=torch.zeros_like(p))
    opt._init_preconditioner(p, state, 2, 0.9, 4, True, merge_dims)
    for step in range(5):
        state["step"] = step
        state["grad_m"] = torch.randn_like(p)
        state["gnd_m"] = torch.rand_like(p)
        old = deepcopy(state)
        expected_mean = (opt._project_back(old["grad_m"], old, merge_dims, 4)
                         if old["Q"] is not None else old["grad_m"])
        opt._update_preconditioner(torch.randn_like(p), state, 4, merge_dims, True, "soap")
        expected_variance = old["gnd_m"]
        if step > 0:
            expected_mean = opt._project(expected_mean, state, merge_dims, 4)
            if step % 2 == 0:
                view, metadata = opt._reshape_for_preconditioner(expected_variance, 4, merge_dims)
                for axis, (factor, q) in enumerate(zip(state["GG"], old["Q"])):
                    if len(q):
                        order = torch.argsort(torch.diag(q.T @ factor @ q), descending=True)
                        view = view.index_select(axis, order)
                expected_variance = opt._restore_merged_dims(view, metadata)
        torch.testing.assert_close(state["grad_m"], expected_mean, rtol=0, atol=0)
        torch.testing.assert_close(state["gnd_m"], expected_variance, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["overlap", "soap"])
def test_transport_mode_checkpoint_and_legacy_fallback(mode):
    p = nn.Parameter(torch.ones(2, 3, dtype=torch.float64))
    opt = Gnome([p], basis_transport=mode)
    saved = deepcopy(opt.state_dict())
    restored = Gnome([p], basis_transport="soap" if mode == "overlap" else "overlap")
    restored.load_state_dict(saved)
    assert restored.param_groups[0]["basis_transport"] == mode
    saved["param_groups"][0].pop("basis_transport")
    restored.load_state_dict(saved)
    assert restored.param_groups[0]["basis_transport"] == restored.defaults["basis_transport"]


def test_invalid_transport_mode_rejected():
    with pytest.raises(ValueError, match="basis_transport"):
        Gnome([nn.Parameter(torch.ones(2))], basis_transport="typo")


@pytest.mark.parametrize("experiment", ["reaction", "convection", "allen_cahn"])
@pytest.mark.parametrize("mode", ["overlap", "soap"])
def test_pinn_config_forwards_transport_mode(experiment, mode):
    import importlib
    module = importlib.import_module(f"experiments.pinns.{experiment}_pinn")
    args = module.parse_args({"optimizers": {"gnome": {"basis_transport": mode}}})
    p = nn.Parameter(torch.ones(2, 3, dtype=torch.float64))
    opt, config, _ = module.build_optimizer(
        "gnome", [p], lr=0.001, weight_decay=0, warmup=0,
        total_steps=3, cosine_decay=1, basis_transport=args.basis_transport,
    )
    assert config["basis_transport"] == mode
    assert opt.param_groups[0]["basis_transport"] == mode
    with pytest.raises(SystemExit):
        module.parse_args({"optimizers": {"gnome": {"basis_transport": "typo"}}})
