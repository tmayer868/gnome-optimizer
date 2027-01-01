from config_helpers import config_overrides

import ast
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F

from experiments.transformers import fineweb_data, modded_nanogpt as bench
from experiments.transformers.fineweb_data import TokenStream, shard_info
from experiments.transformers.modded_nanogpt_model import GPT


@pytest.fixture(autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def write_shard(path, tokens):
    header = np.zeros(256, dtype="<i4")
    header[:3] = [20240520, 1, len(tokens)]
    with path.open("wb") as f:
        header.tofile(f)
        np.asarray(tokens, dtype="<u2").tofile(f)


def tiny_args(optimizer="adamw", *extra):
    return bench.parse_args(config_overrides(bench, [
        "--preset", "dev", "--synthetic", "--optimizer", optimizer, "--device", "cpu",
        "--n-layer", "1", "--n-embd", "16", "--head-dim", "8", "--vocab-size", "32",
        "--seq-len", "4", "--batch-tokens", "20", "--val-tokens", "28", "--steps", "3",
        "--microbatch-size", "2", "--precondition-frequency", "1", *extra,
    ]))


def test_defaults_and_schedule_match_reference():
    args = bench.parse_args(dict(
        optimizer="muon", lr=None,
        weight_decay=None, beta1=None, beta2=None, eps=None, lr_schedule="linear",
    ))
    assert all(getattr(args, key) == value for key, value in bench.REFERENCE.items())
    assert (args.steps, args.lr, args.weight_decay) == (3250, 0.025, 0.05)
    assert (args.beta1, args.beta2, args.eps) == (0.8, 0.95, 1e-10)
    assert (args.embed_lr, args.head_lr, args.scalar_lr) == (0.7, 0.004, 0.015)
    assert args.head_init_std == 0
    assert args.lr_schedule == "linear"
    for step in (0, 974, 975, 2000, 3249):
        expected = 1 if step / 3250 < 0.3 else (1 - step / 3250) / 0.7
        assert bench.schedule_multiplier(step, 3250, 0.7) == pytest.approx(expected)


def test_log_cosine_radius_matches_gnome_h_preset():
    from experiments.configs.transformers.modded_nanogpt_gnome_h import CONFIG

    args = bench.parse_args(CONFIG)
    radii = [bench.trust_region_at_step(args, k) for k in range(args.steps)]
    assert radii[0] == 100.0
    assert radii[125] == pytest.approx(100 ** ((1 + math.sqrt(0.5)) / 2))
    assert radii[250] == pytest.approx(10.0)
    assert all(a > b for a, b in zip(radii[:500], radii[1:501]))
    assert all(radius == 1.0 for radius in radii[500:])


@pytest.mark.parametrize("fixed", [0, 1, 100])
def test_fixed_radius_and_disabled_solve(fixed):
    from experiments.configs.transformers.modded_nanogpt_gnome_h import CONFIG

    args = bench.parse_args(dict(CONFIG, trust_region_decay_steps=0, trust_region=fixed))
    assert bench.trust_region_at_step(args, 250) == fixed
    _, gnome = bench.build_optimizers(GPT(32, 1, 16, 8, initialization="soap_h"),
                                      args, torch.device("cpu"))
    assert gnome.param_groups[0]["trust_radius"] == (fixed or None)


@pytest.mark.parametrize("override", [
    {"trust_region_decay_steps": -1}, {"trust_region_min": None}, {"trust_region_max": None},
    {"trust_region_min": 0}, {"trust_region_max": 0.5}, {"optimizer": "adamw", "hyperball": False},
])
def test_invalid_trust_region_schedule(override):
    from experiments.configs.transformers.modded_nanogpt_gnome_h import CONFIG

    with pytest.raises(SystemExit):
        bench.parse_args({**CONFIG, **override})


def test_polynomial_schedule_stays_real_through_last_step():
    def multiplier(step, steps=7):
        return bench.schedule_multiplier(step, steps, 0, 2 if steps > 1 else 0,
                                         lr_schedule="polynomial", min_lr_frac=0.1)
    assert multiplier(1) == 1
    assert multiplier(3) == pytest.approx(0.1 + 0.9 * 0.6 ** 1.2)
    assert multiplier(6) == multiplier(0, 1) == 0.1


@pytest.mark.parametrize("floor", [0.0, 0.1, 1.0])
def test_cosine_schedule_warmup_and_endpoints(floor):
    def multiplier(step, steps=7, warmup=3, cooldown=0.7):
        return bench.schedule_multiplier(step, steps, cooldown, warmup,
                                         lr_schedule="cosine", min_lr_frac=floor)

    values = [multiplier(step) for step in range(7)]
    assert values[:3] == pytest.approx([1 / 3, 2 / 3, 1])
    assert values[4] == pytest.approx((1 + floor) / 2)
    assert values[-1] == pytest.approx(floor)
    assert all(a >= b for a, b in zip(values[2:], values[3:]))
    assert multiplier(3, cooldown=0) == multiplier(3, cooldown=1)
    assert multiplier(0, steps=5, warmup=0) == pytest.approx(1)
    assert multiplier(2, steps=5, warmup=0) == pytest.approx((1 + floor) / 2)
    assert multiplier(4, steps=5, warmup=0) == pytest.approx(floor)
    assert multiplier(6, warmup=6) == pytest.approx(floor)
    assert multiplier(0, steps=1, warmup=0) == pytest.approx(floor)
    assert multiplier(100) == pytest.approx(floor)


@pytest.mark.parametrize("optimizer", ["gnome_hutchinson", "muon"])
def test_cosine_schedule_applied_to_groups_and_logged(tmp_path, optimizer):
    args = tiny_args(optimizer, "--runs-dir", str(tmp_path), "--quiet", "--save-checkpoint",
                     "--steps", "7",
                     "--warmup-steps", "3", "--lr-schedule", "cosine", "--min-lr-frac", "0.1")
    path = bench.run(args)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    hp = records[0]["hyperparameters"]
    assert (hp["lr_schedule"], hp["min_lr_frac"]) == ("cosine", 0.1)
    train = [r["metrics"] for r in records if r["type"] == "train"]
    expected = [1 / 3, 2 / 3, 1, 0.1 + 0.45 * (1 + math.sqrt(0.5)),
                0.55, 0.1 + 0.45 * (1 - math.sqrt(0.5)), 0.1]
    assert [r["lr"] for r in train] == pytest.approx([args.lr * v for v in expected])
    saved = torch.load(records[-1]["checkpoint"], weights_only=True)
    for opt in saved["optimizers"]:
        for group in opt["param_groups"]:
            assert group["lr"] == pytest.approx(group["initial_lr"] * 0.1)


def test_model_matches_upstream_forward_and_gradients():
    # Execute architecture definitions only: no CUDA setup, training, or imports
    # with side effects from the preserved upstream script.
    path = Path(bench.__file__).with_name("modded_nanogpt_reference") / "train_gpt_simple.py"
    tree = ast.parse(path.read_text())
    names = {"RMSNorm", "Linear", "Rotary", "CausalSelfAttention", "MLP", "Block", "GPT"}
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]
    scope = dict(torch=torch, Tensor=torch.Tensor, nn=nn, F=F)
    exec(compile(tree, str(path), "exec"), scope)
    torch.manual_seed(3)
    model = GPT(vocab_size=48, num_layers=2, model_dim=128)
    # Compare architecture independently of initialization by loading the
    # exact same parameters into the preserved upstream architecture.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "proj" in name:
                param.normal_(std=0.03)
    reference = scope["GPT"](48, 2, 128).float()
    reference.load_state_dict(model.state_dict(), strict=True)
    x, y = torch.randint(48, (2, 7)), torch.randint(48, (2, 7))
    logits = model(x)
    actual = F.cross_entropy(logits.reshape(-1, 48), y.reshape(-1), reduction="sum")
    expected = reference(x, y)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    actual.backward()
    expected.backward()
    for param, ref in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(param.grad, ref.grad, atol=1e-6, rtol=1e-5)
    assert model.embed.weight is not model.proj.weight
    # Future tokens cannot affect earlier logits.
    altered = x.clone()
    altered[:, -1] = (altered[:, -1] + 1) % 48
    torch.testing.assert_close(model(altered)[:, :-1], logits[:, :-1])


def test_reference_dimensions_and_initialization():
    with torch.device("meta"):
        model = GPT()
    assert len(model.blocks) == 12
    assert model.embed.weight.shape == model.proj.weight.shape == (50304, 768)
    assert model.blocks[0].attn.num_heads == 6
    assert model.blocks[0].mlp.fc.weight.shape == (3072, 768)
    torch.manual_seed(11)
    small = GPT(512, 3, 128, 32)
    for name, param in small.named_parameters():
        if name.endswith("bias"):
            assert torch.count_nonzero(param) == 0
        if name.endswith("gains"):
            assert torch.equal(param, torch.ones_like(param))
        if name.endswith("weight"):
            if "proj" in name:
                assert torch.count_nonzero(param) == 0
                continue
            expected_std = 1 if "embed" in name else math.sqrt(0.33 / param.size(-1))
            assert param.std().item() == pytest.approx(expected_std, rel=0.03)
            assert abs(param.mean().item()) < expected_std * 0.03
    assert small.embed.weight is not small.proj.weight


def test_initialization_matches_saved_reference():
    model = GPT(128, 2, 64, 32)
    reference = deepcopy(model)
    path = Path(bench.__file__).with_name("modded_nanogpt_reference") / "train_gpt_simple.py"
    tree = ast.parse(path.read_text())
    init_loop = next(node for node in ast.walk(tree)
                     if isinstance(node, ast.For) and ast.unparse(node.iter) == "model.named_parameters()")
    torch.manual_seed(73)
    model.reset_parameters()
    torch.manual_seed(73)
    exec(compile(ast.Module(body=[init_loop], type_ignores=[]), str(path), "exec"),
         {"model": reference})
    for p, q in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(p, q, rtol=0, atol=0)


def test_zero_initialization_starts_uniform_and_gnome_opens_gradient_paths():
    torch.manual_seed(10)
    args = tiny_args("gnome_hutchinson")
    model = GPT(32, 1, 16, 8)
    assert torch.count_nonzero(model.proj.weight) == 0
    assert torch.count_nonzero(model.proj.bias) == 0
    x = torch.randint(32, (5, 4))
    logits = model(x)
    assert torch.count_nonzero(logits) == 0
    loss = F.cross_entropy(logits.reshape(-1, 32), ((x + 1) % 32).reshape(-1))
    assert loss.item() == pytest.approx(math.log(32))
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        if name not in ("proj.weight", "proj.bias"):
            assert torch.count_nonzero(param.grad) == 0, name
    opts = bench.build_optimizers(model, args, torch.device("cpu"))
    for _ in range(5):
        bench.train_step(model, opts, (x, (x + 1) % 32), args,
                         torch.device("cpu"), torch.Generator())
        assert all(torch.isfinite(p).all() for p in model.parameters())
    assert torch.count_nonzero(model.proj.weight) > 0
    assert torch.count_nonzero(model.blocks[0].attn.proj.weight) > 0
    assert torch.count_nonzero(model.blocks[0].mlp.proj.weight) > 0


def test_head_override_leaves_residual_projections_zero():
    model = GPT(512, 1, 64, 32, head_init_std=0.02)
    assert model.proj.weight.std().item() == pytest.approx(0.02, rel=0.03)
    assert torch.count_nonzero(model.blocks[0].attn.proj.weight) == 0
    assert torch.count_nonzero(model.blocks[0].mlp.proj.weight) == 0


def test_soap_h_initialization_matches_scaled_pytorch_defaults():
    model = GPT(32, 2, 16, 8, initialization="soap_h")
    expected = GPT(32, 2, 16, 8)
    torch.manual_seed(123)
    model.reset_parameters()
    torch.manual_seed(123)
    with torch.no_grad():
        for module in expected.modules():
            if isinstance(module, (nn.Embedding, nn.Linear)):
                module.reset_parameters()
        for name, p in expected.named_parameters():
            if name.endswith(".attn.proj.weight"):
                p.mul_(1.25)
            elif name.endswith(".mlp.proj.weight"):
                p.mul_(3.0)
            elif name.endswith(".mlp.fc.weight"):
                p.mul_(1.5)
            elif "proj" in name:
                p.zero_()
    for actual, ref in zip(model.parameters(), expected.parameters()):
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)


@pytest.mark.parametrize("optimizer", ["gnome_hutchinson", "gnome_fisher", "soap_h"])
def test_hyperball_updates_hidden_weights_preserving_each_norm(optimizer):
    torch.manual_seed(42)
    args = tiny_args(optimizer, "--initialization", "soap_h", "--hyperball")
    model = GPT(32, 1, 16, 8, initialization=args.initialization)
    opts = bench.build_optimizers(model, args, torch.device("cpu"))
    adamw, matrix_opt = opts
    hidden, = matrix_opt.param_groups
    assert hidden["hyperball"] and hidden["weight_decay"] == 0
    assert hidden["lr"] == args.hyperball_lr
    assert isinstance(adamw, torch.optim.AdamW)
    assert [g["params"] for g in adamw.param_groups] == [
        [model.embed.weight], [model.proj.weight], [p for p in model.parameters() if p.ndim < 2]]
    assert set(hidden["params"]) == {p for p in model.blocks.parameters() if p.ndim == 2}
    before = {p: p.detach().clone() for p in hidden["params"]}
    for _ in range(5):
        batch = torch.randint(32, (5, 4)), torch.randint(32, (5, 4))
        loss = bench.train_step(model, opts, batch, args, torch.device("cpu"), torch.Generator())
        assert math.isfinite(loss)
        for p, initial in before.items():
            torch.testing.assert_close(p.norm(), initial.norm(), rtol=1e-6, atol=0)
    assert all(not torch.equal(p, initial) for p, initial in before.items())
    assert torch.count_nonzero(model.proj.weight) > 0


@pytest.mark.parametrize("frequency", [1, 2])
def test_soap_h_moments_and_qr_timing(frequency):
    # Distinct diagonal singular values give a known first basis up to signs.
    p = nn.Parameter(torch.tensor([[1., 2., 3.], [2., 1., -1.]]))
    opt = bench.SOAPH([p], q_freq=frequency)
    initial = p.detach().clone()
    g = torch.tensor([[3., 0., 0.], [0., 2., 0.]])
    p.grad = g
    opt.step()
    state = opt.state[p]
    assert state["step"] == 1 and not torch.equal(p, initial)
    torch.testing.assert_close(state["square_buffer"], 0.1 * g.square())
    torch.testing.assert_close(state["momentum_buffer"], 0.05 * g)
    for step in (2, 3):
        g = torch.tensor([[1., -step, 3.], [2., step, -1.]])
        p.grad = g
        ql, qr = state["Q_left"].clone(), state["Q_right"].clone()
        m = 0.95 * state["momentum_buffer"] + 0.05 * g
        v = 0.9 * state["square_buffer"] + 0.1 * (ql.T @ g @ qr).square()
        left = 0.9 * state["left_buffer"] + 0.1 * (g @ g.T)
        right = 0.9 * state["right_buffer"] + 0.1 * (g.T @ g)
        update = ql @ ((ql.T @ m @ qr) / (v.sqrt() + 1e-8)) @ qr.T
        proposal = p.detach() - 0.018 * initial.norm() * update / update.norm()
        opt.step()
        torch.testing.assert_close(p, proposal * (initial.norm() / proposal.norm()))
        torch.testing.assert_close(state["square_buffer"], v)
        torch.testing.assert_close(state["momentum_buffer"], m)
        for side, factor, q in (("left", left, ql), ("right", right, qr)):
            torch.testing.assert_close(state[f"{side}_buffer"], factor)
            expected = torch.linalg.qr(factor @ q).Q if step % frequency == 0 else q
            torch.testing.assert_close(state[f"Q_{side}"], expected)


def test_local_hyperball_configs_and_soap_h_gradient_scale():
    folder = Path(bench.__file__).parents[1] / "configs/transformers"
    soap, gnome = [bench.parse_args(["--config", str(folder / f"modded_nanogpt_{name}_local.py")])
                   for name in ("soap_h", "gnome_h")]
    assert (soap.n_layer, soap.n_embd, soap.head_dim, soap.seq_len) == (6, 384, 128, 128)
    assert soap.batch_tokens == 256 * soap.seq_len and soap.microbatch_size == 8
    assert soap.val_tokens == 20 * soap.batch_tokens
    assert gnome.aux_batch_size == 5 and soap.steps == 3125
    assert soap.device == "mps" and soap.dtype == "float32" and not soap.compile
    for name, local in (("soap_h", soap), ("gnome_h", gnome)):
        cuda = bench.parse_args(["--config", str(folder / f"modded_nanogpt_{name}_local_cuda.py")])
        assert vars(cuda) == dict(vars(local), device="cuda", dtype="bfloat16", compile=True)
    assert soap.optimizer == "soap_h" and gnome.optimizer == "gnome_hutchinson"
    assert gnome.coordinate_clip and gnome.coordinate_clip_limit == 0.15
    assert not soap.coordinate_clip
    differences = {k for k in vars(soap) if getattr(soap, k) != getattr(gnome, k)}
    assert differences <= {"optimizer", "beta1", "beta2", "shampoo_beta", "trust_region",
                           "trust_region_max", "trust_region_min", "trust_region_decay_steps",
                           "coordinate_clip", "coordinate_clip_limit"}
    torch.manual_seed(7)
    net = GPT(32, 1, 16, 8, initialization="soap_h", head_init_std=0.02)
    ref = deepcopy(net)
    device = torch.device("cpu")
    opts = bench.build_optimizers(net, soap, device)
    adam, hidden = opts
    group, = hidden.param_groups
    assert isinstance(hidden, bench.SOAPH)
    assert (group["momentum"], group["ema_beta"], group["q_freq"]) == (0.95, 0.90, 1)
    assert (group["eps"], group["hyperball_eps"]) == (1e-8, 1e-10)
    gnome_opts = bench.build_optimizers(ref, gnome, device)
    assert gnome_opts[1].param_groups[0]["coordinate_clip_limit"] == 0.15
    assert bench.set_learning_rates(opts, soap, 3000) == bench.set_learning_rates(gnome_opts, gnome, 3000)
    x, y = torch.randint(32, (9, 4)), torch.randint(32, (9, 4))
    bench._summed_token_loss(ref, (x, y), soap.microbatch_size, device, backward=True)
    bench.train_step(net, opts, (x, y), soap, device, None)
    for p, q in zip(net.parameters(), ref.parameters()):
        if p in hidden.state:
            torch.testing.assert_close(hidden.state[p]["momentum_buffer"], 0.05 * q.grad)
        else:
            torch.testing.assert_close(adam.state[p]["exp_avg"], 0.2 * q.grad)


def test_gnome_h_matches_soaph_run1_schedule_and_groups():
    config = Path(bench.__file__).parents[1] / "configs/transformers/modded_nanogpt_gnome_h.py"
    args = bench.parse_args(["--config", str(config)])
    assert args.hyperball and args.initialization == "soap_h" and args.hyperball_lr == 0.018
    assert (args.steps, args.seed, args.microbatch_size) == (3125, 1, 16)
    assert args.compile and args.dtype == "bfloat16" and not args.fp32_embedding
    assert all(getattr(args, key) == value for key, value in bench.REFERENCE.items())
    model = GPT(32, 1, 16, 8, initialization=args.initialization)
    opts = bench.build_optimizers(model, args, torch.device("cpu"))
    adamw, gnome = opts
    for group in adamw.param_groups:
        assert group["betas"] == (0.8, 0.95)
        assert group["eps"] == 1e-10 and group["weight_decay"] == 0
    hidden, = gnome.param_groups
    assert hidden["coordinate_clip"] is True and hidden["trust_radius"] == 100.0
    assert hidden["coordinate_clip_limit"] == 1.0
    assert hidden["precondition_frequency"] == 1
    assert hidden["shampoo_beta"] == 0.99 and hidden["betas"] == (0.9, 0.99)
    assert hidden["use_soap_basis"] is False
    for step in range(3125):
        rates = bench.set_learning_rates(opts, args, step)
        scale = 1.0 if step < 1875 else (1 - step / 3125) / 0.4
        assert [group["lr"] for group in adamw.param_groups] == [
            lr * scale for lr in (0.3, 1/320, 0.01)]
        assert hidden["lr"] == rates["hyperball_lr"] == 0.018 * (1 - step/3200)**1.25


@pytest.mark.parametrize("use_soap_basis", [True, False])
@pytest.mark.parametrize("hyperball,gnome_head", [(True, False), (True, True), (False, True)])
def test_shared_backward_preserves_adamw_sums_and_gnome_means(monkeypatch, use_soap_basis, hyperball, gnome_head):
    from experiments.configs.transformers.modded_nanogpt_gnome_h import CONFIG

    torch.manual_seed(42)
    args = bench.parse_args(dict(CONFIG, microbatch_size=2, aux_batch_size=2, gnome_head=gnome_head,
                                 hyperball=hyperball, use_soap_basis=use_soap_basis))
    model = GPT(32, 1, 16, 8, initialization="soap_h", head_init_std=0.02)
    ref = deepcopy(model)
    opts = bench.build_optimizers(model, args, torch.device("cpu"))
    ref_adam, ref_hidden = bench.build_optimizers(ref, args, torch.device("cpu"))
    x, y = torch.randint(32, (5, 4)), torch.randint(32, (5, 4))
    for i in range(0, len(x), 2):
        logits = ref(x[i:i+2])
        F.cross_entropy(logits.flatten(0, 1), y[i:i+2].flatten(), reduction="sum").backward()
    ref_adam.step()
    # The factor alone cannot verify the main gradient in surrogate-basis mode.
    gradients = {}
    param_step = opts[1]._param_step

    def capture(p, g, surrogate, group):
        gradients[p] = (g.clone(), surrogate[0].clone())
        param_step(p, g, surrogate, group)

    monkeypatch.setattr(opts[1], "_param_step", capture)
    bench.train_step(model, opts, (x, y), args, torch.device("cpu"), torch.Generator())
    for group, expected in zip(opts[0].param_groups, ref_adam.param_groups):
        for p, q in zip(group["params"], expected["params"]):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
            torch.testing.assert_close(opts[0].state[p]["exp_avg"], ref_adam.state[q]["exp_avg"],
                                       rtol=0, atol=0)
    for group, ref_group in zip(opts[1].param_groups, ref_hidden.param_groups):
        for p, q in zip(group["params"], ref_group["params"]):
            main, surrogate = gradients[p]
            torch.testing.assert_close(main, q.grad / y.numel())
            basis = main if use_soap_basis else surrogate
            torch.testing.assert_close(opts[1].state[p]["GG"][0], (1 - args.shampoo_beta) * (basis @ basis.T))
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("suffix,params,tokens,decay_steps,radii", [
    ("", 162354816, 524288, 700, [100, 10, 1, 1]),
    ("_3k", 162354816, 524288, 700, [100, 10, 1, 1]),
    ("_gnome", 162354816, 524288, 700, [100, 10, 1, 1]),
    ("_small", 49326720, 32768, 0, [1, 1, 1, 1]),
])
def test_hybrid_layout_and_schedules(suffix, params, tokens, decay_steps, radii):
    filename = f"modded_nanogpt_hybrid{suffix}.py"
    path = Path(bench.__file__).parents[1] / "configs/transformers" / filename
    args = bench.parse_args(["--config", str(path)])
    assert args.device == "cuda" and args.dtype == "bfloat16" and args.compile
    steps, horizon = (3000, 3072) if suffix == "_3k" else (3125, 3200)
    assert args.steps == steps and args.batch_tokens == tokens
    assert args.hyperball_lr_steps == horizon
    assert args.aux_batch_size == 5 and args.aux_microbatch_size is None
    assert args.save_checkpoint and args.resume_from is None
    with torch.device("meta"):
        model = GPT(args.vocab_size, args.n_layer, args.n_embd, args.head_dim,
                    torch.bfloat16, initialization=args.initialization)
    assert sum(p.numel() for p in model.parameters()) == params
    opts = bench.build_optimizers(model, args, torch.device("cpu"))
    adam, gnome = opts
    embed, scalar = adam.param_groups
    hidden, head = gnome.param_groups
    assert embed["params"] == [model.embed.weight]
    assert set(scalar["params"]) == {p for p in model.parameters() if p.ndim < 2}
    assert head["params"] == [model.proj.weight] and not head["hyperball"]
    assert set(hidden["params"]) == {p for p in model.blocks.parameters() if p.ndim == 2}
    hyperball = suffix != "_gnome"
    assert args.hyperball == hidden["hyperball"] == hyperball
    assert all(g["weight_decay"] == 0 for g in (hidden, head, embed, scalar))
    assert args.beta_ramp_steps is args.beta_targets is None
    uses_3k_settings = suffix in ("_3k", "_gnome")
    assert gnome._norm_free == args.norm_free == uses_3k_settings
    expected_betas = (0.9, 0.95, 0.95) if uses_3k_settings else (0.9, 0.99, 0.99)
    for g in (hidden, head):
        assert g["basis_transport"] == ("soap" if uses_3k_settings else "overlap")
        assert g["use_soap_basis"] is False
        assert (*g["betas"], g["shampoo_beta"]) == expected_betas
        assert g["eps"] == 1e-24
        assert g["coordinate_clip"] and g["coordinate_clip_limit"] == (1.0 if uses_3k_settings else 0.2)
        assert g["trust_radius"] == radii[0]
    assert args.trust_region_decay_steps == decay_steps
    assert [bench.trust_region_at_step(args, t) for t in (0, 350, 700, steps - 1)] == pytest.approx(radii)
    for g in (embed, scalar):
        assert g["betas"] == (0.8, 0.95) and g["eps"] == 1e-10
    hidden_lr = 0.018 if hyperball else 0.002
    head_lr = 0.003 if suffix == "" else 0.002
    assert args.cooldown_frac == 0.4
    assert args.lr == hidden["lr"] == hidden_lr
    assert args.head_lr == head["lr"] == head_lr
    for t in range(steps):
        assert bench.gnome_betas_at_step(args, t) == expected_betas
        logged = bench.set_learning_rates(opts, args, t)
        factor = min(1., (3125 - t) / 1250)
        polynomial = (1 - t / horizon) ** 1.25
        head_factor = polynomial if uses_3k_settings else factor
        assert logged["hyperball_lr" if hyperball else "hidden_lr"] == hidden["lr"] == hidden_lr * polynomial
        assert logged["head_lr"] == head["lr"] == pytest.approx(head_lr * head_factor)
        if suffix == "_gnome":
            assert hidden["lr"] == head["lr"]
        assert logged["embed_lr"] == embed["lr"] == pytest.approx(0.3 * factor)
        assert logged["scalar_lr"] == scalar["lr"] == pytest.approx(0.01 * factor)


def test_optional_gnome_beta_ramp():
    from experiments.configs.transformers.modded_nanogpt_hybrid import CONFIG

    args = bench.parse_args(dict(CONFIG, beta_ramp_steps=(1875, 2500), beta_targets=(0.95, 0.95, 0.95)))
    for t in range(3000):
        fraction = min(1., max(0., (t - 1875) / 625))
        expected = (0.9 + 0.05 * fraction, 0.99 - 0.04 * fraction, 0.99 - 0.04 * fraction)
        assert bench.gnome_betas_at_step(args, t) == pytest.approx(expected)


@pytest.mark.parametrize("change", [
    {"beta_targets": None}, {"beta_ramp_steps": None}, {"beta_ramp_steps": (-1, 2)},
    {"beta_ramp_steps": (5, 5)}, {"beta_targets": (0.9, 1, 0.95)},
])
def test_invalid_gnome_beta_ramp(change):
    from experiments.configs.transformers.modded_nanogpt_hybrid import CONFIG

    config = dict(CONFIG, beta_ramp_steps=(1875, 2500), beta_targets=(0.95, 0.95, 0.95))
    with pytest.raises(SystemExit):
        bench.parse_args(dict(config, **change))


@pytest.mark.parametrize("hyperball", [True, False])
def test_hybrid_uses_one_probe_and_updates_zero_head(hyperball):
    from experiments.configs.transformers.modded_nanogpt_hybrid import CONFIG

    args = bench.parse_args(dict(CONFIG, hyperball=hyperball, microbatch_size=2, max_precond_dim=16))
    torch.manual_seed(9)
    model = GPT(32, 1, 16, 8, initialization=args.initialization)
    device = torch.device("cpu")
    opts = bench.build_optimizers(model, args, device)
    hidden = opts[1].param_groups[0]["params"]
    before = [p.detach().clone() for p in hidden]
    forwards = []
    model.register_forward_pre_hook(lambda _, inputs: forwards.append((len(inputs), len(inputs[0]))))
    rng = torch.Generator().manual_seed(42)
    for _ in range(4):
        x, y = torch.randint(32, (6, 4)), torch.randint(32, (6, 4))
        assert math.isfinite(bench.train_step(model, opts, (x, y), args, device, rng))
    assert forwards == ([(2, 2)] * 3 + [(1, 5)]) * 4
    assert model.proj.weight.norm() > 0
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert all(not torch.equal(p, old) for p, old in zip(hidden, before))
    if hyperball:
        for p, old in zip(hidden, before):
            torch.testing.assert_close(p.norm(), old.norm())
    else:
        assert any(not torch.isclose(p.norm(), old.norm()) for p, old in zip(hidden, before))


def test_3070_preset_only_changes_memory_settings():
    from experiments.configs.transformers.modded_nanogpt_gnome_h import CONFIG

    config = Path(bench.__file__).parents[1] / "configs/transformers/modded_nanogpt_gnome_h_3070.py"
    args = bench.parse_args(["--config", str(config)])
    original = bench.parse_args(CONFIG)
    assert original.aux_microbatch_size is original.aux_vocab_chunk_size is None
    assert vars(args) == dict(vars(original), microbatch_size=1, aux_microbatch_size=1,
                              aux_vocab_chunk_size=4096)
    assert args.aux_batch_size == 5 and args.batch_tokens == 524288


@pytest.mark.parametrize("micro,chunk", [(1, 7), (2, None), (None, 7)])
def test_hutchinson_microbatches_match_single_probe(monkeypatch, micro, chunk):
    torch.manual_seed(23)
    args = tiny_args("gnome_hutchinson", "--initialization", "soap_h", "--hyperball")
    model = GPT(32, 1, 16, 8, initialization="soap_h", head_init_std=0.02)
    device = torch.device("cpu")
    batch = torch.randint(32, (5, 4)), torch.randint(32, (5, 4))
    signs = torch.randint(2, (20, 32)).float().mul_(2).sub_(1)

    def capture(micro, chunk):
        args.aux_microbatch_size, args.aux_vocab_chunk_size = micro, chunk
        # Supply the same signs for every token/class regardless of draw order.
        blocks = iter([block for rows in signs.split((micro or 5) * 4)
                       for block in rows.split(chunk or 32, dim=1)])

        def draw(t):
            block = next(blocks)
            assert block.shape == t.shape
            return block

        monkeypatch.setattr("gnome.optimizer._rademacher_like", draw)
        net = deepcopy(model)
        forwards = []
        net.register_forward_pre_hook(lambda _, inputs: forwards.append(len(inputs[0])))
        opts = bench.build_optimizers(net, args, device)
        gradients = []

        def record(p, g, surrogate, group):
            assert len(surrogate) == 1
            gradients.append(surrogate[0])

        monkeypatch.setattr(opts[1], "_param_step", record)
        bench.train_step(net, opts, batch, args, device, torch.Generator())
        assert next(blocks, None) is None
        assert forwards == [2, 2, 1] + [len(part) for part in batch[0].split(micro or 5)]
        assert len(gradients) == 6 and any(g.abs().max() > 0 for g in gradients)
        return gradients

    expected = capture(None, None)
    actual = capture(micro, chunk)
    for g, ref in zip(actual, expected):
        torch.testing.assert_close(g, ref, atol=1e-7, rtol=1e-5)


def test_gnome_h_config_logs_and_schedule(tmp_path, monkeypatch):
    from experiments.configs.transformers.modded_nanogpt_gnome_h import CONFIG

    applied_radii = []
    original_step = bench.Gnome.step_from_grads

    def observe_radius(self, closure):
        applied_radii.append(self.param_groups[0]["trust_radius"])
        return original_step(self, closure)

    monkeypatch.setattr(bench.Gnome, "step_from_grads", observe_radius)
    args = bench.parse_args(dict(CONFIG, device="cpu", dtype="float32", compile=False,
                                 trust_region_decay_steps=2,
                                 preset="dev", synthetic=True, steps=4, n_layer=1, n_embd=16,
                                 head_dim=8, runs_dir=tmp_path, save_checkpoint=True))
    records = [json.loads(line) for line in bench.run(args).read_text().splitlines()]
    hp = records[0]["hyperparameters"]
    assert hp["hyperball"] and hp["initialization"] == "soap_h"
    assert hp["residual_init_std"] is None and not hp["reference_initialization_matches"]
    assert hp["aux_optimizer"] == "adamw" and hp["aux_gradient_reduction"] == "sum"
    assert hp["coordinate_clip"] is True
    assert [r["step"] for r in records if r["type"] == "val"] == [0, 4]
    train = [r["metrics"] for r in records if r["type"] == "train"]
    assert applied_radii == pytest.approx([100, 10, 1, 1])
    assert [row["trust_region"] for row in train] == applied_radii
    assert train[0]["hyperball_lr"] == args.hyperball_lr
    assert train[-1]["hyperball_lr"] == pytest.approx(0.018 * (1 - 3/3200)**1.25)
    assert train[-1]["embed_lr"] == pytest.approx(0.3 * 0.25 / 0.4)
    checkpoint = torch.load(records[-1]["checkpoint"], weights_only=True)
    adamw, gnome = checkpoint["optimizers"]
    hidden, = gnome["param_groups"]
    assert hidden["trust_radius"] == 1
    assert all("trust_radius" not in group for group in adamw["param_groups"])
    assert hidden["hyperball"] and len(adamw["param_groups"]) == 3
    assert hidden["lr"] == train[-1]["hyperball_lr"]


def test_soap_h_control_uses_ordinary_gnome():
    args = tiny_args("gnome_hutchinson", "--initialization", "soap_h")
    model = GPT(32, 1, 16, 8, initialization=args.initialization)
    opt, = bench.build_optimizers(model, args, torch.device("cpu"))
    group, = opt.param_groups
    assert not group["hyperball"] and group["lr"] == args.lr


def test_fp32_embedding_preserves_bf16_forward_but_accumulates_small_updates():
    torch.manual_seed(4)
    reference = GPT(32, 1, 16, 8, torch.bfloat16, head_init_std=0.02)
    torch.manual_seed(4)
    master = GPT(32, 1, 16, 8, torch.bfloat16, head_init_std=0.02, fp32_embedding=True)
    assert reference.embed.weight.dtype == torch.bfloat16
    assert master.embed.weight.dtype == torch.float32
    torch.testing.assert_close(master.embed.weight.bfloat16(), reference.embed.weight, rtol=0, atol=0)
    x = torch.randint(32, (2, 4))
    torch.testing.assert_close(master(x), reference(x), rtol=0, atol=0)
    # Forty sub-ULP updates disappear individually in BF16, but their sum is
    # representable in BF16 after accumulating in the FP32 master parameter.
    with torch.no_grad():
        reference.embed.weight[0].fill_(1)
        master.embed.weight[0].fill_(1)
        for _ in range(40):
            reference.embed.weight[0].add_(1e-4)
            master.embed.weight[0].add_(1e-4)
    assert torch.equal(reference.embed.weight[0], torch.ones(16, dtype=torch.bfloat16))
    assert (master.embed.weight[0].bfloat16() > 1).all()
    args = tiny_args("gnome_hutchinson")
    opts = bench.build_optimizers(master, args, torch.device("cpu"))
    for _ in range(3):
        bench.train_step(master, opts, (x, (x + 1) % 32), args,
                         torch.device("cpu"), torch.Generator())
    assert opts[0].state[master.embed.weight]["grad_m"].dtype == torch.float32
    assert opts[0].state[master.embed.weight]["gnd_m"].dtype == torch.float32


def test_shard_boundary_order_capacity_and_reset(tmp_path):
    write_shard(tmp_path / "train_01.bin", range(18))
    write_shard(tmp_path / "train_02.bin", range(20, 38))
    stream = TokenStream(tmp_path / "train_*.bin", 8, 4, 64)
    assert stream.capacity == 4
    for start in (0, 8, 20, 28):
        x, y = stream.next_batch()
        assert x.flatten().tolist() == list(range(start, start + 8))
        assert y.flatten().tolist() == list(range(start + 1, start + 9))
    with pytest.raises(RuntimeError, match="exhausted"):
        stream.next_batch()
    stream.reset()
    assert stream.next_batch()[0][0, 0] == 0
    # Preserve the upstream >= boundary condition, even for an exact fit.
    write_shard(tmp_path / "exact.bin", range(9))
    assert TokenStream(tmp_path / "exact.bin", 8, 4).capacity == 0


def test_invalid_shards_and_missing_data(tmp_path):
    with pytest.raises(FileNotFoundError):
        TokenStream(tmp_path / "missing*", 8, 4)
    path = tmp_path / "bad.bin"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="header"):
        shard_info(path)
    write_shard(path, range(12))
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="size"):
        shard_info(path)
    write_shard(path, range(12))
    with pytest.raises(ValueError, match="vocabulary"):
        TokenStream(path, 8, 4, vocab_size=4).next_batch()


@pytest.mark.parametrize("optimizer", ["adamw", "gnome_hutchinson", "gnome_fisher", "muon"])
def test_microbatch_accumulation_matches_full_batch(optimizer):
    args = tiny_args(optimizer)
    torch.manual_seed(10)
    model = GPT(args.vocab_size, args.n_layer, args.n_embd, args.head_dim)
    full = deepcopy(model)
    full_args = deepcopy(args)
    full_args.microbatch_size = 5  # uneven 2+2+1 accumulation vs whole batch
    opts = bench.build_optimizers(model, args, torch.device("cpu"))
    full_opts = bench.build_optimizers(full, full_args, torch.device("cpu"))
    data = torch.randint(args.vocab_size, (21,))
    batch = (data[:-1].view(5, 4), data[1:].view(5, 4))
    for step in range(3):
        torch.manual_seed(step)
        loss = bench.train_step(model, opts, batch, args, torch.device("cpu"), torch.Generator().manual_seed(step))
        torch.manual_seed(step)
        expected = bench.train_step(full, full_opts, batch, full_args, torch.device("cpu"),
                                    torch.Generator().manual_seed(step))
        assert loss == pytest.approx(expected, rel=1e-5)
    # Curvature eigenspaces may be numerically different with degenerate factors;
    # tolerate FP32 accumulation error propagated through the optimizer.
    for p, q in zip(model.parameters(), full.parameters()):
        assert torch.isfinite(p).all()
        torch.testing.assert_close(p, q, atol=3e-4, rtol=3e-3)
    assert torch.count_nonzero(model.proj.weight) > 0


def test_soap_receives_same_accumulated_gradient():
    # SOAP's basis is not unique for rank-deficient early gradients. Verify
    # the gradient input directly rather than requiring identical eigenvectors.
    args = tiny_args("soap")
    model = GPT(args.vocab_size, args.n_layer, args.n_embd, args.head_dim)
    full = deepcopy(model)
    data = torch.randint(args.vocab_size, (21,))
    batch = (data[:-1].view(5, 4), data[1:].view(5, 4))
    for candidate, microbatch in ((model, 2), (full, 5)):
        opts = bench.build_optimizers(candidate, args, torch.device("cpu"))
        opts[0].step = lambda: None
        args.microbatch_size = microbatch
        bench.train_step(candidate, opts, batch, args, torch.device("cpu"), torch.Generator())
    for p, q in zip(model.parameters(), full.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-7, rtol=1e-5)


def test_evaluation_weights_tokens_and_restores_mode():
    class Lookup(nn.Module):
        def forward(self, x):
            return F.one_hot(x, 4).float() * 3

    x = torch.tensor([[0, 1], [2, 3], [0, 2]])
    y = torch.tensor([[0, 1], [1, 3], [2, 1]])
    model = Lookup().train()
    loss = bench.evaluate(model, (x, y), 2, torch.device("cpu"))
    expected = F.cross_entropy(model(x).reshape(-1, 4), y.reshape(-1)).item()
    assert loss == pytest.approx(expected)
    assert model.training


@pytest.mark.parametrize("optimizer", ["adamw", "soap", "gnome_hutchinson", "gnome_fisher", "muon"])
def test_end_to_end_logs_and_checkpoint(tmp_path, optimizer):
    args = tiny_args(optimizer, "--runs-dir", str(tmp_path), "--save-checkpoint", "--quiet",
                     "--embed-lr", "0.002")
    path = bench.run(args)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    hp = records[0]["hyperparameters"]
    assert hp["initialization"] == "reference"
    assert hp["head_init_std"] == 0
    assert hp["residual_init_std"] == 0
    assert hp["reference_initialization_matches"]
    assert not hp["reference_configuration_matches"]
    assert hp["extra_curvature_pass"] == optimizer.startswith("gnome")
    assert hp["microbatches_per_step"] == 3
    assert Path(hp["source_bundle"]).is_file()
    assert hp["source_sha256"]
    assert "experiments/configs/transformers/modded_nanogpt.py" in hp["source_sha256"]
    assert "experiments/common/config_schema.py" in hp["source_sha256"]
    train = [r for r in records if r["type"] == "train"]
    assert [r["step"] for r in train] == [1, 2, 3]
    assert train[-1]["metrics"]["tokens_seen"] == 60
    assert records[-1]["completed"]
    assert records[-1]["completed_steps"] == 3
    assert records[-1]["training_seconds"] > 0
    checkpoint = torch.load(records[-1]["checkpoint"], weights_only=True)
    assert checkpoint["step"] == 3


def _run_records(args):
    return [json.loads(line) for line in bench.run(args).read_text().splitlines()]


@pytest.mark.parametrize("preset,real_data", [("gnome_h_3070", False), ("gnome_h_3070", True),
                                             ("soap_h_local", True), ("hybrid", True), ("hybrid_gnome", True),
                                             ("hybrid_3k", True)])
def test_split_group_validation_resume_reproduces_uninterrupted_run(tmp_path, preset, real_data, monkeypatch):
    from experiments.common.config import load_config_dict
    folder = Path(bench.__file__).parents[1] / "configs/transformers"
    config = load_config_dict(folder / f"modded_nanogpt_{preset}.py")
    if preset == "gnome_h_3070":
        config.update(trust_region_decay_steps=5, aux_vocab_chunk_size=7)
    if preset == "hybrid_3k":
        # Exercise a custom ramp independently of the fixed 3k preset.
        config.update(beta2=0.99, shampoo_beta=0.99, beta_ramp_steps=(0, 4), beta_targets=(0.95, 0.95, 0.95))

    args = bench.parse_args(dict(config, device="cpu", dtype="float32", compile=False,
                                 preset="dev", steps=6, val_every=2, n_layer=1, n_embd=16,
                                 head_dim=8, seq_len=4, vocab_size=32, batch_tokens=20,
                                 val_tokens=20,
                                 runs_dir=tmp_path, data_dir=tmp_path, synthetic=not real_data))
    if real_data:
        write_shard(tmp_path / "fineweb_val_000000.bin", np.arange(22) % 32)
        # Resume partway through the first shard and cross a discarded tail.
        for i in (1, 2):
            write_shard(tmp_path / f"fineweb_train_{i:06d}.bin", (np.arange(62) + i) % 32)
    # Keep a copy for branching while the parent continues overwriting its file.
    saved_step = tmp_path / "step2.pt"
    save = bench.save_checkpoint

    def copy_at_step_two(path, **kwargs):
        save(path, **kwargs)
        if kwargs["step"] == 2:
            shutil.copyfile(path, saved_step)

    monkeypatch.setattr(bench, "save_checkpoint", copy_at_step_two)
    records = _run_records(args)
    if args.optimizer == "soap_h":
        hp = records[0]["hyperparameters"]
        assert not hp["extra_curvature_pass"] and hp["gradient_reduction"] == "sum"
        assert all(r["metrics"]["auxiliary_tokens_seen"] == 0 for r in records if r["type"] == "train")
    vals = [r for r in records if r["type"] == "val"]
    assert [r["step"] for r in vals] == [0, 2, 4, 6]
    paths = [Path(r["metrics"]["checkpoint"]) for r in vals]
    assert len(set(paths)) == 1
    assert list((tmp_path / bench.EXPERIMENT).glob("*.pt")) == [paths[0]]
    assert str(paths[-1]) == records[-1]["checkpoint"]
    args.resume_from = saved_step
    if preset == "hybrid":
        with pytest.raises(ValueError, match="gnome_head"):
            bench.run(SimpleNamespace(**dict(vars(args), gnome_head=False)))
    branch = _run_records(args)
    hp = branch[0]["hyperparameters"]
    if preset in ("hybrid", "hybrid_3k", "hybrid_gnome"):
        assert hp["head_lr_schedule"] == ("linear" if preset == "hybrid" else "polynomial")
        assert hp["aux_lr_schedule"] == "linear"
    assert hp["parent_run_id"] == records[0]["run_id"] != branch[0]["run_id"]
    assert hp["resume_step"] == 2 and hp["resume_val_loss"] == vals[1]["metrics"]["loss"]
    assert [(r["type"], r["step"], r["metrics"]["loss"]) for r in branch[1:-1]] == [
        (r["type"], r["step"], r["metrics"]["loss"]) for r in records[1:-1] if r["step"] > 2]
    expected = torch.load(paths[-1], weights_only=True)
    assert expected["step"] == 6
    if preset == "hybrid_3k":
        train = [r["metrics"] for r in records if r["type"] == "train"]
        for t, metrics in enumerate(train):
            logged = tuple(metrics[k] for k in ("beta1", "beta2", "shampoo_beta"))
            assert logged == bench.gnome_betas_at_step(args, t)
        for snapshot in (torch.load(saved_step, weights_only=True), expected):
            adam, gnome = snapshot["optimizers"]
            b1, b2, shampoo = bench.gnome_betas_at_step(args, snapshot["step"] - 1)
            assert all(g["betas"] == (0.8, 0.95) for g in adam["param_groups"])
            for group in gnome["param_groups"]:
                assert group["betas"] == (b1, b2) and group["shampoo_beta"] == shampoo
                for idx in group["params"]:
                    assert gnome["state"][idx]["shampoo_beta"] == shampoo
    actual = torch.load(branch[-1]["checkpoint"], weights_only=True)
    for key in ("model", "cpu_rng", "auxiliary_rng"):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    for a, b in zip(actual["optimizers"], expected["optimizers"]):
        assert a["param_groups"] == b["param_groups"] and a.get("gnome") == b.get("gnome")
        torch.testing.assert_close(a["state"], b["state"], rtol=0, atol=0)
    if real_data:
        assert actual["train"] == expected["train"]
    else:
        assert torch.equal(actual["train"]["rng"], expected["train"]["rng"])


@pytest.mark.parametrize("custom_anchor", [False, True])
def test_3k_resume_schedules_and_restart(tmp_path, monkeypatch, custom_anchor):
    from experiments.configs.transformers.modded_nanogpt_hybrid_3k import CONFIG

    common = dict(device="cpu", dtype="float32", compile=False, preset="dev", synthetic=True,
                  n_layer=1, n_embd=16, head_dim=8, seq_len=4, vocab_size=32, batch_tokens=20,
                  val_tokens=20, val_every=1, runs_dir=tmp_path, hyperball_lr_steps=10)
    # The original 3k run used an earlier cooldown with no separate AdamW horizon.
    parent = _run_records(bench.parse_args(dict(CONFIG, **common, steps=4, aux_lr_steps=None,
                                               cooldown_frac=1 - 1250 / 3000)))
    source = Path(parent[-1]["checkpoint"])
    saved = source.read_bytes()
    last = next(r["metrics"] for r in reversed(parent) if r["type"] == "train")

    path = Path(bench.__file__).parents[1] / "configs/transformers/modded_nanogpt_hybrid_3k_resume.py"
    monkeypatch.setenv("GNOME_3K_CHECKPOINT", str(source))
    args = bench.parse_args(["--config", str(path)])
    assert vars(args) == dict(vars(bench.parse_args(CONFIG)), resume_from=source)
    assert args.lr_pow == 1.25 and not args.anchor_gnome_lr and args.steps == 3000
    assert args.hyperball_lr_steps == 3072 and args.aux_lr_steps == 3125 and args.cooldown_frac == 0.4
    if custom_anchor:
        args.anchor_gnome_lr = True
        args.lr_pow = 0.75
    args = bench.parse_args(dict(vars(args), **common, steps=8, aux_lr_steps=9))
    middle = tmp_path / "step6.pt"
    save = bench.save_checkpoint

    def keep_middle(path, **kwargs):
        save(path, **kwargs)
        if kwargs["step"] == 6:
            shutil.copyfile(path, middle)

    monkeypatch.setattr(bench, "save_checkpoint", keep_middle)
    branch = _run_records(args)
    assert source.read_bytes() == saved and Path(branch[-1]["checkpoint"]) != source
    anchor = branch[0]["hyperparameters"].get("gnome_lr_anchor")
    if custom_anchor:
        assert anchor["step"] == 4
    else:
        assert anchor is None
    train = [r["metrics"] for r in branch if r["type"] == "train"]
    assert len(train) == 4
    for t, metrics in enumerate(train, start=4):
        for key in ("hyperball_lr", "head_lr"):
            if custom_anchor:
                assert metrics[key] == pytest.approx(last[key] * ((10 - t) / (10 - 4)) ** 0.75)
            else:
                assert metrics[key] == CONFIG[key] * (1 - t / 10) ** 1.25
        for key in ("embed_lr", "scalar_lr"):
            assert metrics[key] == pytest.approx(CONFIG[key] * min(1., (1 - t / 9) / 0.4))

    args.resume_from = middle
    restart = _run_records(args)
    assert restart[0]["hyperparameters"].get("gnome_lr_anchor") == anchor
    for expected, actual in zip(train[2:], (r["metrics"] for r in restart if r["type"] == "train"), strict=True):
        for key in ("loss", "hyperball_lr", "head_lr", "embed_lr", "scalar_lr"):
            assert actual[key] == expected[key]


def test_branch_preserves_state_and_applies_new_settings(tmp_path):
    args = tiny_args("gnome_hutchinson", "--hyperball", "--initialization", "soap_h",
                     "--steps", "3", "--val-every", "1", "--save-checkpoint",
                     "--runs-dir", str(tmp_path))
    parent = _run_records(args)
    args.resume_from = Path(parent[-1]["checkpoint"])
    args.steps = 5
    original = torch.load(args.resume_from, weights_only=True)
    assert original["step"] == 3
    # Simulate the fixed-beta checkpoint format from before the ramp.
    for state in original["optimizers"][1]["state"].values():
        del state["beta_products"]
    torch.save(original, args.resume_from)
    saved_beta2 = args.beta2
    args.hyperball_lr, args.lr_pow, args.embed_lr = 0.008, 0.6, 0.05
    args.lr = args.hyperball_lr
    args.precondition_frequency, args.shampoo_beta = 7, 0.87
    args.beta2, args.trust_region = 0.96, 0.4
    args.coordinate_clip = False
    branch = _run_records(args)
    first = branch[1]["metrics"]
    assert branch[1]["step"] == 4
    assert first["hyperball_lr"] == pytest.approx(0.008 * (1 - 3 / args.hyperball_lr_steps)**0.6)
    assert first["trust_region"] == 0.4
    result = torch.load(branch[-1]["checkpoint"], weights_only=True)
    adam, hidden = result["optimizers"]
    assert adam["param_groups"][0]["initial_lr"] == 0.05
    assert hidden["gnome"]["step_count"] == 5
    assert hidden["param_groups"][0]["betas"][1] == 0.96
    for state in hidden["state"].values():
        # Update 1 initialized the basis. Updates 2-3 used the old beta and 4-5 the new one.
        assert state["beta_products"][1] == pytest.approx(saved_beta2 ** 2 * 0.96 ** 2)
    assert not hidden["param_groups"][0]["coordinate_clip"]
    assert all(s["shampoo_beta"] == 0.87 and s["precondition_frequency"] == 7
               for s in hidden["state"].values())
    assert torch.load(args.resume_from, weights_only=True)["step"] == 3
    args.head_dim = 4
    with pytest.raises(ValueError, match="head_dim"):
        bench.run(args)


def test_checkpoint_failure_keeps_previous_rolling_file(tmp_path, monkeypatch):
    args = tiny_args("adamw", "--val-every", "1", "--runs-dir", str(tmp_path),
                     "--save-checkpoint")
    save = torch.save

    def fail_second(snapshot, path):
        if snapshot["step"] == 2:
            path.write_bytes(b"partial")
            raise OSError("disk full")
        save(snapshot, path)

    monkeypatch.setattr(torch, "save", fail_second)
    with pytest.raises(OSError, match="disk full"):
        bench.run(args)
    rolling, = tmp_path.rglob("*.pt")
    assert torch.load(rolling, weights_only=True)["step"] == 1
    assert not list(tmp_path.rglob("*.tmp"))


def test_real_shard_run_and_exhaustion_preflight(tmp_path):
    write_shard(tmp_path / "fineweb_train_000001.bin", np.arange(90) % 32)
    write_shard(tmp_path / "fineweb_val_000000.bin", np.arange(32) % 32)
    args = tiny_args("adamw", "--data-dir", str(tmp_path), "--runs-dir", str(tmp_path))
    args.synthetic = False
    assert bench.run(args).is_file()
    args.steps = 5
    args.download_shards = 0
    with pytest.raises(ValueError, match="Only 4 complete"):
        bench.run(args)


@pytest.fixture
def downloads(monkeypatch):
    calls = []

    def download(*, repo_id, repo_type, filename, local_dir):
        assert (repo_id, repo_type) == (fineweb_data.DATASET_REPO, "dataset")
        calls.append(filename)
        path = Path(local_dir) / filename
        assert not path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        # 41 tokens yield only one 20-token batch due to the upstream >= rule.
        write_shard(path, np.arange(41) % 32)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    return calls


def test_auto_download_and_cache_reuse(tmp_path, downloads, monkeypatch):
    args = tiny_args("adamw", "--data-dir", str(tmp_path / "cache"), "--runs-dir", str(tmp_path))
    args.synthetic = False
    assert args.download_shards is None
    assert bench.run(args).is_file()
    assert downloads == ["fineweb_val_000000.bin", "fineweb_train_000001.bin",
                         "fineweb_train_000002.bin", "fineweb_train_000003.bin"]
    downloads.clear()
    (args.data_dir / "fineweb_train_000002.bin").unlink()
    assert bench.run(args).is_file()
    assert downloads == ["fineweb_train_000002.bin"]
    # A complete cache must work without the optional dependency.
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert bench.run(args).is_file()


def test_download_only_explicit_then_auto(tmp_path, downloads):
    args = bench.parse_args(dict(data_dir=tmp_path, download_only=True, download_shards=1,
                                 batch_tokens=20, val_tokens=28, seq_len=4, steps=3))
    assert bench.run(args) is None
    assert downloads == ["fineweb_val_000000.bin", "fineweb_train_000001.bin"]
    downloads.clear()
    args.download_shards = None
    assert bench.run(args) is None
    assert downloads == ["fineweb_train_000002.bin", "fineweb_train_000003.bin"]


def test_auto_download_checks_limits_and_cached_headers(tmp_path, downloads, monkeypatch):
    monkeypatch.setattr(fineweb_data, "MAX_TRAIN_SHARDS", 2)
    args = bench.parse_args(dict(data_dir=tmp_path, download_only=True, batch_tokens=20,
                                 val_tokens=28, seq_len=4, steps=3))
    with pytest.raises(ValueError, match="Only 2 complete"):
        bench.run(args)
    assert len(downloads) == 3
    (tmp_path / "fineweb_train_000001.bin").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="header"):
        bench.run(args)
    assert len(downloads) == 3


def test_device_selection(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert bench.select_device("auto").type == "cuda"
    assert bench.select_dtype("auto", torch.device("cuda")) == torch.bfloat16
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert bench.select_device("auto").type == "mps"
    assert bench.select_dtype("auto", torch.device("mps")) == torch.float32
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert bench.select_device("auto").type == "cpu"
    for name in ("mps", "cuda"):
        with pytest.raises(ValueError, match="unavailable"):
            bench.select_device(name)
    with pytest.raises(ValueError, match="BF16"):
        bench.select_dtype("bfloat16", torch.device("mps"))


@pytest.mark.parametrize("argv", [
    ["--hyperball"], ["--hyperball", "--initialization", "soap_h", "--optimizer", "muon"],
    ["--gnome-head", "--optimizer", "gnome_fisher"], ["--gnome-head", "--hyperball-lr-steps", "1"],
    ["--head-uses-hidden-schedule"],
    ["--aux-lr-steps", "3125"], ["--gnome-head", "--steps", "3000", "--aux-lr-steps", "2999"],
    ["--anchor-gnome-lr", "--gnome-head", "--head-uses-hidden-schedule"],
    ["--gnome-head", "--hyperball", "--initialization", "soap_h", "--optimizer", "soap_h"],
    ["--hyperball-lr", "nan"], ["--hyperball-lr", "0"], ["--initialization", "unknown"],
    ["--batch-tokens", "13"], ["--seq-len", "0"], ["--synthetic"],
    ["--head-dim", "127"], ["--steps", "0"], ["--val-every", "0"],
    ["--microbatch-size", "0"], ["--download-only", "--download-shards", "0"],
    ["--optimizer", "gnome_hutchinson", "--aux-microbatch-size", "0"],
    ["--optimizer", "gnome_hutchinson", "--aux-vocab-chunk-size", "-1"],
    ["--optimizer", "gnome_fisher", "--aux-vocab-chunk-size", "8"],
    ["--preset", "dev", "--synthetic", "--download-only"], ["--download-shards", "104"],
    ["--beta1", "nan"], ["--lr", "inf"], ["--cooldown-frac", "1.1"],
    ["--head-init-std", "-0.02"], ["--head-init-std", "nan"],
    ["--min-lr-frac", "-0.1"], ["--min-lr-frac", "1.1"],
    ["--min-lr-frac", "nan"], ["--min-lr-frac", "inf"], ["--lr-schedule", "unknown"],
])
def test_invalid_arguments(argv):
    with pytest.raises(SystemExit):
        bench.parse_args(config_overrides(bench, argv))
