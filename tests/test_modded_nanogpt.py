from config_helpers import config_overrides

import ast
from copy import deepcopy
import json
import math
from pathlib import Path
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


@pytest.mark.parametrize("optimizer", ["gnome_hutchinson", "gnome_fisher"])
def test_gnome_h_updates_hidden_weights_preserving_each_norm(optimizer):
    torch.manual_seed(42)
    args = tiny_args(optimizer, "--initialization", "soap_h", "--hyperball")
    model = GPT(32, 1, 16, 8, initialization=args.initialization)
    opts = bench.build_optimizers(model, args, torch.device("cpu"))
    adamw, gnome = opts
    hidden, = gnome.param_groups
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


def test_gnome_h_matches_soaph_run1_schedule_and_groups():
    config = Path(bench.__file__).parents[1] / "configs/transformers/modded_nanogpt_gnome_h.py"
    args = bench.parse_args(["--config", str(config)])
    assert args.hyperball and args.initialization == "soap_h" and args.hyperball_lr == 0.018
    assert (args.steps, args.seed, args.microbatch_size) == (3125, 1, 64)
    assert args.compile and args.dtype == "bfloat16" and not args.fp32_embedding
    assert all(getattr(args, key) == value for key, value in bench.REFERENCE.items())
    model = GPT(32, 1, 16, 8, initialization=args.initialization)
    opts = bench.build_optimizers(model, args, torch.device("cpu"))
    adamw, gnome = opts
    for group in adamw.param_groups:
        assert group["betas"] == (0.8, 0.95)
        assert group["eps"] == 1e-10 and group["weight_decay"] == 0
    hidden, = gnome.param_groups
    assert hidden["precondition_frequency"] == 1
    assert hidden["shampoo_beta"] == 0.9 and hidden["betas"] == (0.9, 0.99)
    assert hidden["use_soap_basis"] is False
    for step in range(3125):
        rates = bench.set_learning_rates(opts, args, step)
        scale = 1.0 if step < 1875 else (1 - step / 3125) / 0.4
        assert [group["lr"] for group in adamw.param_groups] == [
            lr * scale for lr in (0.3, 1/320, 0.01)]
        assert hidden["lr"] == rates["hyperball_lr"] == 0.018 * (1 - step/3200)**1.25


@pytest.mark.parametrize("use_soap_basis", [True, False])
def test_gnome_h_shared_backward_preserves_adamw_sums_and_hidden_means(monkeypatch, use_soap_basis):
    from experiments.configs.transformers.modded_nanogpt_gnome_h import CONFIG

    torch.manual_seed(42)
    args = bench.parse_args(dict(CONFIG, microbatch_size=2, aux_batch_size=2,
                                 use_soap_basis=use_soap_basis))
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
    for p, q in zip(opts[1].param_groups[0]["params"], ref_hidden.param_groups[0]["params"]):
        main, surrogate = gradients[p]
        torch.testing.assert_close(main, q.grad / y.numel())
        basis = main if use_soap_basis else surrogate
        torch.testing.assert_close(opts[1].state[p]["GG"][0], 0.1 * (basis @ basis.T))
    assert all(p.grad is None for p in model.parameters())


def test_gnome_h_config_logs_and_schedule(tmp_path):
    from experiments.configs.transformers.modded_nanogpt_gnome_h import CONFIG

    args = bench.parse_args(dict(CONFIG, device="cpu", dtype="float32", compile=False,
                                 preset="dev", synthetic=True, steps=4, n_layer=1, n_embd=16,
                                 head_dim=8, runs_dir=tmp_path, save_checkpoint=True))
    records = [json.loads(line) for line in bench.run(args).read_text().splitlines()]
    hp = records[0]["hyperparameters"]
    assert hp["hyperball"] and hp["initialization"] == "soap_h"
    assert hp["residual_init_std"] is None and not hp["reference_initialization_matches"]
    assert hp["aux_optimizer"] == "adamw" and hp["aux_gradient_reduction"] == "sum"
    assert [r["step"] for r in records if r["type"] == "val"] == [0, 4]
    train = [r["metrics"] for r in records if r["type"] == "train"]
    assert train[0]["hyperball_lr"] == args.hyperball_lr
    assert train[-1]["hyperball_lr"] == pytest.approx(0.018 * (1 - 3/3200)**1.25)
    assert train[-1]["embed_lr"] == pytest.approx(0.3 * 0.25 / 0.4)
    checkpoint = torch.load(records[-1]["checkpoint"], weights_only=True)
    adamw, gnome = checkpoint["optimizers"]
    hidden, = gnome["param_groups"]
    assert hidden["hyperball"] and len(adamw["param_groups"]) == 3
    assert hidden["lr"] == train[-1]["hyperball_lr"]


def test_all_gnome_preset_splits_hyperball_and_ordinary_settings():
    config = Path(bench.__file__).parents[1] / "configs/transformers/modded_nanogpt_gnome_h_all.py"
    args = bench.parse_args(["--config", str(config)])
    assert args.hyperball_aux_optimizer == "gnome" and args.fp32_embedding
    assert args.log_every == 1
    assert args.hyperball_eps == args.eps == 1e-18
    assert args.hyperball_precondition_frequency == args.precondition_frequency == 1
    assert args.hyperball_shampoo_beta == args.shampoo_beta == 0.99
    assert (args.hyperball_beta1, args.hyperball_beta2) == (0.9, 0.99)
    assert not args.hyperball_use_soap_basis
    args = bench.parse_args(dict(vars(args), hyperball_beta1=0.8, hyperball_beta2=0.97,
                                 hyperball_shampoo_beta=0.9,
                                 hyperball_eps=1e-8, eps=1e-12, precondition_frequency=5,
                                 hyperball_trust_region=0.25, use_soap_basis=True,
                                 hyperball_max_precond_dim=32, trust_region=0))
    model = GPT(32, 1, 16, 8, initialization=args.initialization)
    opt, = bench.build_optimizers(model, args, torch.device("cpu"))
    assert isinstance(opt, bench.Gnome)
    hidden, other = opt.param_groups
    matrices = {p for p in model.blocks.parameters() if p.ndim == 2}
    assert set(hidden["params"]) == matrices
    assert set(other["params"]) == set(model.parameters()) - matrices
    assert hidden["hyperball"] and not other["hyperball"]
    assert hidden["betas"] == (0.8, 0.97) and other["betas"] == (0.9, 0.99)
    assert hidden["trust_radius"] == 0.25 and other["trust_radius"] is None
    assert hidden["weight_decay"] == 0 and other["weight_decay"] == 0.01
    assert hidden["precondition_frequency"] == 1 and other["precondition_frequency"] == 5
    assert hidden["max_precond_dim"] == 32 and other["max_precond_dim"] == 4096
    assert hidden["shampoo_beta"] == 0.9 and other["shampoo_beta"] == 0.99
    assert hidden["eps"] == 1e-8 and other["eps"] == 1e-12
    assert not hidden["use_soap_basis"] and other["use_soap_basis"]
    for step in (0, 125, 2500, 3124):
        rates = bench.set_learning_rates([opt], args, step)
        assert rates["hyperball_lr"] == hidden["lr"] == 0.018 * (1 - step / 3200)**1.25
        assert rates["lr"] == other["lr"] == 0.002 * min(1, (1 - step / 3125) / 0.4)


def test_all_gnome_shared_curvature_and_checkpoint(tmp_path, monkeypatch):
    from experiments.configs.transformers.modded_nanogpt_gnome_h_all import CONFIG

    args = bench.parse_args(dict(CONFIG, device="cpu", dtype="float32", compile=False,
                                 preset="dev", synthetic=True, steps=5, n_layer=1, n_embd=16,
                                 head_dim=8, microbatch_size=2, runs_dir=tmp_path, save_checkpoint=True))
    calls = []
    original = bench.Gnome._build_surrogate

    def count_surrogate(self, *args, **kwargs):
        calls.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(bench.Gnome, "_build_surrogate", count_surrogate)
    records = [json.loads(line) for line in bench.run(args).read_text().splitlines()]
    assert len(calls) == args.steps and len(set(calls)) == 1
    hp = records[0]["hyperparameters"]
    assert hp["aux_optimizer"] == "gnome" and hp["aux_gradient_reduction"] == "token_mean"
    train = [r["metrics"] for r in records if r["type"] == "train"]
    assert train[0]["lr"] == 0.002 and train[0]["hyperball_lr"] == 0.018
    checkpoint = torch.load(records[-1]["checkpoint"], weights_only=True)
    saved, = checkpoint["optimizers"]
    hidden, other = saved["param_groups"]
    assert hidden["hyperball"] and not other["hyperball"]
    assert all("gnd_m" in state for state in saved["state"].values())
    torch.manual_seed(args.seed)
    initial = GPT(args.vocab_size, 1, 16, 8, initialization="soap_h")
    for name, p in initial.named_parameters():
        trained = checkpoint["model"][name]
        if name.startswith("blocks.") and p.ndim == 2:
            torch.testing.assert_close(trained.norm(), p.norm())
            assert not torch.equal(trained, p)
        elif name in ("proj.weight", "embed.weight", "norm2.gains", "proj.bias"):
            assert not torch.equal(trained, p)


@pytest.mark.parametrize("setting", [
    {"hyperball_beta1": 1}, {"hyperball_beta2": -0.01}, {"hyperball_trust_region": -1},
    {"hyperball_shampoo_beta": 1}, {"hyperball_eps": 0}, {"hyperball_precondition_frequency": 0},
    {"hyperball_lr_pow": 0}, {"hyperball_max_precond_dim": 0}, {"hyperball_aux_optimizer": "adam"},
])
def test_all_gnome_rejects_invalid_settings(setting):
    from experiments.configs.transformers.modded_nanogpt_gnome_h_all import CONFIG

    with pytest.raises(SystemExit):
        bench.parse_args({**CONFIG, **setting})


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
    ["--hyperball-lr", "nan"], ["--hyperball-lr", "0"], ["--initialization", "unknown"],
    ["--batch-tokens", "13"], ["--seq-len", "0"], ["--synthetic"],
    ["--head-dim", "127"], ["--steps", "0"], ["--val-every", "0"],
    ["--microbatch-size", "0"], ["--download-only", "--download-shards", "0"],
    ["--preset", "dev", "--synthetic", "--download-only"], ["--download-shards", "104"],
    ["--beta1", "nan"], ["--lr", "inf"], ["--cooldown-frac", "1.1"],
    ["--head-init-std", "-0.02"], ["--head-init-std", "nan"],
    ["--min-lr-frac", "-0.1"], ["--min-lr-frac", "1.1"],
    ["--min-lr-frac", "nan"], ["--min-lr-frac", "inf"], ["--lr-schedule", "unknown"],
])
def test_invalid_arguments(argv):
    with pytest.raises(SystemExit):
        bench.parse_args(config_overrides(bench, argv))
