"""Validation snapshots for branching a single-device Modded NanoGPT run."""

import torch


def save_checkpoint(path, *, run_id, step, val_loss, training_seconds, config,
                    model, optimizers, train, auxiliary_rng, device):
    snapshot = dict(
        version=1, run_id=run_id, step=step, val_loss=val_loss,
        training_seconds=training_seconds, config=config,
        model=model.state_dict(), optimizers=[opt.state_dict() for opt in optimizers],
        train=train.state_dict(), auxiliary_rng=auxiliary_rng.get_state(),
        cpu_rng=torch.get_rng_state(),
    )
    if device.type == "cuda":
        snapshot["device_rng"] = torch.cuda.get_rng_state(device)
    elif device.type == "mps":
        snapshot["device_rng"] = torch.mps.get_rng_state()

    # A failed or interrupted write must leave the previous snapshot usable.
    pending = path.with_suffix(".pt.tmp")
    try:
        torch.save(snapshot, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _restore_optimizer(opt, saved):
    # load_state_dict usually replaces the configured hyperparameters. Keep
    # the new groups, including initial_lr, while restoring moments and counters.
    groups = opt.state_dict()["param_groups"]
    if [g["params"] for g in groups] != [g["params"] for g in saved["param_groups"]]:
        raise ValueError("Checkpoint optimizer parameter groups differ")
    opt.load_state_dict({**saved, "param_groups": groups})
    for group, ids, previous in zip(opt.param_groups, groups, saved["param_groups"]):
        for param, index in zip(group["params"], ids["params"]):
            state = opt.state.get(param)
            if not state:
                continue
            # Recover the history of older fixed-beta GNOME runs before the
            # resumed schedule can change the decay used for bias correction.
            if "grad_m" in state and "beta_products" not in state:
                state["beta_products"] = tuple(b ** state["step"] for b in previous["betas"])
            # Gnome and SOAP also cache these options in per-parameter state.
            for key in ("shampoo_beta", "precondition_frequency"):
                if key in state:
                    state[key] = group[key]
            # PyTorch casts floating optimizer state to the parameter dtype.
            # Preserve FP32 factors for a BF16 embedding in all-Gnome runs.
            if param.dtype != torch.float32:
                for key in ("GG", "Q"):
                    if key in state:
                        state[key] = [v.to(param.device) if torch.is_tensor(v) else v
                                      for v in saved["state"][index][key]]


def restore_checkpoint(path, *, config, model, optimizers, train, auxiliary_rng, device):
    # Loading to host first avoids a second GPU copy of the model and optimizer.
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("version") != 1:
        raise ValueError("Resume requires a validation checkpoint with stream and RNG state")
    previous = saved["config"]
    if config.get("gnome_head", False) != previous.get("gnome_head", False):
        raise ValueError("Checkpoint output optimizer differs (gnome_head). Start a fresh run or "
                         "resume with the original output optimizer.")
    fixed = ("optimizer", "hyperball", "max_precond_dim", "vocab_size", "n_layer",
             "n_embd", "head_dim", "seq_len", "batch_tokens", "val_tokens", "synthetic",
             "seed", "initialization", "fp32_embedding", "compute_dtype", "device")
    changed = [k for k in fixed if config[k] != previous[k]]
    if changed:
        raise ValueError(f"Incompatible checkpoint settings: {', '.join(changed)}")
    if not 0 <= saved["step"] < config["steps"]:
        raise ValueError("Set steps to a total greater than the checkpoint step")
    if len(saved["optimizers"]) != len(optimizers):
        raise ValueError("Checkpoint optimizer count differs")
    if config.get("anchor_gnome_lr"):
        if not previous.get("head_uses_hidden_schedule"):
            raise ValueError("Anchored decay requires a checkpoint with a shared GNOME head schedule")
        # Keep the original anchor across restarts of an already branched run.
        anchor = previous.get("gnome_lr_anchor")
        if (anchor is None or previous["lr_pow"] != config["lr_pow"]
                or previous["hyperball_lr_steps"] != config["hyperball_lr_steps"]):
            hidden, head = saved["optimizers"][1]["param_groups"]
            anchor = dict(step=saved["step"], hidden_lr=hidden["lr"], head_lr=head["lr"])
        config["gnome_lr_anchor"] = anchor
    train.load_state_dict(saved["train"])
    model.load_state_dict(saved["model"])
    for opt, state in zip(optimizers, saved["optimizers"]):
        _restore_optimizer(opt, state)
    auxiliary_rng.set_state(saved["auxiliary_rng"])
    torch.set_rng_state(saved["cpu_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(saved["device_rng"], device)
    elif device.type == "mps":
        torch.mps.set_rng_state(saved["device_rng"])
    config.update(parent_run_id=saved["run_id"], resume_step=saved["step"],
                  resume_val_loss=saved["val_loss"])
    return saved["step"], saved["training_seconds"]
