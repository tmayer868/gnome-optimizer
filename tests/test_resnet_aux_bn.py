import pytest
import torch

from experiments.resnets import cifar100, cifar_rotation, grating_freq, utkface


@pytest.mark.parametrize("experiment, optimizer", [
    (cifar100, "gnome_fisher"),
    (cifar100, "gnome_hutchinson"),
    (cifar_rotation, "gnome"),
    (grating_freq, "gnome"),
    (utkface, "gnome"),
])
def test_only_main_batch_updates_bn(experiment, optimizer, monkeypatch, tmp_path):
    args = experiment.parse_args([])
    args.optimizer = optimizer
    args.model, args.norm = "resnet8", "bn"
    args.epochs, args.batch_size = 1, 12
    if experiment is cifar100:
        args.aux_batch_size = 10
    args.runs_dir = str(tmp_path)
    monkeypatch.setattr(experiment, "parse_args", lambda: args)
    monkeypatch.setattr(experiment, "pick_device", lambda: torch.device("cpu"))

    train, val = torch.randn(12, 3, 32, 32), torch.randn(2, 3, 32, 32)
    if experiment is utkface:
        monkeypatch.setattr(experiment, "load_utkface_data", lambda **kwargs: (
            train, torch.randn(12, 1), val, torch.randn(2, 1),
        ))
    elif experiment is cifar100:
        monkeypatch.setattr(experiment, "load_cifar100_tensors", lambda: (
            train, torch.arange(12), val, torch.arange(2),
        ))
    else:
        monkeypatch.setattr(experiment, "load_cifar100_tensors", lambda: (train, val))

    model = experiment.build_model(args.model, 100 if experiment is cifar100 else 1, args.norm)
    monkeypatch.setattr(experiment, "build_model", lambda *a, **kw: model)
    batches = []
    model.register_forward_pre_hook(
        lambda module, inputs: batches.append(len(inputs[0])) if module.training else None
    )
    experiment.main()

    assert batches == [12, 10]
    for layer in model.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            assert layer.track_running_stats
            assert layer.num_batches_tracked.item() == 1
