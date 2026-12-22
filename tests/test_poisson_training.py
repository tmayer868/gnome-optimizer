from config_helpers import config_overrides

import json
import math

import pytest
import torch

from experiments.pinns import poisson_pinn as poisson


@pytest.fixture(autouse=True)
def double_cpu():
    dtype, threads = torch.get_default_dtype(), torch.get_num_threads()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    yield
    torch.set_default_dtype(dtype)
    torch.set_num_threads(threads)


@pytest.mark.parametrize("optimizer", ["gnome", "soap", "adamw"])
def test_existing_optimizers_still_train_and_evaluate_final_step(tmp_path, monkeypatch, optimizer):
    monkeypatch.setattr(poisson, "pick_device", lambda: torch.device("cpu"))
    args = poisson.parse_args(config_overrides(poisson, [
        "--optimizer", optimizer, "--hidden", "3", "--depth", "2", "--steps", "2",
        "--n-pde", "5", "--n-bc-per-edge", "2", "--log-every", "0",
        "--runs-dir", str(tmp_path), "--quiet",
    ]))
    with open(poisson.train(args)) as f:
        records = [json.loads(line) for line in f]
    assert records[-1]["completed"] and math.isfinite(records[-1]["final_rel_l2"])


@pytest.mark.parametrize("optimizer", ["gnome", "soap", "adamw"])
@pytest.mark.parametrize("fixed", [False, True])
def test_fixed_dataset_across_optimizers(tmp_path, monkeypatch, optimizer, fixed):
    monkeypatch.setattr(poisson, "pick_device", lambda: torch.device("cpu"))
    reference = poisson.poisson_reference
    monkeypatch.setattr(poisson, "poisson_reference", lambda: reference(9, 8))
    training, validation = [], []
    original_residual, original_terms = poisson.stacked_residuals, poisson.term_losses

    def capture(points):
        training.append(tuple(t.detach().clone() for t in points))

    def residual(model, batch):
        capture(batch)
        return original_residual(model, batch)

    def terms(model, batch):
        validation.append(tuple(t.detach().clone() for t in batch))
        return original_terms(model, batch)

    monkeypatch.setattr(poisson, "stacked_residuals", residual)
    monkeypatch.setattr(poisson, "term_losses", terms)
    args = poisson.parse_args(config_overrides(poisson, [
        "--optimizer", optimizer, "--hidden", "3", "--depth", "2", "--steps", "3",
        "--n-pde", "5", "--n-bc-per-edge", "2", "--aux-frac", "0.4",
        "--warmup-steps", "0", "--log-every", "1", "--runs-dir", str(tmp_path), "--quiet",
    ] + (["--fixed-dataset"] if fixed else [])))
    with open(poisson.train(args)) as f:
        records = [json.loads(line) for line in f]
    # Identify main/aux batches by size, independently of Gnome closure order.
    main = [b for b in training if len(b[0]) == 5]
    aux = [b for b in training if len(b[0]) == 2]
    assert len(main) == 3
    for a, b in zip(main, main[1:]):
        assert all(torch.equal(x, y) for x, y in zip(a, b)) == fixed
    if optimizer == "gnome":
        assert len(aux) == 3
        assert any(not all(torch.equal(x, y) for x, y in zip(aux[0], b)) for b in aux[1:])
        for subset, parent in zip(aux, main):
            sub_xy = torch.cat(subset[:2], 1)
            main_xy = torch.cat(parent[:2], 1)
            membership = (sub_xy[:, None] == main_xy[None]).all(-1).any(-1)
            assert membership.all() if fixed else not membership.any()
            if fixed:
                for edge in range(4):
                    point = torch.cat(subset[2:], 1)[edge:edge+1]
                    candidates = torch.cat(parent[2:], 1)[2*edge:2*(edge+1)]
                    assert (point == candidates).all(-1).any()
    else:
        assert not aux
    assert len(validation) == 3
    assert not torch.equal(validation[0][0], main[0][0])
    assert not torch.equal(validation[0][0], validation[1][0])
    config = records[0]["hyperparameters"]
    assert config["fixed_dataset"] == fixed
    assert config["sampling"] == ("fixed" if fixed else "resample_each_step")
    assert config["aux_sampling"] == (("subsample_fixed_main_each_step" if fixed else "resample_each_step") if optimizer == "gnome" else None)
    assert records[-1]["completed"] and math.isfinite(records[-1]["final_rel_l2"])


@pytest.mark.parametrize("n_pde,n_edge", [(1, 1), (4, 2), (9, 5)])
def test_aux_subsets_preserve_pairs_edges_and_main_data(n_pde, n_edge):
    main = poisson.sample_batch(9, 5, torch.device("cpu"))
    saved = tuple(t.clone() for t in main)
    aux = poisson.sample_aux_from_batch(main, n_pde, n_edge)
    groups = [(torch.cat(main[:2], 1), torch.cat(aux[:2], 1), n_pde)]
    boundary, subset = torch.cat(main[2:], 1), torch.cat(aux[2:], 1)
    groups += [(boundary[i*5:(i+1)*5], subset[i*n_edge:(i+1)*n_edge], n_edge) for i in range(4)]
    for parent, child, count in groups:
        assert child.shape == (count, 2)
        assert torch.unique(child, dim=0).shape[0] == count
        assert (child[:, None] == parent[None]).all(-1).any(-1).all()
        if len(parent) == count:
            assert (parent[:, None] == child[None]).all(-1).any(-1).all()
    for before, after in zip(saved, main):
        torch.testing.assert_close(before, after, rtol=0, atol=0)


@pytest.mark.parametrize("fraction", ["0", "-0.1", "1.1", "nan", "inf"])
def test_invalid_fixed_aux_fraction(fraction):
    with pytest.raises(SystemExit):
        poisson.parse_args(config_overrides(poisson, ["--optimizer", "gnome", "--fixed-dataset", "--aux-frac", fraction]))
