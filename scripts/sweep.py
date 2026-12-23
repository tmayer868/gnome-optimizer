#!/usr/bin/env python3
"""Preview or execute a matrix of checked-in experiment presets."""

import argparse
import hashlib
import importlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

def grid(experiment: str, **params) -> list[dict]:
    """Expand a cartesian-product grid into a list of run dicts.

    Any keyword whose value is a ``list``/``tuple`` is **swept**; scalar
    keywords are held **fixed** across every generated run. Returns a plain
    list of run dicts (each with ``"experiment"`` set), so grids can be
    concatenated with ``+`` or mixed with hand-written dicts.

        grid("poisson_pinn", optimizer="gnome", steps=70000,
             lr=[1e-4, 1e-3], eps=[1e-20, 1e-16])
        # -> 4 runs (lr × eps), all with optimizer=gnome, steps=70000
    """
    fixed = {k: v for k, v in params.items() if not isinstance(v, (list, tuple))}
    swept = {k: list(v) for k, v in params.items() if isinstance(v, (list, tuple))}
    keys = list(swept)
    runs = []
    for combo in itertools.product(*(swept[k] for k in keys)):
        runs.append({"experiment": experiment, **fixed, **dict(zip(keys, combo))})
    return runs

# ----------------------------------------------------------------------
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

# Exit code an experiment uses to signal "training diverged" (see
# experiments/common/divergence.py). An expected sweep outcome — reported
# separately from unexpected failures.
DIVERGED_EXIT = 3

EXPERIMENT_PACKAGES = {
    "operators": {"airfoil_dseno", "pipe_dseno", "darcy_fno"},
    "pinns": {
        "allen_cahn_pinn",
        "burgers2d_pinn",
        "burgers_pinn",
        "convection_pinn",
        "fokker_planck9d_pinn",
        "generate_allen_cahn_reference",
        "heat2d_pinn",
        "heat5d_pinn",
        "heat_6d",
        "helmholtz_pinn",
        "kdv_pinn",
        "ks_pinn",
        "lid_driven_cavity_pinn",
        "navier_stokes_pinn",
        "poisson5d_pinn",
        "poisson_pinn",
        "reaction_pinn",
        "wave_pinn",
    },
    "resnets": {"cifar100", "cifar_rotation", "cub200", "grating_freq", "utkface"},
    "transformers": {"wikitext_gpt", "modded_nanogpt", "cub200_vit"},
    "tabular": {"covertype", "otto"},
}

def experiment_module(experiment: str) -> str:
    """Resolve a sweep experiment leaf name to its importable module path."""
    if "." in experiment:
        return f"experiments.{experiment}"
    for package, names in EXPERIMENT_PACKAGES.items():
        if experiment in names:
            return f"experiments.{package}.{experiment}"
    return f"experiments.{experiment}"

def build_cmd(run: dict, config_path: Path) -> list[str]:
    """Launch an experiment with its materialized Python config."""
    return [sys.executable, "-u", "-m", experiment_module(run["experiment"]),
            "--config", str(config_path)]

def run_config(run: dict) -> dict:
    from experiments.common.config import load_config_dict, merge_config_overrides

    if "experiment" not in run:
        raise ValueError(f"run is missing the required 'experiment' key: {run}")
    module = experiment_module(run["experiment"])
    default = Path(REPO) / "experiments" / "configs" / Path(*module.split(".")[1:]).with_suffix(".py")
    config = load_config_dict(run.get("config", default))

    return merge_config_overrides(
        config, {key: value for key, value in run.items() if key not in ("experiment", "config")},
        flat_optimizer_overrides=module.startswith(("experiments.pinns.", "experiments.operators.")),
    )


def config_id(config):
    """Group seeds of one exact preset, excluding only seed and output path."""
    settings = {k: v for k, v in config.items() if k not in ("seed", "runs_dir")}
    encoded = json.dumps(settings, default=str, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def plan(suite, experiments, optimizers, seeds):
    names = EXPERIMENT_PACKAGES[suite] - {"generate_allen_cahn_reference"}
    for name in experiments or sorted(names):
        if name not in names:
            raise ValueError(f"{name} is not a training experiment in {suite}")
        module = importlib.import_module(experiment_module(name))
        defaults = run_config({"experiment": name})
        for optimizer in optimizers or defaults["optimizers"]:
            for seed in seeds:
                run = dict(experiment=name, optimizer=optimizer, seed=seed)
                config = run_config(run)
                module.parse_args(config)
                method = optimizer
                if optimizer == "soap+ssbroyden" and not config["optimizers"][optimizer]["soap_steps"]:
                    method = "ssbroyden"
                yield dict(**run, method=method, config_id=config_id(config)), config


def execute(root, jobs):
    from experiments.common.config import write_config

    root.mkdir(parents=True, exist_ok=False)
    manifest = []
    for index, (entry, config) in enumerate(jobs, 1):
        folder = root / f"{index:04d}"
        config["runs_dir"] = str(folder / "runs")
        path = write_config(folder / "config.py", config)
        manifest.append(dict(**entry, config=str(path.relative_to(root)),
                             snapshot_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             steps=config["steps"], returncode=None))

    def save():
        temp = root / "manifest.tmp"
        temp.write_text(json.dumps(manifest, indent=2) + "\n")
        temp.replace(root / "manifest.json")

    save()
    print(f"Sweep directory {root}", flush=True)
    for entry in manifest:
        cmd = build_cmd(entry, root / entry["config"])
        print(" ".join(cmd), flush=True)
        entry["returncode"] = subprocess.call(cmd, cwd=REPO)
        save()
    return int(any(job["returncode"] not in (0, DIVERGED_EXIT) for job in manifest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["pinns", "operators"], default="pinns")
    parser.add_argument("--experiments", nargs="+")
    parser.add_argument("--optimizers", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Launch the validated sweep")
    mode.add_argument("-n", "--dry-run", action="store_true", help="Preview only (default)")
    args = parser.parse_args()
    for values in (args.seeds, args.optimizers, args.experiments):
        if values and len(values) != len(set(values)):
            parser.error("Duplicate seeds, optimizers or experiments would repeat runs")
    try:
        jobs = list(plan(args.suite, args.experiments, args.optimizers, args.seeds))
    except ValueError as error:
        parser.error(str(error))
    for entry, _ in jobs:
        print(entry["experiment"], entry["method"], "seed", entry["seed"], entry["config_id"][:12])
    print(f"{len(jobs)} runs")
    if args.execute:
        root = args.output or Path(REPO) / "runs" / "sweeps" / str(time.time_ns())
        return execute(root.resolve(), jobs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
