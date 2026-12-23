#!/usr/bin/env python3
"""Extract minimum recorded relative L2 by PINN experiment and optimizer.

Usage: python3 scripts/summarize_pinn_runs.py --runs-dir runs

Scans JSONL logs recursively, using metadata (not folder names) for grouping.
Only experiments with an existing top-level directory under runs-dir qualify;
leftover verification logs cannot bring back a deleted experiment.
Includes unfinished runs and all configurations/seeds by default. Each exact
rel_l2 metric is kept separate; best_/final_ summary fields map to that metric.
Outputs a Markdown report and JSON with winning files, steps, and metadata.
Uses only the Python standard library.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path


def is_pinn(experiment: str) -> bool:
    return "pinn" in experiment or experiment in {
        "heat_6d", "allen_cahn_jaxpi", "burgers_jaxpi", "ginzburg_landau",
    }


def metric_name(key: str) -> str | None:
    for prefix in ("best_", "final_"):
        if key.startswith(prefix):
            key = key[len(prefix):]
            break
    return key if key == "rel_l2" or key.startswith("rel_l2_") else None


def read_run(path: Path, stats: Counter, active_experiments: set[str]) -> dict | None:
    with path.open() as stream:
        # RunLogger starts every run with a single metadata record.
        first = next((line for line in stream if line.strip()), "")
        try:
            meta = json.loads(first)
        except ValueError:
            stats["invalid_headers"] += 1
            return None
        if not isinstance(meta, dict) or meta.get("type") != "meta":
            stats["non_run_files"] += 1
            return None
        if not is_pinn(meta.get("experiment", "")):
            stats["non_pinn_runs"] += 1
            return None
        if meta["experiment"] not in active_experiments:
            stats["excluded_missing_experiment_directory"] += 1
            return None
        if not meta.get("optimizer"):
            stats["missing_optimizer"] += 1
            return None
        stats["pinn_runs"] += 1
        best = {}
        completed = False
        for line_number, line in enumerate(stream, 2):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                stats["malformed_lines"] += 1
                continue
            if not isinstance(record, dict):
                stats["malformed_lines"] += 1
                continue
            if record.get("type") == "end":
                completed = record.get("completed") is True
            metrics = record.get("metrics") or {}
            sources = [("metrics", metrics)] if isinstance(metrics, dict) else []
            if record.get("type") == "end":
                sources.append(("summary", record))
            for source, values in sources:
                for key, value in values.items():
                    metric = metric_name(key)
                    if metric is None:
                        continue
                    if (isinstance(value, bool) or not isinstance(value, (float, int))
                            or not math.isfinite(value) or value < 0):
                        stats["invalid_metric_values"] += 1
                        continue
                    if metric not in best or value < best[metric]["value"]:
                        best[metric] = {
                            "value": value, "step": record.get("step"),
                            "line": line_number, "event": record.get("type"),
                            "field": f"{source}.{key}",
                        }
    return {"path": str(path), "meta": meta, "completed": completed, "best": best}


def summarize(root: Path, completed_only: bool) -> dict:
    stats = Counter()
    groups = {}
    active_experiments = {path.name for path in root.iterdir() if path.is_dir()}
    for path in sorted(root.rglob("*.jsonl")):
        stats["jsonl_files"] += 1
        if path.name.endswith(".diag.jsonl"):
            stats["diagnostic_files"] += 1
            continue
        run = read_run(path, stats, active_experiments)
        if run is None:
            continue
        if completed_only and not run["completed"]:
            stats["excluded_unfinished_runs"] += 1
            continue
        meta = run["meta"]
        group = groups.setdefault((meta["experiment"], meta["optimizer"]), {
            "experiment": meta["experiment"], "optimizer": meta["optimizer"],
            "runs": 0, "completed_runs": 0, "runs_with_rel_l2": 0,
            "best": {},
        })
        group["runs"] += 1
        group["completed_runs"] += int(run["completed"])
        group["runs_with_rel_l2"] += int("rel_l2" in run["best"])
        for metric, observation in run["best"].items():
            previous = group["best"].get(metric)
            if previous is None or observation["value"] < previous["value"]:
                group["best"][metric] = {
                    **observation, "path": run["path"],
                    "completed": run["completed"], "metadata": meta,
                }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runs_dir": str(root), "completed_only": completed_only,
        "stats": dict(stats), "groups": [groups[key] for key in sorted(groups)],
    }


def markdown(report: dict, destination: Path) -> str:
    groups = report["groups"]
    experiments = sorted({g["experiment"] for g in groups})
    optimizers = sorted({g["optimizer"] for g in groups})
    lookup = {(g["experiment"], g["optimizer"]): g for g in groups}
    lines = [
        "# Best recorded PINN relative L2", "",
        f"Generated: {report['generated_at']}", "",
        f"Scanned {report['stats'].get('pinn_runs', 0):,} PINN run logs; "
        f"{len(experiments)} experiments, {len(groups)} experiment/optimizer groups.", "",
        "Minimum finite nonnegative value over all logged steps, seeds, and configurations. "
        + ("Only explicitly completed runs included." if report["completed_only"] else
           "Unfinished/interrupted runs are included."), "",
        "Groups use experiment and optimizer metadata. JAX/JAXPI experiments remain separate. "
        "Only experiments with an existing top-level directory under the runs directory "
        "are included, even when nested verification logs for deleted experiments remain. "
        "Configurations and reference solutions can differ between runs; these are historical "
        "minima, not a comparison under matched settings.", "",
        "The main table uses exactly `rel_l2` (including `best_rel_l2`/`final_rel_l2` "
        "end summaries). Component and alternate-reference metrics are kept separate. "
        "An em dash means no run; N/A means runs exist but no finite `rel_l2` was logged.", "",
        "| Experiment | " + " | ".join(optimizers) + " |",
        "| --- | " + " | ".join("---:" for _ in optimizers) + " |",
    ]
    for experiment in experiments:
        cells = []
        for optimizer in optimizers:
            group = lookup.get((experiment, optimizer))
            best = group["best"].get("rel_l2") if group else None
            cells.append(f"{best['value']:.6e}" if best else ("N/A" if group else "—"))
        lines.append(f"| {experiment} | " + " | ".join(cells) + " |")
    lines += ["", "## Winning observations", "",
              "Counts include runs without a finite metric. Component/alternate-metric minima "
              "are independent and can come from different steps or runs. "
              "A missing step means the minimum comes only from an end summary. "
              "The JSON companion contains full precision values and winning run metadata.", "",
              "| Experiment | Optimizer | Metric | Best | Step | Completed | Runs | Source |",
              "| --- | --- | --- | ---: | ---: | --- | ---: | --- |"]
    import os
    for group in groups:
        for metric, best in sorted(group["best"].items()):
            path = Path(best["path"])
            relative = Path(os.path.relpath(path.resolve(), destination.parent.resolve())).as_posix()
            source = f"[{path.name}]({relative}) (line {best['line']})"
            lines.append(
                f"| {group['experiment']} | {group['optimizer']} | {metric} | "
                f"{best['value']:.9e} | {best['step'] if best['step'] is not None else '—'} | "
                f"{'yes' if best['completed'] else 'no'} | {group['runs']} | {source} |"
            )
    lines += ["", "## Scan statistics", "", "```json",
              json.dumps(report["stats"], indent=2), "```", ""]
    return "\n".join(lines)


def json_safe(value):
    """Preserve non-finite metadata as strings while writing valid JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--output-prefix", type=Path,
                        help="Default: <runs-dir>/pinn_best_rel_l2")
    parser.add_argument("--completed-only", action="store_true")
    args = parser.parse_args()
    if not args.runs_dir.is_dir():
        parser.error(f"not a directory: {args.runs_dir}")
    report = summarize(args.runs_dir, args.completed_only)
    prefix = args.output_prefix or args.runs_dir / "pinn_best_rel_l2"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    md_path, json_path = Path(f"{prefix}.md"), Path(f"{prefix}.json")
    md_path.write_text(markdown(report, md_path))
    json_path.write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + "\n")
    print(f"Wrote {md_path} and {json_path}")
    print(json.dumps(report["stats"], indent=2))


if __name__ == "__main__":
    main()
