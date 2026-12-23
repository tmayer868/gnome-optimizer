#!/usr/bin/env python3
"""Report final and best validation errors for a single sweep manifest."""

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def read_result(root, job, threshold):
    row = dict(job)
    rc = job["returncode"]
    row["status"] = {None: "unfinished", 3: "diverged", 0: "incomplete"}.get(rc, "failed")
    config = root / job["config"]
    if not config.is_file() or hashlib.sha256(config.read_bytes()).hexdigest() != job["snapshot_sha256"]:
        row["status"] = "changed or missing config"
        return row
    files = [p for p in (config.parent / "runs").rglob("*.jsonl")
             if not p.name.endswith((".diag.jsonl", ".rho.jsonl"))]
    if len(files) != 1:
        if files:
            row["status"] = "ambiguous logs"
        return row
    path = files[0]
    row["log"] = str(path.relative_to(root))
    best = math.inf
    first_hit = None
    final_step = None
    end = None
    try:
        with path.open() as f:
            meta = json.loads(f.readline())
            if meta["type"] != "meta" or any(meta[k] != job[k] for k in ("experiment", "optimizer", "seed")):
                row["status"] = "mismatched log"
                return row
            hp = meta["hyperparameters"]
            row.update(git_sha=meta["git_sha"], dirty=meta.get("git_dirty"),
                       device=hp.get("device"), dtype=hp.get("dtype"), torch=meta.get("torch_version"))
            metric = "rel_l2_u" if job["experiment"] == "navier_stokes_pinn" else "rel_l2"
            row["metric"] = metric
            for line in f:
                event = json.loads(line)
                if event["type"] == "end":
                    end = event
                elif event["type"] == "val":
                    metrics = event["metrics"]
                    final_step = event["step"]
                    final = metrics[metric]
                    if not math.isfinite(final):
                        row["status"] = "nonfinite"
                        return row
                    best = min(best, final)
                    if threshold is not None and first_hit is None and final <= threshold:
                        first_hit = final_step
                        row["time_to_threshold"] = metrics.get("training_seconds")
    except (ValueError, KeyError, TypeError):
        row["status"] = "invalid log"
        return row

    if end and end.get("diverged"):
        row["status"] = "diverged"
    elif rc == 0 and end and end.get("completed") and final_step == job["steps"]:
        row.update(status="completed", final=final, best=best,
                   wall_seconds=end["wall_time_seconds"], training_seconds=end.get("training_seconds"),
                   evaluations=end.get("total_closure_evaluations"))
        if threshold is not None:
            row.update(threshold=threshold, step_to_threshold=first_hit)
    return row


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["config_id"]].append(row)
    for group in groups.values():
        summary = {k: group[0][k] for k in ("experiment", "method", "config_id")}
        valid = [r for r in group if r["status"] == "completed"]
        summary.update(planned=len(group), completed=len(valid),
                       diverged=sum(r["status"] == "diverged" for r in group),
                       excluded=len(group) - len(valid))
        if valid:
            for key in ("git_sha", "dirty", "metric", "device", "dtype", "torch"):
                values = {r[key] for r in valid}
                if len(values) > 1:
                    raise ValueError(f"Mixed {key} for {summary['config_id']}. Inspect per_seed.csv")
                summary[key] = values.pop()
            if len({r["seed"] for r in valid}) != len(valid):
                raise ValueError("Duplicate seeds in sweep")
            for name in ("final", "best", "training_seconds", "wall_seconds", "evaluations",
                         "step_to_threshold", "time_to_threshold"):
                values = [r[name] for r in valid if r.get(name) is not None]
                if values:
                    summary[name + "_mean"] = statistics.mean(values)
                    if len(values) > 1:
                        summary[name + "_std"] = statistics.stdev(values)
            if "threshold" in valid[0]:
                summary["threshold"] = valid[0]["threshold"]
                summary["hits"] = sum(r["step_to_threshold"] is not None for r in valid)
        yield summary


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    root = args.directory
    jobs = json.loads((root / "manifest.json").read_text())
    rows = [read_result(root, job, args.threshold) for job in jobs]
    write_csv(root / "per_seed.csv", rows)
    write_csv(root / "summary.csv", list(summarize(rows)))


if __name__ == "__main__":
    main()
