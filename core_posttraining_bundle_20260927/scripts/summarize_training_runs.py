#!/usr/bin/env python
"""Collect checkpoint and TensorBoard scalar histories for every new training run."""

import json
import re
from pathlib import Path

from tensorboard.backend.event_processing import event_accumulator


RUNS = {
    "sum_s7": "experiments/runs_2014/sum_seed7",
    "sum_s17": "experiments/runs_2014/sum_seed17",
    "sum_s27": "experiments/runs_2014/sum_seed27",
    "mfh_s17": "experiments/runs_2014/mfh_seed17",
    "mfh_s27": "experiments/runs_2014/mfh_seed27",
    "mgaff2014_s17": "experiments/runs_2014/ccff_seed17",
    "mgaff2014_s27": "experiments/runs_2014/ccff_seed27",
    "mgaff2016_s17": "experiments/runs_2016/ccff_seed17",
    "mgaff2016_s27": "experiments/runs_2016/ccff_seed27",
    "mgaff2019_s17": "experiments/runs_2019/ccff_seed17",
    "mgaff2019_s27": "experiments/runs_2019/ccff_seed27",
    "mean_s7": "experiments/runs_2014/mean_seed7",
    "norm_sum_s7": "experiments/runs_2014/norm_sum_seed7",
    "norm_sum_s17": "experiments/runs_2014/norm_sum_seed17",
    "norm_sum_s27": "experiments/runs_2014/norm_sum_seed27",
    "scalar_mix_s7": "experiments/runs_2014/scalar_mix_seed7",
    "scale005_s7": "experiments/runs_2014/sum_scale005_seed7",
    "scale020_s7": "experiments/runs_2014/sum_scale020_seed7",
}


def checkpoint_score(path):
    match = re.search(r"val_ExpRate=([0-9.]+)", path.name)
    return float(match.group(1).rstrip(".")) if match else float("-inf")


def checkpoint_epoch(path):
    match = re.search(r"epoch=([0-9]+)", path.name)
    return int(match.group(1)) if match else None


def read_events(files):
    tags = {}
    first_time = None
    last_time = None
    for path in sorted(files, key=lambda item: item.stat().st_mtime):
        accumulator = event_accumulator.EventAccumulator(
            str(path), size_guidance={event_accumulator.SCALARS: 0}
        )
        accumulator.Reload()
        for tag in accumulator.Tags().get("scalars", []):
            values = tags.setdefault(tag, [])
            for event in accumulator.Scalars(tag):
                row = {
                    "wall_time": event.wall_time,
                    "step": event.step,
                    "value": event.value,
                    "event_file": str(path),
                }
                values.append(row)
                first_time = event.wall_time if first_time is None else min(first_time, event.wall_time)
                last_time = event.wall_time if last_time is None else max(last_time, event.wall_time)
    for values in tags.values():
        unique = {}
        for row in values:
            unique[(row["step"], row["wall_time"], row["value"])] = row
        values[:] = sorted(unique.values(), key=lambda row: (row["wall_time"], row["step"]))
    return tags, first_time, last_time


def main():
    output_root = Path("experiments/posttrain_core/training")
    output_root.mkdir(parents=True, exist_ok=True)
    all_summaries = {}

    for label, source in RUNS.items():
        root = Path(source)
        if not root.exists():
            print("MISSING", label, source)
            continue
        checkpoints = list(root.rglob("*.ckpt"))
        scored = [path for path in checkpoints if checkpoint_score(path) != float("-inf")]
        best = max(scored, key=checkpoint_score) if scored else None
        event_files = list(root.rglob("events.out.tfevents.*"))
        tags, first_time, last_time = read_events(event_files)
        summary = {
            "label": label,
            "source": source,
            "best_checkpoint": str(best) if best else None,
            "best_checkpoint_val": checkpoint_score(best) if best else None,
            "best_checkpoint_epoch": checkpoint_epoch(best) if best else None,
            "checkpoint_count": len(checkpoints),
            "event_file_count": len(event_files),
            "wall_time_seconds": (
                last_time - first_time
                if first_time is not None and last_time is not None
                else None
            ),
            "scalar_tags": sorted(tags),
        }
        if "val_ExpRate" in tags and tags["val_ExpRate"]:
            best_event = max(tags["val_ExpRate"], key=lambda row: row["value"])
            summary["best_event_val_ExpRate"] = best_event
        run_output = output_root / label
        run_output.mkdir(parents=True, exist_ok=True)
        with (run_output / "summary.json").open("w", encoding="utf-8") as stream:
            json.dump(summary, stream, ensure_ascii=False, indent=2)
        with (run_output / "curves.json").open("w", encoding="utf-8") as stream:
            json.dump(tags, stream, ensure_ascii=False)
        all_summaries[label] = summary
        print(label, summary["best_checkpoint"], summary["best_checkpoint_val"])

    with (output_root / "all_runs_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(all_summaries, stream, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
