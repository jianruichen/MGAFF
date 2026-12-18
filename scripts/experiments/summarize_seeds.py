#!/usr/bin/env python
"""Aggregate evaluation summaries across random seeds."""

import argparse
import json
import math
import statistics
from pathlib import Path


T_975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("summaries", nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    groups = {}
    for filename in args.summaries:
        with open(filename, "r", encoding="utf-8") as stream:
            item = json.load(stream)
        key = (item["fusion_mode"], item["year"], item["degradation"], item["severity"])
        groups.setdefault(key, []).append(item)

    result = {}
    for key, items in groups.items():
        label = "{}_{}_{}_s{}".format(*key)
        result[label] = {"runs": len(items), "raw": items}
        for metric in ("ExpRate", "ExpRate_le1", "ExpRate_le2", "mean_edit_distance"):
            values = [item[metric] for item in items]
            mean = statistics.mean(values)
            sample_std = statistics.stdev(values) if len(values) > 1 else 0.0
            if len(values) > 1:
                critical = T_975.get(len(values) - 1, 1.96)
                half_width = critical * sample_std / math.sqrt(len(values))
                ci = [mean - half_width, mean + half_width]
            else:
                ci = None
            result[label][metric] = {
                "mean": mean,
                "sample_std": sample_std,
                "95pct_t_interval": ci,
                "values": values,
            }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("SEED_SUMMARY={}".format(output_path))


if __name__ == "__main__":
    main()
