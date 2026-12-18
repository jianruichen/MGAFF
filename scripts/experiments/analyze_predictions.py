#!/usr/bin/env python
"""Paired significance, practical effect size, and structure-group analysis."""

import argparse
import csv
import json
import math
import random
from pathlib import Path


def read_rows(path):
    with open(path, "r", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    return {(row["year"], row["sample"]): row for row in rows}


def structure_groups(label):
    tokens = label.split()
    groups = ["all"]
    if "\\frac" in tokens:
        groups.append("fraction")
    if "\\sqrt" in tokens:
        groups.append("radical")
    if "^" in tokens:
        groups.append("superscript")
    if "_" in tokens:
        groups.append("subscript")
    if any(token in tokens for token in ("\\sum", "\\int", "\\lim", "\\prod")):
        groups.append("large_operator")
    if any("matrix" in token for token in tokens):
        groups.append("matrix")
    if len(tokens) > 30:
        groups.append("long_expression")
    return groups


def mcnemar_exact(b, c):
    discordant = b + c
    if discordant == 0:
        return 1.0
    # Python 3.7 compatibility: math.comb was added in Python 3.8.
    term_probability = 2.0 ** (-discordant)
    tail_probability = term_probability
    for k in range(1, min(b, c) + 1):
        term_probability *= float(discordant - k + 1) / float(k)
        tail_probability += term_probability
    return min(1.0, 2.0 * tail_probability)


def percentile(values, probability):
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize(pairs, bootstrap_iterations, seed):
    if not pairs:
        return None
    baseline = [int(base["exact"]) for base, _ in pairs]
    proposed = [int(ours["exact"]) for _, ours in pairs]
    n = len(pairs)
    base_rate = sum(baseline) / n
    ours_rate = sum(proposed) / n
    differences = [ours - base for base, ours in zip(baseline, proposed)]
    rng = random.Random(seed)
    boot = []
    for _ in range(bootstrap_iterations):
        boot.append(sum(differences[rng.randrange(n)] for _ in range(n)) / n)
    b = sum(base == 1 and ours == 0 for base, ours in zip(baseline, proposed))
    c = sum(base == 0 and ours == 1 for base, ours in zip(baseline, proposed))
    baseline_error = 1.0 - base_rate
    relative_error_reduction = (
        (ours_rate - base_rate) / baseline_error if baseline_error > 0 else None
    )
    return {
        "samples": n,
        "baseline_ExpRate": base_rate,
        "proposed_ExpRate": ours_rate,
        "absolute_gain": ours_rate - base_rate,
        "gain_95pct_bootstrap_ci": [percentile(boot, 0.025), percentile(boot, 0.975)],
        "relative_error_reduction": relative_error_reduction,
        "baseline_only_correct": b,
        "proposed_only_correct": c,
        "mcnemar_exact_p": mcnemar_exact(b, c),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--proposed", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main():
    args = parse_args()
    baseline = read_rows(args.baseline)
    proposed = read_rows(args.proposed)
    common = sorted(set(baseline) & set(proposed))
    if set(baseline) != set(proposed):
        raise ValueError(
            "Prediction files do not contain the same samples: baseline={}, proposed={}, common={}".format(
                len(baseline), len(proposed), len(common)
            )
        )

    grouped = {}
    for key in common:
        pair = (baseline[key], proposed[key])
        for group in structure_groups(proposed[key]["ground_truth"]):
            grouped.setdefault(group, []).append(pair)

    results = {
        group: summarize(pairs, args.bootstrap, args.seed + index)
        for index, (group, pairs) in enumerate(sorted(grouped.items()))
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print("ANALYSIS={}".format(output_path))


if __name__ == "__main__":
    main()
