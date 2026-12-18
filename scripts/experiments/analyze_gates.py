#!/usr/bin/env python
"""Quantify FAG/CCFF behavior and test complexity-score sensitivity."""

import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path


BASE_WEIGHTS = {
    "frac": 4.0,
    "sqrt": 3.0,
    "sum": 2.5,
    "int": 2.5,
    "lim": 1.8,
    "limits": 1.2,
    "sup": 1.5,
    "sub": 1.5,
    "delim": 0.2,
    "depth": 3.0,
}


def percentile(values, probability):
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.0] * len(values)
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and values[order[end]] == values[order[cursor]]:
            end += 1
        average_rank = 0.5 * (cursor + end - 1) + 1.0
        for position in range(cursor, end):
            result[order[position]] = average_rank
        cursor = end
    return result


def pearson(x, y):
    mean_x = statistics.mean(x)
    mean_y = statistics.mean(y)
    numerator = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
    denom_x = sum((a - mean_x) ** 2 for a in x)
    denom_y = sum((b - mean_y) ** 2 for b in y)
    denominator = math.sqrt(denom_x * denom_y)
    return numerator / denominator if denominator else 0.0


def spearman(x, y):
    return pearson(ranks(x), ranks(y))


def permutation_p(x, y, statistic, iterations, rng):
    observed = abs(statistic(x, y))
    shuffled = list(y)
    exceed = 0
    for _ in range(iterations):
        rng.shuffle(shuffled)
        if abs(statistic(x, shuffled)) >= observed:
            exceed += 1
    return (exceed + 1.0) / (iterations + 1.0)


def token_features(label):
    tokens = label.split()
    depth = 0
    maximum_depth = 0
    delimiter_count = 0
    for token in tokens:
        if token == "{":
            depth += 1
            maximum_depth = max(maximum_depth, depth)
        elif token == "}":
            depth = max(0, depth - 1)
        if token in {"{", "}", "(", ")", "[", "]", "\\{", "\\}"}:
            delimiter_count += 1
    return {
        "frac": tokens.count("\\frac"),
        "sqrt": tokens.count("\\sqrt"),
        "sum": tokens.count("\\sum"),
        "int": tokens.count("\\int"),
        "lim": tokens.count("\\lim"),
        "limits": tokens.count("\\limits"),
        "sup": tokens.count("^"),
        "sub": tokens.count("_"),
        "delim": delimiter_count,
        "depth": maximum_depth,
        "length": len(tokens),
    }


def score(features, weights):
    return sum(features[key] * weights[key] for key in BASE_WEIGHTS)


def describe(values):
    return {
        "mean": statistics.mean(values),
        "std": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--permutations", type=int, default=5000)
    parser.add_argument("--weight-trials", type=int, default=1000)
    parser.add_argument("--weight-perturbation", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.predictions, "r", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if not rows or "gamma" not in rows[0]:
        raise ValueError("predictions.tsv does not contain FAG/CCFF gate statistics")

    gamma = [float(row["gamma"]) for row in rows]
    features = [token_features(row["ground_truth"]) for row in rows]
    original = [score(item, BASE_WEIGHTS) for item in features]
    unweighted = [
        sum(item[key] for key in BASE_WEIGHTS if key != "depth") + item["depth"]
        for item in features
    ]
    length = [item["length"] for item in features]
    density = [
        unweighted_value / max(1, item["length"])
        for unweighted_value, item in zip(unweighted, features)
    ]

    rng = random.Random(args.seed)
    correlations = {}
    for name, values in (
        ("original_complexity", original),
        ("unweighted_complexity", unweighted),
        ("target_length", length),
        ("structure_density", density),
    ):
        p_value_rng = random.Random(rng.randrange(2 ** 31))
        correlations[name] = {
            "pearson_r": pearson(gamma, values),
            "pearson_permutation_p": permutation_p(
                gamma, values, pearson, args.permutations, p_value_rng
            ),
            "spearman_rho": spearman(gamma, values),
            "spearman_permutation_p": permutation_p(
                gamma, values, spearman, args.permutations, p_value_rng
            ),
        }

    perturbed_rho = []
    for _ in range(args.weight_trials):
        weights = {
            key: value
            * rng.uniform(1.0 - args.weight_perturbation, 1.0 + args.weight_perturbation)
            for key, value in BASE_WEIGHTS.items()
        }
        values = [score(item, weights) for item in features]
        perturbed_rho.append(spearman(gamma, values))

    diagnostics = {"gamma": describe(gamma)}
    for key in (
        "w_fag_mean",
        "w_spfg_mean",
        "ccff_margin_mean",
        "spatial_rms",
        "freq_rms",
        "fag_rms",
        "spfg_rms",
        "delta_rms",
        "candidate_cosine",
    ):
        if key in rows[0]:
            diagnostics[key] = describe([float(row[key]) for row in rows])

    result = {
        "samples": len(rows),
        "correlations": correlations,
        "complexity_weight_sensitivity": {
            "trials": args.weight_trials,
            "relative_weight_range": [
                1.0 - args.weight_perturbation,
                1.0 + args.weight_perturbation,
            ],
            "spearman_rho_mean": statistics.mean(perturbed_rho),
            "spearman_rho_std": statistics.pstdev(perturbed_rho),
            "spearman_rho_95pct_interval": [
                percentile(perturbed_rho, 0.025),
                percentile(perturbed_rho, 0.975),
            ],
        },
        "gate_diagnostics": diagnostics,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("GATE_ANALYSIS={}".format(output_path))


if __name__ == "__main__":
    main()
