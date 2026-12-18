#!/usr/bin/env python
"""Token-level paired error analysis with Levenshtein backtracking."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


FOCUS = {"\\beta", "p", "n", "b", "q", "1", "l", "0", "O"}
STRUCTURAL = {"\\frac", "\\sqrt", "^", "_", "{", "}", "\\sum", "\\int", "\\lim"}


def align(reference, prediction):
    rows = len(reference) + 1
    cols = len(prediction) + 1
    dp = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if reference[i - 1] == prediction[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    operations = []
    i, j = len(reference), len(prediction)
    while i or j:
        if i and j:
            cost = 0 if reference[i - 1] == prediction[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                if cost:
                    operations.append(("sub", reference[i - 1], prediction[j - 1]))
                i -= 1
                j -= 1
                continue
        if i and dp[i][j] == dp[i - 1][j] + 1:
            operations.append(("del", reference[i - 1], ""))
            i -= 1
        else:
            operations.append(("ins", "", prediction[j - 1]))
            j -= 1
    operations.reverse()
    return operations


def read_predictions(path):
    with open(path, "r", encoding="utf-8") as stream:
        return {
            row["sample"]: row
            for row in csv.DictReader(stream, delimiter="\t")
        }


def summarize(rows):
    operation_counts = Counter()
    substitutions = Counter()
    focus_confusions = Counter()
    structural_errors = Counter()
    for row in rows:
        truth = row["ground_truth"].split()
        pred = row["prediction"].split()
        for operation, source, target in align(truth, pred):
            operation_counts[operation] += 1
            if operation == "sub":
                substitutions[(source, target)] += 1
            if source in FOCUS or target in FOCUS:
                focus_confusions[(operation, source, target)] += 1
            if source in STRUCTURAL or target in STRUCTURAL:
                structural_errors[(operation, source, target)] += 1
    return {
        "samples": len(rows),
        "operations": dict(operation_counts),
        "top_substitutions": [
            {"source": key[0], "target": key[1], "count": count}
            for key, count in substitutions.most_common(50)
        ],
        "focus_confusions": [
            {"operation": key[0], "source": key[1], "target": key[2], "count": count}
            for key, count in focus_confusions.most_common()
        ],
        "structural_errors": [
            {"operation": key[0], "source": key[1], "target": key[2], "count": count}
            for key, count in structural_errors.most_common()
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--proposed", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    baseline = read_predictions(args.baseline)
    proposed = read_predictions(args.proposed)
    if set(baseline) != set(proposed):
        raise ValueError("Prediction files have different samples")
    result = {
        "baseline": summarize([baseline[key] for key in sorted(baseline)]),
        "proposed": summarize([proposed[key] for key in sorted(proposed)]),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print("OUTPUT={}".format(output))


if __name__ == "__main__":
    main()
