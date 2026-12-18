#!/usr/bin/env python
"""Evaluate one checkpoint and export sample-level predictions and gate statistics."""

import argparse
import csv
import json
import os
from pathlib import Path

import torch

from comer.datamodule import CROHMEDatamodule, vocab
from comer.lit_comer import LitCoMER, edit_distance
from checkpoint_utils import detect_fusion_mode


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--year", required=True, choices=("2014", "2016", "2019"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data", default="data.zip")
    parser.add_argument(
        "--fusion-mode",
        default="auto",
        choices=(
            "auto",
            "ccff",
            "mfh",
            "spatial_only",
            "fag_only",
            "spfg_only",
            "sum",
            "mean",
            "norm_sum",
            "scalar_mix",
        ),
    )
    parser.add_argument(
        "--degradation",
        default="none",
        choices=("none", "noise", "blur", "haze", "contrast"),
    )
    parser.add_argument("--severity", type=int, default=0)
    parser.add_argument("--degradation-seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=5)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def load_model(args):
    fusion_mode = (
        detect_fusion_mode(args.checkpoint)
        if args.fusion_mode == "auto"
        else args.fusion_mode
    )
    overrides = {"fusion_mode": fusion_mode}
    print("Detected/selected fusion mode: {}".format(fusion_mode))
    model = LitCoMER.load_from_checkpoint(
        args.checkpoint, strict=False, map_location="cpu", **overrides
    )
    model.eval()
    model.to(torch.device(args.device))
    return model


def main():
    args = parse_args()
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA is not available")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(args)
    dm = CROHMEDatamodule(
        zipfile_path=args.data,
        test_year=args.year,
        eval_batch_size=args.batch_size,
        num_workers=args.num_workers,
        scale_aug=False,
        test_degradation=args.degradation,
        test_severity=args.severity,
        degradation_seed=args.degradation_seed,
    )
    dm.setup("test")

    rows = []
    device = torch.device(args.device)
    with torch.no_grad():
        for batch in dm.test_dataloader():
            batch = batch.to(device)
            hypotheses = model.approximate_joint_search(
                batch.imgs, batch.mask, batch.img_dct
            )
            aux = model.comer_model.last_aux
            for index, (name, hyp, truth) in enumerate(
                zip(batch.img_bases, hypotheses, batch.indices)
            ):
                pred_ids = list(hyp.seq)
                truth_ids = list(truth)
                distance = edit_distance(pred_ids, truth_ids)
                row = {
                    "sample": name,
                    "year": args.year,
                    "prediction": vocab.indices2label(pred_ids),
                    "ground_truth": vocab.indices2label(truth_ids),
                    "edit_distance": distance,
                    "exact": int(distance == 0),
                    "le1": int(distance <= 1),
                    "le2": int(distance <= 2),
                    "target_length": len(truth_ids),
                }
                for key, value in aux.items():
                    if value.ndim > 0 and value.size(0) == len(batch.img_bases):
                        row[key] = float(value[index].detach().cpu().item())
                rows.append(row)

    fields = [
        "sample",
        "year",
        "prediction",
        "ground_truth",
        "edit_distance",
        "exact",
        "le1",
        "le2",
        "target_length",
    ]
    extra_fields = sorted(set().union(*(row.keys() for row in rows)) - set(fields))
    fields.extend(extra_fields)
    predictions_path = output_dir / "predictions.tsv"
    with predictions_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    summary = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "fusion_mode": model.comer_model.fusion_mode,
        "year": args.year,
        "degradation": args.degradation,
        "severity": args.severity,
        "samples": total,
        "ExpRate": sum(row["exact"] for row in rows) / total,
        "ExpRate_le1": sum(row["le1"] for row in rows) / total,
        "ExpRate_le2": sum(row["le2"] for row in rows) / total,
        "mean_edit_distance": sum(row["edit_distance"] for row in rows) / total,
    }
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("PREDICTIONS={}".format(predictions_path))
    print("SUMMARY={}".format(summary_path))


if __name__ == "__main__":
    main()
