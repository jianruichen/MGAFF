#!/usr/bin/env python
"""Quantify SPFG compensation on automatically derived structural proxy regions."""

import argparse
import csv
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

from comer.datamodule import CROHMEDatamodule
from comer.lit_comer import LitCoMER


def binary_auc(scores, labels):
    pairs = sorted(zip(scores, labels), key=lambda pair: pair[0])
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    rank_sum = 0.0
    index = 0
    while index < len(pairs):
        end = index + 1
        while end < len(pairs) and pairs[end][0] == pairs[index][0]:
            end += 1
        average_rank = 0.5 * (index + end - 1) + 1.0
        rank_sum += average_rank * sum(pair[1] for pair in pairs[index:end])
        index = end
    return (rank_sum - positives * (positives + 1) / 2.0) / (
        positives * negatives
    )


def derive_roi(image, output_size):
    # CROHME archives can encode strokes as bright-on-dark or dark-on-bright.
    bright = image > 0.1
    dark = image < 0.9
    bright_fraction = bright.float().mean().item()
    dark_fraction = dark.float().mean().item()
    ink = bright if bright_fraction <= dark_fraction else dark
    ink_float = ink.float().unsqueeze(0).unsqueeze(0)

    density = F.avg_pool2d(ink_float, 15, stride=1, padding=7)
    horizontal = F.avg_pool2d(
        ink_float, kernel_size=(1, 9), stride=1, padding=(0, 4)
    )
    density_small = F.interpolate(
        density, size=output_size, mode="bilinear", align_corners=False
    )[0, 0]
    horizontal_small = F.interpolate(
        horizontal, size=output_size, mode="bilinear", align_corners=False
    )[0, 0]
    ink_small = F.interpolate(
        ink_float, size=output_size, mode="area"
    )[0, 0]

    threshold = torch.quantile(density_small.flatten(), 0.75)
    dense_roi = density_small >= threshold
    horizontal_roi = horizontal_small >= 0.65
    roi = (dense_roi | horizontal_roi) & (ink_small > 0.02)
    if not roi.any():
        roi = density_small >= threshold
    return roi


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--year", default="2014")
    parser.add_argument("--data", default="data.zip")
    parser.add_argument("--output-dir", default="experiments/posttrain_core/spfg_roi")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    model = LitCoMER.load_from_checkpoint(
        args.checkpoint,
        strict=False,
        map_location="cpu",
        fusion_mode="ccff",
    ).to(device)
    model.eval()
    datamodule = CROHMEDatamodule(
        zipfile_path=args.data,
        test_year=args.year,
        eval_batch_size=1,
        num_workers=1,
        scale_aug=False,
    )
    datamodule.setup("test")

    captured = {}

    def hook(_module, _inputs, output):
        captured["weight"] = output[1].detach()

    handle = model.comer_model.spfg.register_forward_hook(hook)
    rows = []
    with torch.no_grad():
        for batch in datamodule.test_dataloader():
            batch = batch.to(device)
            captured.clear()
            model.comer_model._encode(batch.imgs, batch.mask, batch.img_dct)
            weight = captured["weight"]
            response = (1.0 - weight).mean(dim=1)[0].float().cpu()
            roi = derive_roi(batch.imgs[0, 0].float().cpu(), response.shape)
            inside = response[roi]
            outside = response[~roi]
            if inside.numel() == 0 or outside.numel() == 0:
                continue
            max_index = int(response.flatten().argmax().item())
            pointing = int(roi.flatten()[max_index].item())
            labels = roi.flatten().to(torch.int).tolist()
            scores = response.flatten().tolist()
            auc = binary_auc(scores, labels)
            inside_mean = inside.mean().item()
            outside_mean = outside.mean().item()
            rows.append(
                {
                    "sample": batch.img_bases[0],
                    "inside_mean": inside_mean,
                    "outside_mean": outside_mean,
                    "inside_outside_ratio": inside_mean / max(outside_mean, 1e-8),
                    "pointing_hit": pointing,
                    "auc": auc,
                    "roi_fraction": roi.float().mean().item(),
                }
            )
    handle.remove()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "per_sample.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "samples": len(rows),
        "inside_mean": statistics.mean(row["inside_mean"] for row in rows),
        "outside_mean": statistics.mean(row["outside_mean"] for row in rows),
        "inside_outside_ratio": statistics.mean(
            row["inside_outside_ratio"] for row in rows
        ),
        "pointing_accuracy": statistics.mean(row["pointing_hit"] for row in rows),
        "mean_auc": statistics.mean(
            row["auc"] for row in rows if row["auc"] is not None
        ),
        "note": (
            "ROI is an automatic proxy from local ink density and long horizontal "
            "stroke evidence; it is not a manual semantic structure annotation."
        ),
    }
    with (output / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
