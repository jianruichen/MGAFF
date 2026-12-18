#!/usr/bin/env python
"""Measure parameters, forward FLOPs, latency, and peak GPU memory."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch

from comer.datamodule import CROHMEDatamodule
from comer.lit_comer import LitCoMER
from comer.utils.utils import to_bi_tgt_out
from checkpoint_utils import detect_fusion_mode


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--fusion-mode", default="auto")
    parser.add_argument("--year", default="2014", choices=("2014", "2016", "2019"))
    parser.add_argument("--data", default="data.zip")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--forward-repeat", type=int, default=50)
    parser.add_argument("--beam-repeat", type=int, default=5)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(fn, repeat, device):
    values = []
    for _ in range(repeat):
        synchronize(device)
        start = time.perf_counter()
        fn()
        synchronize(device)
        values.append((time.perf_counter() - start) * 1000.0)
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return {
        "mean_ms": statistics.mean(values),
        "std_ms": statistics.pstdev(values),
        "median_ms": statistics.median(values),
        "p95_ms": ordered[p95_index],
        "repeat": repeat,
    }


def estimate_forward_flops(model, forward_fn):
    try:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities, with_flops=True) as prof:
            forward_fn()
        flops = sum(event.flops or 0 for event in prof.key_averages())
        return int(flops)
    except Exception as exc:
        print("FLOP profiling unavailable: {}".format(exc))
        return None


def main():
    args = parse_args()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    fusion_mode = (
        detect_fusion_mode(args.checkpoint)
        if args.fusion_mode == "auto"
        else args.fusion_mode
    )
    overrides = {"fusion_mode": fusion_mode}
    print("Detected/selected fusion mode: {}".format(fusion_mode))
    model = LitCoMER.load_from_checkpoint(
        args.checkpoint, strict=False, map_location="cpu", **overrides
    ).to(device)
    model.eval()

    dm = CROHMEDatamodule(
        zipfile_path=args.data,
        test_year=args.year,
        eval_batch_size=args.batch_size,
        num_workers=args.num_workers,
        scale_aug=False,
    )
    dm.setup("test")
    batch = next(iter(dm.test_dataloader())).to(device)
    tgt, _ = to_bi_tgt_out(batch.indices, device)

    def forward_fn():
        with torch.no_grad():
            model(batch.imgs, batch.mask, tgt, batch.img_dct)

    def beam_fn():
        with torch.no_grad():
            model.approximate_joint_search(batch.imgs, batch.mask, batch.img_dct)

    for _ in range(args.warmup):
        forward_fn()
    forward_latency = timed(forward_fn, args.forward_repeat, device)
    forward_flops = estimate_forward_flops(model, forward_fn)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    forward_fn()
    synchronize(device)
    peak_forward_memory = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    )

    for _ in range(min(2, args.warmup)):
        beam_fn()
    beam_latency = timed(beam_fn, args.beam_repeat, device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    beam_fn()
    synchronize(device)
    peak_beam_memory = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    )

    parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    result = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "fusion_mode": model.comer_model.fusion_mode,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "input_shape": list(batch.imgs.shape),
        "dct_shape": list(batch.img_dct.shape),
        "target_shape": list(tgt.shape),
        "parameters": parameters,
        "trainable_parameters": trainable,
        "forward_flops_supported_ops_only": forward_flops,
        "forward_latency": forward_latency,
        "beam_search_latency": beam_latency,
        "peak_forward_memory_bytes": peak_forward_memory,
        "peak_beam_memory_bytes": peak_beam_memory,
        "note": "Latency excludes data loading and DCT preprocessing; FLOPs may omit unsupported operators.",
    }
    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("PROFILE={}".format(output_path))


if __name__ == "__main__":
    main()
