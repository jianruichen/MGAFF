#!/usr/bin/env python
"""Comparable forward+backward latency and peak memory for MFH and MGAFF."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from comer.datamodule import CROHMEDatamodule
from comer.lit_comer import LitCoMER
from comer.utils.utils import ce_loss, to_bi_tgt_out


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--fusion-mode", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--data", default="data.zip")
    parser.add_argument("--output", required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    model = LitCoMER.load_from_checkpoint(
        args.checkpoint,
        strict=False,
        map_location="cpu",
        fusion_mode=args.fusion_mode,
    ).to(device)
    model.train()
    dm = CROHMEDatamodule(
        zipfile_path=args.data,
        test_year="2014",
        train_batch_size=8,
        eval_batch_size=4,
        num_workers=1,
        scale_aug=False,
    )
    dm.setup("fit")
    # Reset RNG after checkpoint/model construction so both invocations draw
    # the identical shuffled training batch.
    torch.manual_seed(2026)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2026)
    batch = next(iter(dm.train_dataloader())).to(device)
    tgt, out = to_bi_tgt_out(batch.indices, device)

    def step():
        model.zero_grad(set_to_none=True)
        logits = model(batch.imgs, batch.mask, tgt, batch.img_dct)
        loss = ce_loss(logits, out)
        loss.backward()
        return float(loss.detach().cpu().item())

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    losses = []
    for _ in range(args.repeat):
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        losses.append(step())
        torch.cuda.synchronize(device)
        times.append((time.perf_counter() - start) * 1000.0)

    result = {
        "label": args.label,
        "fusion_mode": args.fusion_mode,
        "checkpoint": args.checkpoint,
        "gpu": torch.cuda.get_device_name(device),
        "batch_shape": list(batch.imgs.shape),
        "repeat": args.repeat,
        "mean_forward_backward_ms": statistics.mean(times),
        "std_forward_backward_ms": statistics.pstdev(times),
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
        "mean_loss": statistics.mean(losses),
        "note": "Forward+backward only; excludes optimizer step and data loading.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
