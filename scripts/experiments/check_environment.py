#!/usr/bin/env python
"""Fail-fast checks before occupying the cluster GPUs."""

import argparse
import json
import os
import platform
import sys
from pathlib import Path

import pytorch_lightning
import torch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data.zip")
    parser.add_argument("--checkpoint", action="append", default=[])
    return parser.parse_args()


def main():
    args = parse_args()
    data_path = Path(args.data)
    checks = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "pytorch_lightning": pytorch_lightning.__version__,
        "cuda_available": torch.cuda.is_available(),
        "visible_gpu_count": torch.cuda.device_count(),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "data": str(data_path.resolve()),
        "data_exists": data_path.is_file(),
        "data_bytes": data_path.stat().st_size if data_path.is_file() else None,
        "checkpoints": {},
    }
    for checkpoint in args.checkpoint:
        path = Path(checkpoint)
        checks["checkpoints"][checkpoint] = {
            "exists": path.is_file(),
            "bytes": path.stat().st_size if path.is_file() else None,
        }
    checks["gpus"] = [
        {
            "visible_index": index,
            "name": torch.cuda.get_device_name(index),
            "total_memory_bytes": torch.cuda.get_device_properties(index).total_memory,
        }
        for index in range(torch.cuda.device_count())
    ]
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    if not checks["cuda_available"] or not checks["data_exists"]:
        raise SystemExit(1)
    if not all(item["exists"] for item in checks["checkpoints"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
