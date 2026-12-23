from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from cv_core.config import ConfigLoader

from modules import FeatureConfig, FeatureExtractorFactory


def _compute_stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "p95": 0.0}
    ordered = sorted(values)
    count = len(ordered)
    mean = sum(ordered) / count
    mid = count // 2
    median = (ordered[mid - 1] + ordered[mid]) / 2.0 if count % 2 == 0 else ordered[mid]
    p95_idx = min(count - 1, int(math.floor(0.95 * (count - 1))))
    var = sum((val - mean) ** 2 for val in ordered) / count
    return {
        "mean": round(mean, 4),
        "median": round(median, 4),
        "std": round(math.sqrt(var), 4),
        "min": round(ordered[0], 4),
        "max": round(ordered[-1], 4),
        "p95": round(ordered[p95_idx], 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Python feature extractor benchmark")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--sleep", type=int, default=0, help="Sleep ms between iterations")
    parser.add_argument("--backend", default="dinov2")
    parser.add_argument("--model", default="")
    parser.add_argument("--config", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--provider", default="auto")
    parser.add_argument("--input", default="assets/drone_street.jpg")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    img = cv2.imread(args.input)
    if img is None:
        raise FileNotFoundError(f"Cannot read benchmark image: {args.input}")
    batch: List[np.ndarray] = [img] * args.batch_size

    config = FeatureConfig()
    if args.config:
        ConfigLoader.load_from_yaml_file(config, args.config)
    else:
        backend_id = config.str_to_enum.get(args.backend.lower(), config.default_backend)
        ConfigLoader.load(config, backend_id)
    config.set_backend(args.backend.lower())
    if args.model:
        config.params["model_path"] = args.model
    config.params["device"] = args.device
    config.params["provider"] = args.provider
    config.params["max_batch_size"] = str(max(32, args.batch_size))

    extractor = FeatureExtractorFactory.create(config)

    for _ in range(args.warmup):
        extractor.extract(batch)

    pre_ms: List[float] = []
    ort_ms: List[float] = []
    post_ms: List[float] = []
    total_ms: List[float] = []

    for _ in range(args.iterations):
        if args.sleep > 0:
            time.sleep(args.sleep / 1000.0)
        _, timings = extractor.extract(batch)
        pre_ms.append(timings.preprocess)
        ort_ms.append(timings.ort_run)
        post_ms.append(timings.postprocess)
        total_ms.append(timings.total)

    total_stats = _compute_stats(total_ms)
    batches_per_sec = (1000.0 / total_stats["mean"]) if total_stats["mean"] > 0.0 else 0.0
    images_per_sec = batches_per_sec * args.batch_size
    model_name = Path(config.model_path()).name

    print(
        f"Py Bench | backend={extractor.backend_name} provider={extractor.active_provider}"
        f" model={model_name} bs={args.batch_size}"
        f" mean={total_stats['mean']:.2f}ms imgs/s={images_per_sec:.2f}"
    )

    if args.output:
        payload = {
            "runtime": "python",
            "backend": extractor.backend_name,
            "provider": extractor.active_provider,
            "model": model_name,
            "device": args.device,
            "batch_size": args.batch_size,
            "iterations": args.iterations,
            "warmup": args.warmup,
            "images_per_sec": round(images_per_sec, 4),
            "batches_per_sec": round(batches_per_sec, 4),
            "timings_ms": {
                "preprocess": _compute_stats(pre_ms),
                "ort_run": _compute_stats(ort_ms),
                "postprocess": _compute_stats(post_ms),
                "total": total_stats,
            },
        }
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
