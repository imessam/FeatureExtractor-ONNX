#!/usr/bin/env python3
"""Stdlib-only Markdown benchmark report generator for FeatureExtractor-ONNX."""
from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
from typing import Any, Dict, List


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "Unknown CPU"


def _load_records(results_dir: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for path in sorted(results_dir.glob("*.json")):
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    records.sort(key=lambda rec: (rec.get("model", ""), rec.get("batch_size", 0), rec.get("runtime", "")))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Markdown report from benchmark JSON files")
    parser.add_argument("--input-dir", default="benchmarks/results")
    parser.add_argument("--output", default="benchmarks/results/results.md")
    args = parser.parse_args()

    results_dir = Path(args.input_dir)
    records = _load_records(results_dir)
    if not records:
        raise RuntimeError(f"No benchmark JSON files found in {results_dir}")

    lines: List[str] = [
        "# FeatureExtractor-ONNX Benchmark Results",
        "",
        "## System Information",
        "",
        f"- **OS**: {platform.system()} {platform.release()} ({platform.machine()})",
        f"- **CPU**: {_cpu_model()} ({os.cpu_count() or 1} logical cores)",
        f"- **Python**: {platform.python_version()}",
        f"- **Device**: {records[0].get('device', 'unknown')}",
        f"- **Iterations**: {records[0].get('iterations', 0)} (warmup: {records[0].get('warmup', 0)})",
        "",
        "## Summary Table",
        "",
        "| Model | Backend | Runtime | Provider | Batch | Mean (ms) | Median (ms) | P95 (ms) | Pre (ms) | ORT (ms) | Post (ms) | Batches/s | Images/s |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for rec in records:
        timings = rec.get("timings_ms", {})
        tot = timings.get("total", {})
        pre = timings.get("preprocess", {})
        ort = timings.get("ort_run", {})
        post = timings.get("postprocess", {})
        lines.append(
            f"| `{rec.get('model', '')}` | {rec.get('backend', '')} | {rec.get('runtime', '')} "
            f"| {rec.get('provider', '')} | {rec.get('batch_size', 1)} "
            f"| {tot.get('mean', 0.0):.2f} | {tot.get('median', 0.0):.2f} | {tot.get('p95', 0.0):.2f} "
            f"| {pre.get('mean', 0.0):.2f} | {ort.get('mean', 0.0):.2f} | {post.get('mean', 0.0):.2f} "
            f"| {rec.get('batches_per_sec', 0.0):.2f} | {rec.get('images_per_sec', 0.0):.2f} |"
        )

    lines.extend(["", "## Per-Model Breakdown", ""])
    models = sorted({rec.get("model", "") for rec in records})
    for model in models:
        lines.append(f"### `{model}`")
        lines.append("")
        lines.append("| Batch | Runtime | Mean (ms) | Std (ms) | Min (ms) | Max (ms) | Images/s |")
        lines.append("| ---: | :--- | ---: | ---: | ---: | ---: | ---: |")
        for rec in [item for item in records if item.get("model") == model]:
            tot = rec.get("timings_ms", {}).get("total", {})
            lines.append(
                f"| {rec.get('batch_size', 1)} | {rec.get('runtime', '')} "
                f"| {tot.get('mean', 0.0):.2f} | {tot.get('std', 0.0):.2f} "
                f"| {tot.get('min', 0.0):.2f} | {tot.get('max', 0.0):.2f} "
                f"| {rec.get('images_per_sec', 0.0):.2f} |"
            )
        lines.append("")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote benchmark report to {out_path}")


if __name__ == "__main__":
    main()
