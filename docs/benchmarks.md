# Benchmarks & Accuracy Verification

## Cross-Runtime Numerical Equivalence

Verified via `uv run pytest tests/test_equivalence.py -s` on real crops from `assets/drone_street.jpg` comparing PyTorch (`timm`), Python ONNX Runtime, and C++20 `feature_extract_cli` (CPU):

| Model | Backend | Min Cos (PyTorch vs Py) | Min Cos (Py vs C++) | Min Cos (PyTorch vs C++) | Py Latency (ms) | C++ Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `dinov2_vits14_reg.onnx` | `dinov2` | 1.000000 | 1.000000 | 1.000000 | 307.07 | 357.18 |
| `mobilenetv3_small_100.onnx` | `generic` | 1.000000 | 1.000000 | 1.000000 | 37.79 | 24.31 |

## CPU Benchmark Results

Measured with `bash benchmarks/run_benchmarks.sh -d cpu -n 5 -c 1 -s 0 -b "1 8"` on Linux 6.18.65 x86_64 (`Intel(R) Xeon(R) CPU @ 2.00GHz`, 4 logical cores, Python 3.12.16):

| Model | Backend | Runtime | Provider | Batch | Mean (ms) | Median (ms) | P95 (ms) | Pre (ms) | ORT (ms) | Post (ms) | Batches/s | Images/s |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dinov2_vits14_reg.onnx` | dinov2 | cpp | CPUExecutionProvider | 1 | 61.06 | 58.95 | 61.65 | 2.21 | 58.84 | 0.00 | 16.38 | 16.38 |
| `dinov2_vits14_reg.onnx` | dinov2 | python | CPUExecutionProvider | 1 | 155.46 | 156.08 | 156.08 | 8.45 | 146.76 | 0.22 | 6.43 | 6.43 |
| `dinov2_vits14_reg.onnx` | dinov2 | cpp | CPUExecutionProvider | 8 | 408.70 | 419.99 | 489.06 | 17.50 | 391.19 | 0.01 | 2.45 | 19.57 |
| `dinov2_vits14_reg.onnx` | dinov2 | python | CPUExecutionProvider | 8 | 471.09 | 474.80 | 478.19 | 25.14 | 445.36 | 0.57 | 2.12 | 16.98 |
| `mobilenetv3_small_100.onnx` | generic | cpp | CPUExecutionProvider | 1 | 9.74 | 8.05 | 8.98 | 6.62 | 3.12 | 0.00 | 102.68 | 102.68 |
| `mobilenetv3_small_100.onnx` | generic | python | CPUExecutionProvider | 1 | 10.84 | 10.03 | 12.61 | 4.71 | 5.08 | 1.04 | 92.22 | 92.22 |
| `mobilenetv3_small_100.onnx` | generic | cpp | CPUExecutionProvider | 8 | 86.62 | 80.96 | 92.44 | 27.02 | 59.57 | 0.03 | 11.54 | 92.36 |
| `mobilenetv3_small_100.onnx` | generic | python | CPUExecutionProvider | 8 | 83.35 | 85.49 | 90.11 | 38.04 | 43.31 | 1.97 | 12.00 | 95.99 |

## Reproduce

```bash
bash benchmarks/run_benchmarks.sh -d cpu -n 20 -c 5 -s 0 -b "1 8" -o /path/to/onnxruntime
```
