# FeatureExtractor-ONNX Benchmark Results

## System Information

- **OS**: Linux 6.18.65 (x86_64)
- **CPU**: Intel(R) Xeon(R) CPU @ 2.00GHz (4 logical cores)
- **Python**: 3.12.16
- **Device**: cpu
- **Iterations**: 5 (warmup: 1)

## Summary Table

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

## Per-Model Breakdown

### `dinov2_vits14_reg.onnx`

| Batch | Runtime | Mean (ms) | Std (ms) | Min (ms) | Max (ms) | Images/s |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | cpp | 61.06 | 3.94 | 57.97 | 68.48 | 16.38 |
| 1 | python | 155.46 | 3.31 | 149.53 | 159.81 | 6.43 |
| 8 | cpp | 408.70 | 93.82 | 247.44 | 510.56 | 19.57 |
| 8 | python | 471.09 | 9.22 | 456.90 | 481.56 | 16.98 |

### `mobilenetv3_small_100.onnx`

| Batch | Runtime | Mean (ms) | Std (ms) | Min (ms) | Max (ms) | Images/s |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | cpp | 9.74 | 3.03 | 7.89 | 15.75 | 102.68 |
| 1 | python | 10.84 | 2.05 | 8.81 | 13.89 | 92.22 |
| 8 | cpp | 86.62 | 10.78 | 75.74 | 105.02 | 92.36 |
| 8 | python | 83.35 | 7.58 | 70.42 | 90.90 | 95.99 |

