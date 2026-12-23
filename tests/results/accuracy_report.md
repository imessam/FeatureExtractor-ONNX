# Cross-Runtime Equivalence Report

| Model | Backend | Min Cos (PyTorch vs Py) | Min Cos (Py vs C++) | Min Cos (PyTorch vs C++) | Py Latency (ms) | C++ Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `dinov2_vits14_reg.onnx` | dinov2 | 1.000000 | 1.000000 | 1.000000 | 307.07 | 357.18 |
| `mobilenetv3_small_100.onnx` | generic | 1.000000 | 1.000000 | 1.000000 | 37.79 | 24.31 |
