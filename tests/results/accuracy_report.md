# Cross-Runtime Equivalence Report

| Model | Backend | Min Cos (PyTorch vs Py) | Min Cos (Py vs C++) | Min Cos (PyTorch vs C++) | Py Latency (ms) | C++ Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `dinov2_vits14_reg.onnx` | dinov2 | 1.000000 | 1.000000 | 1.000000 | 176.67 | 156.20 |
| `mobilenetv3_small_100.onnx` | generic | 1.000000 | 1.000000 | 1.000000 | 23.33 | 26.56 |
