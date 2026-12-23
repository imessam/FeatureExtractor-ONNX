# FeatureExtractor-ONNX

[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.cppreference.com/w/cpp/20)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-TensorRT%20V2%20%7C%20CUDA%20%7C%20CPU-orange.svg)](https://onnxruntime.ai/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-lightgrey.svg)](LICENSE)

Multi-model visual **feature extraction and Re-ID embedding** library in **C++20** and **Python**, powered by **ONNX Runtime** with dynamic batching, TensorRT V2 optimization profiles, FP16 engine caching, mask-guided ViT token pooling, and exact PyTorch ↔ Python ONNX ↔ C++ ONNX numerical parity.

![FeatureExtractor-ONNX Demo](assets/feature_demo.jpg)

*Demo visualization on `assets/drone_street.jpg` using `dinov2_vits14_reg.onnx` — shifted duplicate (`Obj 0` vs `Obj 0'`) scores **0.921** cosine similarity while distinct regions score **0.319–0.494**.*

---

## Supported Backends

| Backend | `FEATURE_BACKEND` | Models | Default Input | Default Resize | Default Mean / Std |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ExtractorDinov2` | `dinov2` | DINOv2 / DINOv2-reg (`vit_small_patch14_reg4_dinov2.lvd142m`, ViT-B/14) | 224×224 (or 140×140) | `letterbox` | ImageNet |
| `ExtractorOsnet` | `osnet` | OSNet / FastReID Re-ID CNNs | 256×128 | `stretch` | ImageNet |
| `ExtractorClip` | `clip` | CLIP / SigLIP / MobileCLIP vision encoders | 224×224 | `center_crop` | CLIP (overridable in YAML) |
| `ExtractorGeneric` | `generic` | Any `timm` / `torchvision` backbone (MobileNetV3, ConvNeXt, ResNet) | 224×224 | `letterbox` | ImageNet |

## Architecture

```mermaid
flowchart LR
    ENV["FEATURE_BACKEND / YAML"] --> CFG["FeatureConfig (libs/Config)"]
    CFG --> FAC["FeatureExtractorFactory"]
    FAC --> DINO["ExtractorDinov2"]
    FAC --> OSN["ExtractorOsnet"]
    FAC --> CLIP["ExtractorClip"]
    FAC --> GEN["ExtractorGeneric"]
    DINO --> BASE["BaseOnnxExtractor"]
    OSN --> BASE
    CLIP --> BASE
    GEN --> BASE
    BASE --> ORT["OnnxRuntimeSession (TRT V2 / CUDA / CPU)"]
    BASE --> DATA["libs/DetectionData (crops + masks)"]
    BASE --> SIM["L2 / Cosine / Distance Matrix / EMA"]
```

## Quickstart

### 1. Build C++20 Library, Examples, Benchmarks, and Tests

```bash
cmake -S cpp -B cpp/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_TESTS=ON \
  -DENABLE_EXAMPLES=ON \
  -DENABLE_BENCHMARKS=ON \
  -DONNXRUNTIME_ROOT_DIR=/path/to/onnxruntime
cmake --build cpp/build -j$(nproc)
ctest --test-dir cpp/build --output-on-failure
```

### 2. Install Python Environment & Export Models

```bash
uv sync --extra export --extra test --extra docs

uv run python tools/export_dinov2.py \
  --model vit_small_patch14_reg4_dinov2.lvd142m \
  --imgsz 140 \
  --output models/onnx/dinov2_vits14_reg.onnx

uv run python tools/export_timm.py \
  --model mobilenetv3_small_100 \
  --imgsz 224 \
  --output models/onnx/mobilenetv3_small_100.onnx
```

### 3. Integrate with `DetectionCPP` + `motcpp` / `TrackingCPP`

```cpp
#include "feature_extractor/extractor_factory.hpp"
#include "feature_extractor/similarity.hpp"

auto extractor = feature_extractor::FeatureExtractorFactory::createFromYaml(
    "configs/config_dinov2.yaml");

std::vector<feature_extractor::FeatureVector> det_embs;
feature_extractor::Timings timings;
extractor->extractFromDetections(frame, detections, det_embs, timings);

// Feed cosine distance matrix directly into Hungarian / ByteTrack / BoT-SORT association
cv::Mat cost_matrix =
    feature_extractor::computeCosineDistanceMatrix(track_embs, det_embs, 1.0F);
```

### 4. Run Demos, Equivalence Tests & Benchmarks

```bash
bash demos/run_demo.sh -d cpu -o /path/to/onnxruntime
uv run pytest python/tests/ -q
uv run pytest tests/test_equivalence.py -s
bash benchmarks/run_benchmarks.sh -d cpu -n 20 -c 5 -b "1 8" -o /path/to/onnxruntime
```

---

## Verification & Results

### Cross-Runtime Equivalence (`tests/test_equivalence.py`)

Measured on real `assets/drone_street.jpg` crops:

| Model | Backend | Min Cos (PyTorch vs Py) | Min Cos (Py vs C++) | Min Cos (PyTorch vs C++) | Py Latency (ms) | C++ Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `dinov2_vits14_reg.onnx` | `dinov2` | **1.000000** | **1.000000** | **1.000000** | 307.07 | 357.18 |
| `mobilenetv3_small_100.onnx` | `generic` | **1.000000** | **1.000000** | **1.000000** | 37.79 | 24.31 |

### CPU Benchmarks (`benchmarks/results/results.md`)

`Intel(R) Xeon(R) CPU @ 2.00GHz` (4 cores), 5 iterations, 1 warmup, `CPUExecutionProvider`:

| Model | Backend | Runtime | Batch | Mean (ms) | Median (ms) | Batches/s | Images/s |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `dinov2_vits14_reg.onnx` | `dinov2` | cpp | 1 | 61.06 | 58.95 | 16.38 | 16.38 |
| `dinov2_vits14_reg.onnx` | `dinov2` | python | 1 | 155.46 | 156.08 | 6.43 | 6.43 |
| `dinov2_vits14_reg.onnx` | `dinov2` | cpp | 8 | 408.70 | 419.99 | 2.45 | 19.57 |
| `dinov2_vits14_reg.onnx` | `dinov2` | python | 8 | 471.09 | 474.80 | 2.12 | 16.98 |
| `mobilenetv3_small_100.onnx` | `generic` | cpp | 1 | 9.74 | 8.05 | 102.68 | 102.68 |
| `mobilenetv3_small_100.onnx` | `generic` | python | 1 | 10.84 | 10.03 | 92.22 | 92.22 |
| `mobilenetv3_small_100.onnx` | `generic` | cpp | 8 | 86.62 | 80.96 | 11.54 | 92.36 |
| `mobilenetv3_small_100.onnx` | `generic` | python | 8 | 83.35 | 85.49 | 12.00 | 95.99 |

---

## Documentation & Changelog

- [Documentation (`docs/`)](docs/index.md) — Architecture, Installation, Quickstart, Configuration, C++20/Python APIs, Export Tools, and Benchmarks.
- [Changelog (`changes.md`)](changes.md)
- [Implementation Plan (`PLAN.md`)](PLAN.md)
