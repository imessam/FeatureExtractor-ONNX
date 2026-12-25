# Changelog

All notable changes to **FeatureExtractor-ONNX** are documented here.

## [0.1.0] - 2026-12-23

### Changed
- Upgraded C++ library and tests to **C++23** (`cxx_std_23`), restored `cpp/cmake/common.cmake` (`include_guard(GLOBAL)` + `find_package(OpenCV REQUIRED)` with zero global options/standards), and adopted `std::expected<T, FeatureError>` (`FeatureTypeUtils`, `FeatureUtils`, `Similarity`, `PrivateTag` `create()` factories), zero throws, zero mutable out-parameters, and zero anonymous namespaces across C++ code.
- Bumped `libs/DetectionData`, `libs/Config`, and `libs/OnnxRuntime` submodules to their C++23 refactored commits and cleaned `.clang-tidy` `HeaderFilterRegex`.
- Migrated `libs/DetectionData`, `libs/Config`, `Logger` adapter, and `OnnxRuntimeSession` onto the standalone `OnnxRuntime`, `Config`, `DetectionData`, and `Logger` git submodules.
- Refactored CMake to follow `Template_cpp_python` (zero global CMake options — only `ENABLE_TESTS` — per-target `cxx_std_23`, root `.clang-tidy`).
- Added GitHub Actions CI workflow (`.github/workflows/ci.yml`) with recursive submodule checkout, C++ build/`ctest`/`clang-tidy`, Python `pytest`, and `mkdocs build --strict`.

### Added
- Initial standalone C++20 and Python multi-model feature extraction library backed by ONNX Runtime (`TensorRT V2` dynamic-batch profiles with FP16 engine cache, `CUDA`, and `CPU` providers).
- Four factory-registered backends (`FEATURE_BACKEND=dinov2|osnet|clip|generic` and YAML configuration via `libs/Config`):
  - `ExtractorDinov2`: DINOv2 / DINOv2-register ViT models supporting 2D CLS `[B, D]` and 3D sequence `[B, T, D]` pooling (`cls`, `mean`, `cls_and_mean`, `mask_mean`).
  - `ExtractorOsnet`: OSNet / FastReID lightweight Re-ID CNN models (`256×128`, `stretch`).
  - `ExtractorClip`: CLIP / SigLIP / MobileCLIP vision encoders (`224×224`, `center_crop`, CLIP mean/std overridable in YAML).
  - `ExtractorGeneric`: YAML-driven `timm` / `torchvision` backbones (MobileNetV3, ConvNeXt, ResNet, etc.).
- Shared `libs/DetectionData` integration (`extractFromDetections` with padding, `min_box_size`, and mask-guided pooling) and `libs/Config` YAML/env loader.
- Similarity utilities (`l2Normalize`, `cosineSimilarity`, `cosineDistance`, `computeCosineDistanceMatrix`, `updateEmaEmbedding`) in C++20 and Python.
- Model export scripts (`tools/export_dinov2.py`, `tools/export_timm.py`, `tools/export_osnet.py`, `tools/export_fp16.py`).
- C++20 CLI (`feature_extract_cli`), side-by-side visualization demos (`feature_demo`, `python/demo.py`, `demos/run_demo.sh`), and cross-runtime benchmarking suite (`feature_benchmark`, `python/benchmarks/benchmark.py`, `benchmarks/generate_report.py`, `benchmarks/run_benchmarks.sh`).
- Synthetic-ONNX C++ GTest and Python `pytest` suites plus PyTorch ↔ Python ONNX ↔ C++ ONNX equivalence verification (`tests/test_equivalence.py`).
- MkDocs Material documentation and GitHub Pages deployment workflow.
