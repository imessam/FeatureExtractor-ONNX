# Changelog

All notable changes to **FeatureExtractor-ONNX** are tracked in [`changes.md` on GitHub](https://github.com/imessam/FeatureExtractor-ONNX/blob/main/changes.md).

## [0.1.0] - 2026-12-23

- Upgraded C++ library and tests to **C++23** (`cxx_std_23`), restored `cpp/cmake/common.cmake` (`include_guard(GLOBAL)` + `find_package(OpenCV REQUIRED)`), and adopted `std::expected<T, FeatureError>` (`FeatureTypeUtils`, `FeatureUtils`, `Similarity`, `PrivateTag` `create()` factories) with zero throws, zero mutable out-parameters, and zero anonymous namespaces.
- Migrated `DetectionData`, `Config`, `Logger`, and `OnnxRuntimeSession` onto standalone `OnnxRuntime`, `Config`, `DetectionData`, and `Logger` git submodules, refactored CMake to match `Template_cpp_python` (only `ENABLE_TESTS` option), and added GitHub Actions CI (`.github/workflows/ci.yml`).
- Initial standalone C++20 and Python multi-model feature extraction library backed by ONNX Runtime (`TensorRT V2` dynamic-batch profiles with FP16 engine cache, `CUDA`, and `CPU` providers).
- Four factory-registered backends (`FEATURE_BACKEND=dinov2|osnet|clip|generic` and YAML configuration via `libs/Config`): `ExtractorDinov2`, `ExtractorOsnet`, `ExtractorClip`, and `ExtractorGeneric`.
- Shared `libs/DetectionData` integration (`extractFromDetections` with padding, `min_box_size`, and mask-guided `mask_mean` patch pooling).
- Similarity utilities (`l2Normalize`, `cosineSimilarity`, `cosineDistance`, `computeCosineDistanceMatrix`, `updateEmaEmbedding`) in C++20 and Python.
- Model export scripts (`tools/export_dinov2.py`, `tools/export_timm.py`, `tools/export_osnet.py`, `tools/export_fp16.py`), C++/Python demos, cross-runtime benchmarking suite, unit tests, and PyTorch ↔ Python ONNX ↔ C++ ONNX equivalence verification.
- MkDocs Material documentation and GitHub Pages deployment workflow.
