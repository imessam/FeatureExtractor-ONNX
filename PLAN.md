# FeatureExtractor-ONNX Implementation Plan

Unified **C++20** and **Python** ONNX Runtime feature extraction and Re-ID library supporting **DINOv2 / DINOv2-reg**, **OSNet / FastReID**, **CLIP / SigLIP / MobileCLIP**, and **generic `timm` / `torchvision`** backbones behind a YAML + `FEATURE_BACKEND` Factory architecture matching `DetectionCPP`, `RF-DETR-ONNX`, and `YOLO-ONNX`.

## Phase 1: Repository, Shared Libraries & Configuration
- [x] Create public repository `imessam/FeatureExtractor-ONNX` and branch `feat/initial-feature-extractor-onnx`
- [x] Copy byte-for-byte identical `libs/DetectionData` (with OpenCV-free `Mask`) and `libs/Config` (C++20)
- [ ] Add `.gitignore`, `LICENSE`, sample assets, and YAML presets (`config_dinov2.yaml`, `config_osnet.yaml`, `config_clip.yaml`, `config_generic.yaml`)
- [ ] Implement `FeatureConfig` (`FEATURE_BACKEND=dinov2|osnet|clip|generic`) with typed accessors and validation

## Phase 2: Dynamic-Batch ONNX Runtime & Similarity Utilities
- [ ] Implement hardened `OnnxRuntimeSession` with process-wide `Ort::Env`, `Provider` filter (`AUTO`, `TensorRT`, `CUDA`, `CPU`), TensorRT V2 dynamic-batch optimization profiles (`min`/`opt`/`max`), FP16 engine caching, and IEEE-754 FP16 conversion
- [ ] Implement `utils` (`prepareCrop`, `packNchwBatch`, `cropDetection`, `poolSequenceTokens` with `CLS`/`MEAN`/`MASK_MEAN`/`CLS_AND_MEAN`)
- [ ] Implement `similarity` (`l2Normalize`, `cosineSimilarity`, `cosineDistance`, `computeCosineDistanceMatrix`, `updateEmaEmbedding`)

## Phase 3: Extractor Backends, Factory & C++20 Build
- [ ] Implement `IFeatureExtractor` and Template Method `BaseOnnxExtractor` (automatic mini-batch chunking, static-batch-1 fallback, `extractFromDetections` with 1-to-1 alignment, L2 norm, timings)
- [ ] Implement `ExtractorDinov2`, `ExtractorOsnet`, `ExtractorClip`, `ExtractorGeneric`
- [ ] Implement lazy-registered `FeatureExtractorFactory` (`registerBackend`, `create`, `createFromYaml`, `createFromEnv`)
- [ ] Configure C++20 CMake build (`ENABLE_TESTS`, `ENABLE_EXAMPLES`, `ENABLE_BENCHMARKS`, optional `imessam/Logger`, opt-in `ENABLE_CLANG_TIDY=OFF`) with **0 `clang-tidy` warnings** using `private: static constexpr` member constants

## Phase 4: Python Parity & Fresh ONNX Exporters
- [ ] Implement `python/modules/{types,config,onnx_runtime,utils,similarity,extractors}.py` mirroring the C++ API
- [ ] Add fresh exporters (`tools/export_dinov2.py`, `tools/export_timm.py`, `tools/export_osnet.py`, `tools/export_fp16.py`) with dynamic batch axes (`dynamo=False`)

## Phase 5: Verification, PyTorch Equivalence, Demos & Benchmarks
- [ ] Verify **0 `clang-tidy` warnings** under `-DENABLE_CLANG_TIDY=ON`
- [ ] Export real `dinov2_vits14_reg.onnx` (`140x140`) and `mobilenetv3_small_100.onnx` (`224x224`) (gitignored)
- [ ] Pass C++ GTest suite (`test_config`, `test_similarity`, `test_factory`, `test_extractors` incl. `MASK_MEAN` & real models) and Python `pytest python/tests/`
- [ ] Verify PyTorch vs. Python ONNX vs. C++ ONNX cosine similarity >= 0.999 (`tests/test_equivalence.py`)
- [ ] Run C++/Python demos (`demos/run_demo.sh`) and batched CPU benchmarks (`benchmarks/run_benchmarks.sh -b "1 8"`)

## Phase 6: Documentation, Hygiene Audit & Pull Request
- [ ] Add `changes.md`, MkDocs Material site (`mkdocs.yml`, `docs/`, `.github/workflows/deploy-docs.yml`), and comprehensive `README.md` with real accuracy & benchmark tables
- [ ] Verify `mkdocs build --strict` and byte-for-byte `libs/DetectionData` parity across all 4 repos
- [ ] Audit staged files (zero `.onnx`/`.pt`/`.pth`/`.engine`/`.json`/`build/`/`site/`), commit, push feature branch, and open PR #1 into `main`
