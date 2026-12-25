# Architecture

FeatureExtractor-ONNX follows the exact layered architecture of `DetectionCPP`, `RF-DETR-ONNX`, and `YOLO-ONNX`.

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
    BASE --> SIM["Similarity Helpers (L2 / Cosine / EMA)"]
```

## Key Design Principles

- **Template Method (`BaseOnnxExtractor`)**: owns session lifetime, dynamic-batch chunking (with static-batch-1 fallback), detection cropping, mask alignment, L2 normalization, and per-stage latency timings (`preprocess`, `ort_run`, `postprocess`, `total`).
- **Strategy & Factory (`FeatureExtractorFactory`)**: thread-safe lazy registry mapping `"dinov2"`, `"osnet"`, `"clip"`, and `"generic"` (plus custom user backends via `registerBackend`).
- **Cross-Language Parity**: Python (`python/modules/`) mirrors C++20 (`cpp/include/feature_extractor/` + `cpp/src/`) preprocessing, rounding, mask-area resizing, and pooling token math.
- **Static Analysis Standards**: C++20 compiles cleanly with `clang-tidy` (0 warnings), `private: static constexpr` class constants, `std::span`/`std::array`, and zero `const_cast`/`reinterpret_cast` in library code.
