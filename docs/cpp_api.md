# C++23 API Reference

All fallible C++23 APIs return `std::expected<T, FeatureError>` with zero library exceptions, zero mutable output parameters, and zero anonymous namespaces.

## Factory & Extractors

```cpp
#include "feature_extractor/extractor_factory.hpp"
#include "feature_extractor/similarity.hpp"

auto extractor = feature_extractor::FeatureExtractorFactory::createFromYaml(
    "configs/config_dinov2.yaml");
if (!extractor) {
  return 1;
}

auto result = (*extractor)->extractFromDetections(frame, detections);
if (!result) {
  return 1;
}

auto cost_matrix =
    feature_extractor::Similarity::computeCosineDistanceMatrix(
        track_embs, result->features, 1.0F);
```

## Core Types

- `FeatureError`: `enum class` (`ConfigError`, `InvalidConfig`, `UnknownBackend`, `InvalidBackend`, `InvalidResizeMode`, `InvalidPoolingMode`, `InvalidImage`, `InvalidInput`, `DimensionMismatch`, `InvalidParameter`, `OnnxRuntimeError`, `EmptyModelOutput`, `InvalidOutputShape`, `IoError`).
- `FeatureTypeUtils`: `errorToString(...)`, `resizeModeFromString(...)`, `resizeModeToString(...)`, `poolingModeFromString(...)`, `poolingModeToString(...)`.
- `IFeatureExtractor`: `warmup()`, `extract(image)`, `extract(images)`, `extractFromDetections(frame, detections)`, `backendName()`, `activeProvider()`, `inputWidth()`, `inputHeight()`.
- `SingleExtractionResult`: `{FeatureVector feature; Timings timings;}`.
- `BatchExtractionResult`: `{std::vector<FeatureVector> features; Timings timings;}`.
- `CropResult`: `{cv::Mat crop; detectiondata::Mask mask; bool valid;}`.
- `FeatureVector`: `{std::vector<float> data; bool valid;}`.
- `Timings`: `{float preprocess, ort_run, postprocess, total;}` (milliseconds).
- `PoolingMode`: `NONE`, `CLS`, `MEAN`, `MASK_MEAN`, `CLS_AND_MEAN`.
- `ResizeMode`: `STRETCH`, `LETTERBOX`, `CENTER_CROP`.

## Utility Classes

- `FeatureUtils` (`utils.hpp`): `prepareCrop(...)`, `packNchwBatch(...)`, `cropDetection(...)`, `poolSequenceTokens(...)`.
- `Similarity` (`similarity.hpp`): `l2Normalized(...)`, `cosineSimilarity(...)`, `cosineDistance(...)`, `computeCosineDistanceMatrix(...)`, `updateEmaEmbedding(...)`.
