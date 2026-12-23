# C++20 API Reference

## Factory & Extractors

```cpp
#include "feature_extractor/extractor_factory.hpp"
#include "feature_extractor/similarity.hpp"

auto extractor = feature_extractor::FeatureExtractorFactory::createFromYaml(
    "configs/config_dinov2.yaml");

std::vector<feature_extractor::FeatureVector> features;
feature_extractor::Timings timings;
extractor->extractFromDetections(frame, detections, features, timings);

cv::Mat cost_matrix =
    feature_extractor::computeCosineDistanceMatrix(track_embs, features, 1.0F);
```

## Core Types

- `IFeatureExtractor`: `warmup()`, `extract(image, ...)`, `extract(images, ...)`, `extractFromDetections(frame, detections, ...)`, `backendName()`, `activeProvider()`, `inputWidth()`, `inputHeight()`.
- `FeatureVector`: `{std::vector<float> data; bool valid;}`.
- `Timings`: `{float preprocess, ort_run, postprocess, total;}` (milliseconds).
- `PoolingMode`: `NONE`, `CLS`, `MEAN`, `MASK_MEAN`, `CLS_AND_MEAN`.
- `ResizeMode`: `STRETCH`, `LETTERBOX`, `CENTER_CROP`.

## Similarity Helpers (`similarity.hpp`)

- `l2Normalize(std::vector<float> &vec)`
- `cosineSimilarity(std::span<const float> lhs, std::span<const float> rhs)`
- `cosineDistance(std::span<const float> lhs, std::span<const float> rhs)`
- `computeCosineDistanceMatrix(rows, cols, invalid_cost = 1.0F)`
- `updateEmaEmbedding(track_emb, obs_emb, alpha = 0.9F)`
