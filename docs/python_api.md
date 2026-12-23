# Python API Reference

```python
from modules import (
    FeatureConfig,
    FeatureExtractorFactory,
    compute_cosine_distance_matrix,
    cosine_similarity,
    update_ema_embedding,
)

extractor = FeatureExtractorFactory.create_from_yaml("configs/config_dinov2.yaml")
features, timings = extractor.extract_from_detections(frame, detections)
sim = cosine_similarity(features[0].data, features[1].data)
```

## Public Symbols (`modules`)

- `FeatureExtractorFactory`: `create(config)`, `create_from_yaml(path, backend_override="")`, `create_from_env(backend_override="")`, `register_backend(name, creator)`, `registered_backends()`.
- `BaseOnnxExtractor`, `ExtractorDinov2`, `ExtractorOsnet`, `ExtractorClip`, `ExtractorGeneric`.
- `FeatureConfig`, `FeatureVector`, `Timings`, `Provider`, `ResizeMode`, `PoolingMode`, `TrtProfileConfig`.
- `l2_normalize`, `cosine_similarity`, `cosine_distance`, `compute_cosine_distance_matrix`, `update_ema_embedding`.
