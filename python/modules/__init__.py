import os
import sys

for _sub in ("OnnxRuntime", "Config", "DetectionData"):
    _py_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "libs", _sub, "python")
    )
    if os.path.isdir(_py_dir) and _py_dir not in sys.path:
        sys.path.insert(0, _py_dir)

from .config import FeatureConfig  # noqa: E402
from .extractors import (  # noqa: E402
    BaseOnnxExtractor,
    ExtractorClip,
    ExtractorDinov2,
    ExtractorGeneric,
    ExtractorOsnet,
    FeatureExtractorFactory,
    IFeatureExtractor,
)
from .similarity import (
    compute_cosine_distance_matrix,
    cosine_distance,
    cosine_similarity,
    l2_normalize,
    update_ema_embedding,
)
from .types import FeatureVector, PoolingMode, Provider, ResizeMode, Timings, TrtProfileConfig

__all__ = [
    "BaseOnnxExtractor",
    "ExtractorClip",
    "ExtractorDinov2",
    "ExtractorGeneric",
    "ExtractorOsnet",
    "FeatureConfig",
    "FeatureExtractorFactory",
    "FeatureVector",
    "IFeatureExtractor",
    "PoolingMode",
    "Provider",
    "ResizeMode",
    "Timings",
    "TrtProfileConfig",
    "compute_cosine_distance_matrix",
    "cosine_distance",
    "cosine_similarity",
    "l2_normalize",
    "update_ema_embedding",
]
