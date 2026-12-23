from __future__ import annotations

from pathlib import Path
from typing import Tuple

from cv_core.config import BaseConfig

from .types import (
    PoolingMode,
    Provider,
    ResizeMode,
    pooling_mode_from_string,
    provider_from_string,
    resize_mode_from_string,
)


def _parse_csv_float3(key: str, raw: str) -> Tuple[float, float, float]:
    cleaned = raw.replace("[", "").replace("]", "").replace(" ", "")
    parts = [part for part in cleaned.split(",") if part]
    if len(parts) != 3:
        raise ValueError(f"FeatureConfig: '{key}' must have exactly 3 comma-separated floats")
    try:
        return (float(parts[0]), float(parts[1]), float(parts[2]))
    except ValueError as exc:
        raise ValueError(f"FeatureConfig: invalid float in '{key}'") from exc


class FeatureConfig(BaseConfig):
    """Structured YAML/environment configuration for Python feature extractors."""

    BACKEND_DINOV2 = 0
    BACKEND_OSNET = 1
    BACKEND_CLIP = 2
    BACKEND_GENERIC = 3

    def __init__(self) -> None:
        super().__init__()
        self.str_to_enum = {
            "dinov2": self.BACKEND_DINOV2,
            "osnet": self.BACKEND_OSNET,
            "clip": self.BACKEND_CLIP,
            "generic": self.BACKEND_GENERIC,
        }
        self.enum_to_str = {val: key for key, val in self.str_to_enum.items()}
        self.backend_env_key = "FEATURE_BACKEND"
        self.default_backend = self.BACKEND_DINOV2
        self.backend = self.BACKEND_DINOV2

        repo_root = Path(__file__).resolve().parents[2]
        self.config_dir = str(repo_root / "configs")
        self.required_keys = ["model_path"]
        self.params = {
            "model_path": "",
            "device": "gpu",
            "provider": "auto",
            "trt_cache_path": "",
            "input_width": "0",
            "input_height": "0",
            "max_batch_size": "32",
            "opt_batch_size": "16",
            "resize_mode": "letterbox",
            "pooling": "none",
            "l2_normalize": "true",
            "min_box_size": "16",
            "crop_padding": "0.0",
            "mean": "",
            "std": "",
        }

    def param(self, key: str, fallback: str = "") -> str:
        return self.params.get(key, fallback)

    def extra_param(self, key: str, fallback: str = "") -> str:
        return self.extra_params.get(key, fallback)

    def model_path(self) -> str:
        return self.param("model_path")

    def device(self) -> str:
        return self.param("device", "gpu").strip().lower()

    def provider(self) -> Provider:
        return provider_from_string(self.param("provider", "auto"))

    def trt_cache_path(self) -> str:
        return self.param("trt_cache_path")

    def input_width(self) -> int:
        return int(self.param("input_width", "0"))

    def input_height(self) -> int:
        return int(self.param("input_height", "0"))

    def max_batch_size(self) -> int:
        return int(self.param("max_batch_size", "32"))

    def opt_batch_size(self) -> int:
        return int(self.param("opt_batch_size", "16"))

    def resize_mode(self) -> ResizeMode:
        return resize_mode_from_string(self.param("resize_mode", "letterbox"))

    def pooling_mode(self) -> PoolingMode:
        return pooling_mode_from_string(self.param("pooling", "none"))

    def l2_normalize(self) -> bool:
        return self.param("l2_normalize", "true").strip().lower() in (
            "true",
            "1",
            "yes",
            "on",
        )

    def min_box_size(self) -> int:
        return int(self.param("min_box_size", "16"))

    def crop_padding(self) -> float:
        return float(self.param("crop_padding", "0.0"))

    def parse_float3(
        self, key: str, fallback: Tuple[float, float, float]
    ) -> Tuple[float, float, float]:
        raw = self.param(key)
        if not raw:
            return fallback
        return _parse_csv_float3(key, raw)

    def validate(self) -> None:
        if not self.model_path():
            raise ValueError("FeatureConfig: required field 'model_path' is empty")
        if self.device() not in ("gpu", "cpu"):
            raise ValueError(
                f"FeatureConfig: unsupported device '{self.device()}'. Expected 'gpu' or 'cpu'."
            )
        self.provider()
        self.resize_mode()
        self.pooling_mode()

        if self.input_width() < 0 or self.input_height() < 0:
            raise ValueError("FeatureConfig: 'input_width' and 'input_height' must be >= 0")
        if self.max_batch_size() <= 0 or self.opt_batch_size() <= 0:
            raise ValueError("FeatureConfig: 'max_batch_size' and 'opt_batch_size' must be > 0")
        if self.min_box_size() < 0:
            raise ValueError("FeatureConfig: 'min_box_size' must be >= 0")
        if self.crop_padding() < 0.0:
            raise ValueError("FeatureConfig: 'crop_padding' must be >= 0.0")

        if self.param("mean"):
            _parse_csv_float3("mean", self.param("mean"))
        if self.param("std"):
            parsed_std = _parse_csv_float3("std", self.param("std"))
            if any(val <= 0.0 for val in parsed_std):
                raise ValueError("FeatureConfig: all 'std' values must be > 0")
