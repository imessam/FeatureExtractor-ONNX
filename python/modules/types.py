from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List


class Provider(str, Enum):
    AUTO = "auto"
    TENSORRT = "tensorrt"
    CUDA = "cuda"
    CPU = "cpu"


class ResizeMode(str, Enum):
    STRETCH = "stretch"
    LETTERBOX = "letterbox"
    CENTER_CROP = "center_crop"


class PoolingMode(str, Enum):
    NONE = "none"
    CLS = "cls"
    MEAN = "mean"
    MASK_MEAN = "mask_mean"
    CLS_AND_MEAN = "cls_and_mean"


def provider_from_string(value: str) -> Provider:
    lower = value.strip().lower()
    if lower in ("", "auto"):
        return Provider.AUTO
    if lower in ("tensorrt", "trt"):
        return Provider.TENSORRT
    if lower in ("cuda", "gpu"):
        return Provider.CUDA
    if lower == "cpu":
        return Provider.CPU
    raise ValueError(
        f"Unsupported provider '{value}'. Expected auto, tensorrt, cuda, or cpu."
    )


def resize_mode_from_string(value: str) -> ResizeMode:
    lower = value.strip().lower()
    if lower == "stretch":
        return ResizeMode.STRETCH
    if lower in ("", "letterbox"):
        return ResizeMode.LETTERBOX
    if lower in ("center_crop", "centercrop"):
        return ResizeMode.CENTER_CROP
    raise ValueError(
        f"Unsupported resize_mode '{value}'. Expected stretch, letterbox, or center_crop."
    )


def pooling_mode_from_string(value: str) -> PoolingMode:
    lower = value.strip().lower()
    if lower in ("", "none"):
        return PoolingMode.NONE
    if lower == "cls":
        return PoolingMode.CLS
    if lower == "mean":
        return PoolingMode.MEAN
    if lower in ("mask_mean", "maskmean"):
        return PoolingMode.MASK_MEAN
    if lower in ("cls_and_mean", "cls+mean"):
        return PoolingMode.CLS_AND_MEAN
    raise ValueError(
        f"Unsupported pooling mode '{value}'. Expected none, cls, mean, mask_mean, or cls_and_mean."
    )


@dataclass
class Timings:
    preprocess: float = 0.0
    ort_run: float = 0.0
    postprocess: float = 0.0
    total: float = 0.0


@dataclass
class FeatureVector:
    data: List[float] = field(default_factory=list)
    valid: bool = False


@dataclass
class TrtProfileConfig:
    min_batch: int = 1
    opt_batch: int = 16
    max_batch: int = 32
    channels: int = 3
    height: int = 0
    width: int = 0
    input_name: str = "input"
