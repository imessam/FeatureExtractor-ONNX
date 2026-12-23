from __future__ import annotations

import os
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from cv_core.config import ConfigLoader

from .config import FeatureConfig
from .onnx_runtime import OnnxRuntimeSession
from .similarity import l2_normalize
from .types import FeatureVector, PoolingMode, ResizeMode, Timings, TrtProfileConfig
from .utils import crop_detection, pack_nchw_batch, pool_sequence_tokens

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_project_path(raw_path: str) -> str:
    candidate = Path(raw_path)
    if candidate.is_absolute() or candidate.exists():
        return raw_path
    joined = _REPO_ROOT / candidate
    if joined.exists():
        return str(joined)
    return raw_path


def _extract_backend_from_filename(yaml_path: str) -> str:
    stem = Path(yaml_path).stem.lower()
    match = re.match(r"^config_([a-z0-9_]+)$", stem)
    return match.group(1) if match else ""


class IFeatureExtractor(ABC):
    """Abstract base interface for all Python feature extractors."""

    @abstractmethod
    def warmup(self) -> None: ...

    @abstractmethod
    def extract(self, images: Sequence[np.ndarray]) -> Tuple[List[FeatureVector], Timings]: ...

    @abstractmethod
    def extract_one(self, image: np.ndarray) -> Tuple[FeatureVector, Timings]: ...

    @abstractmethod
    def extract_from_detections(
        self, frame: np.ndarray, detections: Sequence[object]
    ) -> Tuple[List[FeatureVector], Timings]: ...

    @property
    @abstractmethod
    def backend_name(self) -> str: ...

    @property
    @abstractmethod
    def active_provider(self) -> str: ...

    @property
    @abstractmethod
    def input_width(self) -> int: ...

    @property
    @abstractmethod
    def input_height(self) -> int: ...


class BaseOnnxExtractor(IFeatureExtractor):
    """Template Method base class owning session, batch chunking, L2 norm, and timings."""

    def __init__(
        self,
        config: FeatureConfig,
        backend_name: str,
        default_mean: Tuple[float, float, float],
        default_std: Tuple[float, float, float],
        fallback_height: int,
        fallback_width: int,
        default_resize_mode: ResizeMode,
    ) -> None:
        config.validate()
        self._backend_name = backend_name
        self._mean = config.parse_float3("mean", default_mean)
        self._std = config.parse_float3("std", default_std)
        self._resize_mode = (
            config.resize_mode() if config.param("resize_mode") else default_resize_mode
        )
        self._pooling_mode = config.pooling_mode()
        self._l2_normalize = config.l2_normalize()
        self._max_batch_size = config.max_batch_size()
        self._min_box_size = config.min_box_size()
        self._crop_padding = config.crop_padding()

        cfg_w = config.input_width()
        cfg_h = config.input_height()
        trt_profile = TrtProfileConfig(
            min_batch=1,
            opt_batch=max(1, min(config.opt_batch_size(), self._max_batch_size)),
            max_batch=self._max_batch_size,
            channels=3,
            height=cfg_h if cfg_h > 0 else fallback_height,
            width=cfg_w if cfg_w > 0 else fallback_width,
            input_name="input",
        )

        resolved_model = _resolve_project_path(config.model_path())
        self._session = OnnxRuntimeSession(
            model_path=resolved_model,
            device=config.device(),
            provider=config.provider(),
            trt_cache_path=config.trt_cache_path(),
            trt_profile=trt_profile,
            auto_warmup=False,
        )

        shape = self._session.input_shape
        if len(shape) == 4:
            self._input_channels = (
                int(shape[1]) if isinstance(shape[1], int) and shape[1] > 0 else 3
            )
            self._input_height = (
                int(shape[2]) if isinstance(shape[2], int) and shape[2] > 0 else trt_profile.height
            )
            self._input_width = (
                int(shape[3]) if isinstance(shape[3], int) and shape[3] > 0 else trt_profile.width
            )
        else:
            self._input_channels = 3
            self._input_height = trt_profile.height
            self._input_width = trt_profile.width

        if self._input_height <= 0 or self._input_width <= 0:
            raise ValueError("BaseOnnxExtractor: unable to determine valid input dimensions")

        self._session.warmup()

    @abstractmethod
    def _pool_output(
        self,
        outputs: List[np.ndarray],
        batch_idx: int,
        mask: Optional[np.ndarray],
    ) -> List[float]: ...

    def _run_chunk(
        self,
        crops: Sequence[np.ndarray],
        masks: Sequence[Optional[np.ndarray]],
        out_features: List[FeatureVector],
        timings: Timings,
    ) -> None:
        t0 = time.perf_counter()
        batch = pack_nchw_batch(
            crops,
            self._input_width,
            self._input_height,
            self._input_channels,
            self._resize_mode,
            self._mean,
            self._std,
        )
        t1 = time.perf_counter()
        outputs = self._session.run(batch)
        t2 = time.perf_counter()
        for idx in range(len(crops)):
            data = self._pool_output(outputs, idx, masks[idx])
            if self._l2_normalize:
                data = l2_normalize(data)
            out_features.append(FeatureVector(data=data, valid=bool(data)))
        t3 = time.perf_counter()
        timings.preprocess += (t1 - t0) * 1000.0
        timings.ort_run += (t2 - t1) * 1000.0
        timings.postprocess += (t3 - t2) * 1000.0

    def warmup(self) -> None:
        self._session.warmup()

    def extract_one(self, image: np.ndarray) -> Tuple[FeatureVector, Timings]:
        features, timings = self.extract([image])
        return (features[0] if features else FeatureVector()), timings

    def extract(self, images: Sequence[np.ndarray]) -> Tuple[List[FeatureVector], Timings]:
        timings = Timings()
        if not images:
            return [], timings

        t_start = time.perf_counter()
        chunk_size = 1 if self._session.has_static_batch_one() else max(1, self._max_batch_size)
        features: List[FeatureVector] = []
        for offset in range(0, len(images), chunk_size):
            chunk = images[offset : offset + chunk_size]
            self._run_chunk(chunk, [None] * len(chunk), features, timings)
        timings.total = (time.perf_counter() - t_start) * 1000.0
        return features, timings

    def extract_from_detections(
        self, frame: np.ndarray, detections: Sequence[object]
    ) -> Tuple[List[FeatureVector], Timings]:
        features = [FeatureVector() for _ in detections]
        timings = Timings()
        if not detections or frame is None or frame.size == 0:
            return features, timings

        t_start = time.perf_counter()
        t_crop = time.perf_counter()
        valid_crops: List[np.ndarray] = []
        valid_masks: List[Optional[np.ndarray]] = []
        valid_indices: List[int] = []
        for idx, det in enumerate(detections):
            result = crop_detection(frame, det, self._crop_padding, self._min_box_size)
            if result is not None:
                crop, mask = result
                valid_crops.append(crop)
                valid_masks.append(mask)
                valid_indices.append(idx)
        timings.preprocess += (time.perf_counter() - t_crop) * 1000.0

        if valid_crops:
            chunk_size = (
                1 if self._session.has_static_batch_one() else max(1, self._max_batch_size)
            )
            extracted: List[FeatureVector] = []
            for offset in range(0, len(valid_crops), chunk_size):
                self._run_chunk(
                    valid_crops[offset : offset + chunk_size],
                    valid_masks[offset : offset + chunk_size],
                    extracted,
                    timings,
                )
            for out_idx, feat in zip(valid_indices, extracted):
                features[out_idx] = feat

        timings.total = (time.perf_counter() - t_start) * 1000.0
        return features, timings

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def active_provider(self) -> str:
        return self._session.active_provider

    @property
    def input_width(self) -> int:
        return self._input_width

    @property
    def input_height(self) -> int:
        return self._input_height


class ExtractorDinov2(BaseOnnxExtractor):
    _DEFAULT_MEAN = (0.485, 0.456, 0.406)
    _DEFAULT_STD = (0.229, 0.224, 0.225)
    _DEFAULT_SIZE = 224

    def __init__(self, config: FeatureConfig) -> None:
        super().__init__(
            config,
            "dinov2",
            self._DEFAULT_MEAN,
            self._DEFAULT_STD,
            self._DEFAULT_SIZE,
            self._DEFAULT_SIZE,
            ResizeMode.LETTERBOX,
        )
        patch_raw = config.extra_param("patch_size")
        self._patch_size = int(patch_raw) if patch_raw else 14
        prefix_raw = config.extra_param("num_prefix_tokens")
        self._num_prefix_tokens = int(prefix_raw) if prefix_raw else 1

        if self._patch_size <= 0:
            raise ValueError("ExtractorDinov2: 'patch_size' must be > 0")
        if self._num_prefix_tokens < 0:
            raise ValueError("ExtractorDinov2: 'num_prefix_tokens' must be >= 0")
        if self._pooling_mode in (
            PoolingMode.MEAN,
            PoolingMode.MASK_MEAN,
            PoolingMode.CLS_AND_MEAN,
        ) and (
            self.input_height % self._patch_size != 0
            or self.input_width % self._patch_size != 0
        ):
            raise ValueError(
                "ExtractorDinov2: input height and width must be divisible by patch_size"
            )
        self._grid_h = self.input_height // self._patch_size
        self._grid_w = self.input_width // self._patch_size

    def _pool_output(
        self,
        outputs: List[np.ndarray],
        batch_idx: int,
        mask: Optional[np.ndarray],
    ) -> List[float]:
        if not outputs:
            raise RuntimeError("ExtractorDinov2: model produced no outputs")
        return pool_sequence_tokens(
            outputs[0],
            batch_idx,
            self._pooling_mode,
            self._num_prefix_tokens,
            self._grid_h,
            self._grid_w,
            mask,
        )


class ExtractorOsnet(BaseOnnxExtractor):
    _DEFAULT_MEAN = (0.485, 0.456, 0.406)
    _DEFAULT_STD = (0.229, 0.224, 0.225)
    _DEFAULT_HEIGHT = 256
    _DEFAULT_WIDTH = 128

    def __init__(self, config: FeatureConfig) -> None:
        super().__init__(
            config,
            "osnet",
            self._DEFAULT_MEAN,
            self._DEFAULT_STD,
            self._DEFAULT_HEIGHT,
            self._DEFAULT_WIDTH,
            ResizeMode.STRETCH,
        )

    def _pool_output(
        self,
        outputs: List[np.ndarray],
        batch_idx: int,
        mask: Optional[np.ndarray],
    ) -> List[float]:
        if not outputs:
            raise RuntimeError("ExtractorOsnet: model produced no outputs")
        return pool_sequence_tokens(outputs[0], batch_idx, self._pooling_mode, 0, 0, 0, mask)


class ExtractorClip(BaseOnnxExtractor):
    _DEFAULT_MEAN = (0.48145466, 0.4578275, 0.40821073)
    _DEFAULT_STD = (0.26862954, 0.26130258, 0.27577711)
    _DEFAULT_SIZE = 224

    def __init__(self, config: FeatureConfig) -> None:
        super().__init__(
            config,
            "clip",
            self._DEFAULT_MEAN,
            self._DEFAULT_STD,
            self._DEFAULT_SIZE,
            self._DEFAULT_SIZE,
            ResizeMode.CENTER_CROP,
        )

    def _pool_output(
        self,
        outputs: List[np.ndarray],
        batch_idx: int,
        mask: Optional[np.ndarray],
    ) -> List[float]:
        if not outputs:
            raise RuntimeError("ExtractorClip: model produced no outputs")
        return pool_sequence_tokens(outputs[0], batch_idx, self._pooling_mode, 1, 0, 0, mask)


class ExtractorGeneric(BaseOnnxExtractor):
    _DEFAULT_MEAN = (0.485, 0.456, 0.406)
    _DEFAULT_STD = (0.229, 0.224, 0.225)
    _DEFAULT_SIZE = 224

    def __init__(self, config: FeatureConfig) -> None:
        super().__init__(
            config,
            "generic",
            self._DEFAULT_MEAN,
            self._DEFAULT_STD,
            self._DEFAULT_SIZE,
            self._DEFAULT_SIZE,
            ResizeMode.LETTERBOX,
        )

    def _pool_output(
        self,
        outputs: List[np.ndarray],
        batch_idx: int,
        mask: Optional[np.ndarray],
    ) -> List[float]:
        if not outputs:
            raise RuntimeError("ExtractorGeneric: model produced no outputs")
        return pool_sequence_tokens(outputs[0], batch_idx, self._pooling_mode, 0, 0, 0, mask)


Creator = Callable[[FeatureConfig], IFeatureExtractor]


class FeatureExtractorFactory:
    """Factory creating Python IFeatureExtractor instances from config, YAML, or env var."""

    _registry: Dict[str, Creator] = {
        "dinov2": ExtractorDinov2,
        "osnet": ExtractorOsnet,
        "clip": ExtractorClip,
        "generic": ExtractorGeneric,
    }

    @classmethod
    def register_backend(cls, name: str, creator: Creator) -> None:
        key = name.strip().lower()
        if not key:
            raise ValueError("Backend name must be non-empty")
        cls._registry[key] = creator

    @classmethod
    def registered_backends(cls) -> List[str]:
        return sorted(cls._registry.keys())

    @classmethod
    def create(cls, config: FeatureConfig) -> IFeatureExtractor:
        config.validate()
        backend = config.get_backend_name().strip().lower()
        if backend not in cls._registry:
            raise ValueError(f"FeatureExtractorFactory: unknown backend '{backend}'")
        return cls._registry[backend](config)

    @classmethod
    def create_from_yaml(
        cls, yaml_path: str, backend_override: str = ""
    ) -> IFeatureExtractor:
        config = FeatureConfig()
        ConfigLoader.load_from_yaml_file(config, yaml_path)
        if backend_override:
            lower = backend_override.strip().lower()
            if lower not in config.str_to_enum:
                raise ValueError(f"Unknown backend override '{backend_override}'")
            config.set_backend(lower)
        else:
            extracted = _extract_backend_from_filename(yaml_path)
            if extracted in config.str_to_enum:
                config.set_backend(extracted)
        return cls.create(config)

    @classmethod
    def create_from_env(cls, backend_override: str = "") -> IFeatureExtractor:
        config = FeatureConfig()
        explicit = ConfigLoader._NO_EXPLICIT_BACKEND
        target = backend_override.strip().lower()
        if not target:
            target = os.environ.get(config.backend_env_key, "").strip().lower()
        if target:
            if target not in config.str_to_enum:
                raise ValueError(f"Unknown backend '{target}'")
            explicit = config.str_to_enum[target]
        ConfigLoader.load(config, explicit)
        return cls.create(config)
