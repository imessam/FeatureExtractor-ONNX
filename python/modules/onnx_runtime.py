from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import onnxruntime as ort

from .types import Provider, TrtProfileConfig


def _format_shape(name: str, batch: int, channels: int, height: int, width: int) -> str:
    return f"{name}:{batch}x{channels}x{height}x{width}"


class OnnxRuntimeSession:
    """Shared ONNX Runtime session with TensorRT V2 profiles and FP16 I/O support."""

    def __init__(
        self,
        model_path: str,
        device: str = "gpu",
        try_provider: Provider = Provider.AUTO,
        trt_cache_path: str = "",
        trt_profile: Optional[TrtProfileConfig] = None,
    ) -> None:
        if not Path(model_path).exists():
            raise FileNotFoundError(f"OnnxRuntimeSession: model not found: {model_path}")

        self.try_provider = try_provider
        self.trt_cache_path = trt_cache_path
        self.trt_profile = trt_profile or TrtProfileConfig()

        providers = self._select_providers(device)
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(model_path, sess_options=sess_opts, providers=providers)
        active = self.session.get_providers()
        self.active_provider = active[0] if active else "CPUExecutionProvider"

        input_meta = self.session.get_inputs()[0]
        self.input_name: str = input_meta.name
        self.input_shape: List[Union[int, str, None]] = list(input_meta.shape)
        self.input_type: str = input_meta.type
        self.output_names: List[str] = [out.name for out in self.session.get_outputs()]

    def _build_trt_provider(self) -> Tuple[str, dict]:
        opts = {
            "trt_fp16_enable": True,
        }
        if self.trt_cache_path:
            Path(self.trt_cache_path).mkdir(parents=True, exist_ok=True)
            opts["trt_engine_cache_enable"] = True
            opts["trt_engine_cache_path"] = self.trt_cache_path
        prof = self.trt_profile
        if prof.height > 0 and prof.width > 0 and prof.channels > 0 and prof.input_name:
            opts["trt_profile_min_shapes"] = _format_shape(
                prof.input_name, prof.min_batch, prof.channels, prof.height, prof.width
            )
            opts["trt_profile_opt_shapes"] = _format_shape(
                prof.input_name, prof.opt_batch, prof.channels, prof.height, prof.width
            )
            opts["trt_profile_max_shapes"] = _format_shape(
                prof.input_name, prof.max_batch, prof.channels, prof.height, prof.width
            )
        return ("TensorrtExecutionProvider", opts)

    def _select_providers(self, device: str) -> List[Union[str, Tuple[str, dict]]]:
        dev_lower = device.strip().lower()
        if dev_lower == "cpu" or self.try_provider == Provider.CPU:
            return ["CPUExecutionProvider"]

        available = set(ort.get_available_providers())
        providers: List[Union[str, Tuple[str, dict]]] = []

        if self.try_provider == Provider.TENSORRT:
            if "TensorrtExecutionProvider" in available:
                providers.append(self._build_trt_provider())
            if "CUDAExecutionProvider" in available:
                providers.append("CUDAExecutionProvider")
        elif self.try_provider == Provider.CUDA:
            if "CUDAExecutionProvider" in available:
                providers.append("CUDAExecutionProvider")
        else:
            if "TensorrtExecutionProvider" in available:
                providers.append(self._build_trt_provider())
            if "CUDAExecutionProvider" in available:
                providers.append("CUDAExecutionProvider")

        providers.append("CPUExecutionProvider")
        return providers

    def has_static_batch_one(self) -> bool:
        return len(self.input_shape) > 0 and self.input_shape[0] == 1

    def warmup(self) -> None:
        if len(self.input_shape) != 4:
            return
        channels = (
            int(self.input_shape[1])
            if isinstance(self.input_shape[1], int) and self.input_shape[1] > 0
            else (self.trt_profile.channels or 3)
        )
        height = (
            int(self.input_shape[2])
            if isinstance(self.input_shape[2], int) and self.input_shape[2] > 0
            else (self.trt_profile.height or 224)
        )
        width = (
            int(self.input_shape[3])
            if isinstance(self.input_shape[3], int) and self.input_shape[3] > 0
            else (self.trt_profile.width or 224)
        )
        dummy = np.zeros((1, channels, height, width), dtype=np.float32)
        self.run(dummy)

    def run(self, batch_tensor: np.ndarray) -> List[np.ndarray]:
        feed = np.ascontiguousarray(batch_tensor, dtype=np.float32)
        if "float16" in self.input_type:
            feed = feed.astype(np.float16)
        outputs = self.session.run(self.output_names, {self.input_name: feed})
        return [np.asarray(out, dtype=np.float32) for out in outputs]
