from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from cv_core.detection_data import BoundingBox, Detection
from onnx import TensorProto, helper

from modules import FeatureConfig, FeatureExtractorFactory, PoolingMode, cosine_similarity
from modules.utils import pool_sequence_tokens


def _make_synthetic_onnx(
    path: Path, height: int, width: int, dynamic_batch: bool, fp16: bool, op_type: str
) -> str:
    elem = TensorProto.FLOAT16 if fp16 else TensorProto.FLOAT
    batch_dim = "batch" if dynamic_batch else 1
    out_dims = [batch_dim, 3 * height * width] if op_type == "Flatten" else [batch_dim, 3, height, width]
    inp = helper.make_tensor_value_info("input", elem, [batch_dim, 3, height, width])
    out = helper.make_tensor_value_info("output", elem, out_dims)
    node = helper.make_node(op_type, inputs=["input"], outputs=["output"])
    graph = helper.make_graph([node], "synth", [inp], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.save(model, str(path))
    return str(path)


def _cfg(backend: str, model_path: str, max_batch: int = 32) -> FeatureConfig:
    cfg = FeatureConfig()
    cfg.set_backend(backend)
    cfg.params["model_path"] = model_path
    cfg.params["device"] = "cpu"
    cfg.params["provider"] = "cpu"
    cfg.params["max_batch_size"] = str(max_batch)
    return cfg


def test_all_backends_fp32_and_fp16(tmp_path: Path) -> None:
    model32 = _make_synthetic_onnx(tmp_path / "f32.onnx", 14, 14, True, False, "Flatten")
    model16 = _make_synthetic_onnx(tmp_path / "f16.onnx", 14, 14, True, True, "Identity")
    imgs = [
        np.full((32, 32, 3), (10, 50, 200), dtype=np.uint8),
        np.full((32, 32, 3), (200, 50, 10), dtype=np.uint8),
    ]
    for backend in ("dinov2", "osnet", "clip", "generic"):
        ext32 = FeatureExtractorFactory.create(_cfg(backend, model32))
        feats32, _ = ext32.extract(imgs)
        assert len(feats32) == 2 and feats32[0].valid
        assert len(feats32[0].data) == 3 * 14 * 14
        assert cosine_similarity(feats32[0].data, feats32[1].data) < 0.99

        ext16 = FeatureExtractorFactory.create(_cfg(backend, model16))
        feats16, _ = ext16.extract(imgs)
        assert len(feats16) == 2 and feats16[0].valid
        assert len(feats16[0].data) == 3


def test_static_batch_one_and_chunking(tmp_path: Path) -> None:
    model = _make_synthetic_onnx(tmp_path / "s1.onnx", 14, 14, False, False, "Identity")
    ext = FeatureExtractorFactory.create(_cfg("generic", model, max_batch=2))
    imgs = [np.full((24, 24, 3), (i * 40, 80, 120), dtype=np.uint8) for i in range(5)]
    feats, _ = ext.extract(imgs)
    assert len(feats) == 5
    assert all(f.valid and len(f.data) == 3 for f in feats)


def test_pooling_modes_and_mask_mean() -> None:
    seq = np.array(
        [[[10.0, 0.0], [0.0, 5.0], [0.0, 5.0], [100.0, 0.0], [100.0, 0.0]]],
        dtype=np.float32,
    )
    assert pool_sequence_tokens(seq, 0, PoolingMode.CLS, 1, 2, 2, None) == [10.0, 0.0]
    assert pool_sequence_tokens(seq, 0, PoolingMode.MEAN, 1, 2, 2, None) == [50.0, 2.5]
    assert pool_sequence_tokens(seq, 0, PoolingMode.CLS_AND_MEAN, 1, 2, 2, None) == [
        10.0,
        0.0,
        50.0,
        2.5,
    ]
    top_mask = np.array([[255, 255], [0, 0]], dtype=np.uint8)
    assert pool_sequence_tokens(seq, 0, PoolingMode.MASK_MEAN, 1, 2, 2, top_mask) == [0.0, 5.0]


def test_extract_from_detections_alignment(tmp_path: Path) -> None:
    model = _make_synthetic_onnx(tmp_path / "det.onnx", 14, 14, True, False, "Identity")
    ext = FeatureExtractorFactory.create(_cfg("osnet", model))
    frame = np.full((100, 100, 3), (40, 120, 200), dtype=np.uint8)
    big = Detection(box=BoundingBox(10, 10, 40, 40))
    tiny = Detection(box=BoundingBox(5, 5, 4, 4))
    feats, _ = ext.extract_from_detections(frame, [big, tiny, big])
    assert len(feats) == 3
    assert feats[0].valid and not feats[1].valid and feats[2].valid
    assert abs(cosine_similarity(feats[0].data, feats[2].data) - 1.0) < 1e-5


def test_unknown_backend_raises() -> None:
    with pytest.raises(ValueError):
        FeatureExtractorFactory.create_from_env("nonexistent")
