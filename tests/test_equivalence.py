from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pytest
import timm
import torch

from modules import FeatureConfig, FeatureExtractorFactory, cosine_similarity
from modules.utils import pack_nchw_batch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CPP_CLI = _REPO_ROOT / "cpp" / "build" / "examples" / "feature_extract_cli"
_IMAGE = _REPO_ROOT / "assets" / "drone_street.jpg"
_REPORT_PATH = _REPO_ROOT / "tests" / "results" / "accuracy_report.md"


def _make_crops(tmp_path: Path) -> List[Tuple[str, np.ndarray]]:
    frame = cv2.imread(str(_IMAGE))
    assert frame is not None
    h, w = frame.shape[:2]
    boxes = [
        (int(0.08 * w), int(0.52 * h), int(0.16 * w), int(0.16 * h)),
        (int(0.34 * w), int(0.44 * h), int(0.15 * w), int(0.16 * h)),
        (int(0.58 * w), int(0.48 * h), int(0.16 * w), int(0.16 * h)),
    ]
    crops: List[Tuple[str, np.ndarray]] = []
    for idx, (bx, by, bw, bh) in enumerate(boxes):
        crop = frame[by : by + bh, bx : bx + bw]
        out = tmp_path / f"crop_{idx}.png"
        cv2.imwrite(str(out), crop)
        crops.append((str(out), crop))
    return crops


def _run_model_equivalence(
    backend: str,
    onnx_path: Path,
    timm_name: str,
    imgsz: int,
    tmp_path: Path,
) -> Dict[str, float]:
    crops_meta = _make_crops(tmp_path)
    crop_paths = [p for p, _ in crops_meta]
    crops = [img for _, img in crops_meta]

    # 1. Python ONNX
    cfg = FeatureConfig()
    cfg.set_backend(backend)
    cfg.params["model_path"] = str(onnx_path)
    cfg.params["device"] = "cpu"
    cfg.params["provider"] = "cpu"
    py_ext = FeatureExtractorFactory.create(cfg)
    py_feats, py_timings = py_ext.extract(crops)

    # 2. PyTorch timm reference using identical preprocessing
    pt_kwargs = {"pretrained": True, "num_classes": 0}
    if backend == "dinov2":
        pt_kwargs["img_size"] = imgsz
        pt_kwargs["dynamic_img_size"] = True
    pt_model = timm.create_model(timm_name, **pt_kwargs).eval()
    batch_np = pack_nchw_batch(
        crops,
        imgsz,
        imgsz,
        3,
        cfg.resize_mode(),
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225),
    )
    with torch.no_grad():
        pt_out = pt_model(torch.from_numpy(batch_np)).cpu().numpy()
    pt_vecs = [row / np.linalg.norm(row) for row in pt_out]

    # 3. C++ ONNX CLI
    json_out = tmp_path / f"{backend}_cpp.json"
    cmd = [
        str(_CPP_CLI),
        "--backend",
        backend,
        "--model",
        str(onnx_path),
        "--device",
        "cpu",
        "--provider",
        "cpu",
        "--save-json",
        str(json_out),
        "--images",
        *crop_paths,
    ]
    subprocess.run(cmd, check=True, cwd=str(_REPO_ROOT))
    cpp_payload = json.loads(json_out.read_text(encoding="utf-8"))
    cpp_vecs = cpp_payload["embeddings"]

    min_pt_py = min(cosine_similarity(pt_vecs[i].tolist(), py_feats[i].data) for i in range(len(crops)))
    min_py_cpp = min(cosine_similarity(py_feats[i].data, cpp_vecs[i]) for i in range(len(crops)))
    min_pt_cpp = min(cosine_similarity(pt_vecs[i].tolist(), cpp_vecs[i]) for i in range(len(crops)))

    assert min_pt_py >= 0.999, f"{backend} PyTorch vs Python ONNX cos={min_pt_py:.6f}"
    assert min_py_cpp >= 0.999, f"{backend} Python ONNX vs C++ ONNX cos={min_py_cpp:.6f}"
    assert min_pt_cpp >= 0.999, f"{backend} PyTorch vs C++ ONNX cos={min_pt_cpp:.6f}"

    return {
        "pt_py": min_pt_py,
        "py_cpp": min_py_cpp,
        "pt_cpp": min_pt_cpp,
        "py_ms": py_timings.total,
        "cpp_ms": float(cpp_payload["timings_ms"]["total"]),
    }


def test_cross_runtime_equivalence(tmp_path: Path) -> None:
    if not _CPP_CLI.exists():
        pytest.skip(f"C++ CLI binary not built: {_CPP_CLI}")

    targets = [
        (
            "dinov2",
            _REPO_ROOT / "models" / "onnx" / "dinov2_vits14_reg.onnx",
            "vit_small_patch14_reg4_dinov2.lvd142m",
            140,
        ),
        (
            "generic",
            _REPO_ROOT / "models" / "onnx" / "mobilenetv3_small_100.onnx",
            "mobilenetv3_small_100",
            224,
        ),
    ]
    available = [t for t in targets if t[1].exists()]
    if not available:
        pytest.skip("No exported real ONNX models found in models/onnx/")

    rows = [
        "| Model | Backend | Min Cos (PyTorch vs Py) | Min Cos (Py vs C++) | Min Cos (PyTorch vs C++) | Py Latency (ms) | C++ Latency (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for backend, onnx_path, timm_name, imgsz in available:
        res = _run_model_equivalence(backend, onnx_path, timm_name, imgsz, tmp_path)
        print(
            f"[Equivalence] {onnx_path.name}: PT-Py={res['pt_py']:.6f} "
            f"Py-Cpp={res['py_cpp']:.6f} PT-Cpp={res['pt_cpp']:.6f}"
        )
        rows.append(
            f"| `{onnx_path.name}` | {backend} | {res['pt_py']:.6f} | {res['py_cpp']:.6f} "
            f"| {res['pt_cpp']:.6f} | {res['py_ms']:.2f} | {res['cpp_ms']:.2f} |"
        )

    _REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    _REPORT_PATH.write_text(
        "# Cross-Runtime Equivalence Report\n\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )
