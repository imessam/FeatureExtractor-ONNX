from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

_CV_CORE_PY_DIR = Path(__file__).resolve().parent.parent / "libs" / "ComputerVision-core" / "python"
if _CV_CORE_PY_DIR.is_dir() and str(_CV_CORE_PY_DIR) not in sys.path:
    sys.path.insert(0, str(_CV_CORE_PY_DIR))

from cv_core.config import ConfigLoader  # noqa: E402
from cv_core.detection_data import BoundingBox, Detection  # noqa: E402

from modules import FeatureConfig, FeatureExtractorFactory, cosine_similarity  # noqa: E402


def _build_demo_detections(img_w: int, img_h: int) -> Tuple[List[Detection], List[str]]:
    specs = [
        (0.08, 0.52, 0.16, 0.16, "Obj 0"),
        (0.34, 0.44, 0.15, 0.16, "Obj 1"),
        (0.58, 0.48, 0.16, 0.16, "Obj 2"),
        (0.78, 0.55, 0.15, 0.16, "Obj 3"),
    ]
    dets: List[Detection] = []
    labels: List[str] = []
    for x_n, y_n, w_n, h_n, label in specs:
        det = Detection(
            box=BoundingBox(
                x=int(x_n * img_w),
                y=int(y_n * img_h),
                width=int(w_n * img_w),
                height=int(h_n * img_h),
            ),
            conf=1.0,
            class_id=0,
        )
        dets.append(det)
        labels.append(label)

    first = dets[0]
    assert first.box is not None
    shifted = Detection(
        box=BoundingBox(
            x=min(img_w - first.box.width, first.box.x + 8),
            y=min(img_h - first.box.height, first.box.y + 6),
            width=first.box.width,
            height=first.box.height,
        ),
        conf=1.0,
        class_id=0,
    )
    dets.append(shifted)
    labels.append("Obj 0'")
    return dets, labels


def _render_heatmap(
    sim_mat: np.ndarray, labels: List[str], title: str, target_h: int
) -> np.ndarray:
    cell = 72
    pad = 24
    header = 48
    count = len(labels)
    panel_w = count * cell + pad * 2 + 48
    panel_h = max(target_h, count * cell + header + pad * 2)
    panel = np.full((panel_h, panel_w, 3), (28, 24, 24), dtype=np.uint8)
    cv2.putText(
        panel, title, (pad, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2
    )
    ox = pad + 48
    oy = header + pad
    for r in range(count):
        cv2.putText(panel, labels[r], (8, oy + r * cell + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 210), 1)
        cv2.putText(panel, labels[r], (ox + r * cell + 8, oy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 210), 1)
        for c in range(count):
            val = float(np.clip(sim_mat[r, c], 0.0, 1.0))
            gray = np.array([[int(val * 255.0)]], dtype=np.uint8)
            color = cv2.applyColorMap(gray, cv2.COLORMAP_VIRIDIS)[0, 0]
            x1, y1 = ox + c * cell, oy + r * cell
            cv2.rectangle(panel, (x1, y1), (x1 + cell, y1 + cell), color.tolist(), -1)
            cv2.rectangle(panel, (x1, y1), (x1 + cell, y1 + cell), (20, 20, 20), 1)
            txt_col = (15, 15, 15) if val > 0.6 else (240, 240, 240)
            cv2.putText(
                panel,
                f"{val:.2f}",
                (x1 + 12, y1 + 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                txt_col,
                1,
            )
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description="Python feature extraction demo")
    parser.add_argument("--config", default="")
    parser.add_argument("--backend", default="dinov2")
    parser.add_argument("--model", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--image", default="assets/drone_street.jpg")
    parser.add_argument("--output", default="output/demo_feature_py.jpg")
    args = parser.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        raise FileNotFoundError(f"Cannot read demo image: {args.image}")

    config = FeatureConfig()
    if args.config:
        ConfigLoader.load_from_yaml_file(config, args.config)
    else:
        backend_id = config.str_to_enum.get(args.backend.lower(), config.default_backend)
        ConfigLoader.load(config, backend_id)
    config.set_backend(args.backend.lower())
    if args.model:
        config.params["model_path"] = args.model
    config.params["device"] = args.device

    extractor = FeatureExtractorFactory.create(config)
    detections, labels = _build_demo_detections(frame.shape[1], frame.shape[0])
    features, timings = extractor.extract_from_detections(frame, detections)

    count = len(features)
    sim_mat = np.zeros((count, count), dtype=np.float32)
    print(
        f"Python Demo | Backend: {extractor.backend_name} | Provider: {extractor.active_provider}"
        f" | Crops: {count} | Total: {timings.total:.3f} ms"
    )
    print("Cosine similarity matrix:")
    for r in range(count):
        vals = []
        for c in range(count):
            sim = cosine_similarity(features[r].data, features[c].data)
            sim_mat[r, c] = sim
            vals.append(f"{sim:6.3f}")
        print(f"  {labels[r]}: {' '.join(vals)}")

    palette = [(100, 220, 80), (60, 170, 240), (220, 90, 220), (250, 140, 60), (255, 255, 0)]
    annotated = frame.copy()
    for idx, (det, label) in enumerate(zip(detections, labels)):
        box = det.box
        assert box is not None
        color = palette[idx % len(palette)]
        cv2.rectangle(
            annotated, (box.x, box.y), (box.x + box.width, box.y + box.height), color, 2
        )
        text_y = box.y + box.height + 18 if idx == 4 else max(18, box.y - 6)
        cv2.putText(annotated, label, (box.x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    heatmap = _render_heatmap(
        sim_mat, labels, f"Cosine Similarity ({extractor.backend_name})", annotated.shape[0]
    )
    if annotated.shape[0] != heatmap.shape[0]:
        new_w = int(annotated.shape[1] * heatmap.shape[0] / annotated.shape[0])
        annotated = cv2.resize(annotated, (new_w, heatmap.shape[0]))
    combined = np.hstack([annotated, heatmap])

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), combined)
    print(f"Saved Python demo visualization to: {out_path}")


if __name__ == "__main__":
    main()
