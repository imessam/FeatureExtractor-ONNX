from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .types import PoolingMode, ResizeMode


def _round_half_away(val: float) -> int:
    return int(math.floor(val + 0.5))


def _ensure_rgb(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    raise ValueError(f"Unsupported image shape: {image.shape}")


def prepare_crop(
    image: np.ndarray, target_w: int, target_h: int, mode: ResizeMode
) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("prepare_crop: input image is empty")
    if target_w <= 0 or target_h <= 0:
        raise ValueError("prepare_crop: target size must be > 0")

    rgb = _ensure_rgb(image)
    src_h, src_w = rgb.shape[:2]

    if mode == ResizeMode.STRETCH:
        return cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    if mode == ResizeMode.LETTERBOX:
        scale = min(target_w / src_w, target_h / src_h)
        new_w = max(1, min(target_w, _round_half_away(src_w * scale)))
        new_h = max(1, min(target_h, _round_half_away(src_h * scale)))
        scaled = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        offset_x = (target_w - new_w) // 2
        offset_y = (target_h - new_h) // 2
        canvas[offset_y : offset_y + new_h, offset_x : offset_x + new_w] = scaled
        return canvas

    if mode == ResizeMode.CENTER_CROP:
        scale = max(target_w / src_w, target_h / src_h)
        new_w = max(target_w, _round_half_away(src_w * scale))
        new_h = max(target_h, _round_half_away(src_h * scale))
        scaled = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        crop_x = (new_w - target_w) // 2
        crop_y = (new_h - target_h) // 2
        return scaled[crop_y : crop_y + target_h, crop_x : crop_x + target_w].copy()

    raise ValueError(f"Unsupported resize mode: {mode}")


def pack_nchw_batch(
    images: Sequence[np.ndarray],
    target_w: int,
    target_h: int,
    channels: int,
    mode: ResizeMode,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
) -> np.ndarray:
    if not images:
        raise ValueError("pack_nchw_batch: image batch is empty")
    if channels != 3:
        raise ValueError("pack_nchw_batch: only 3-channel RGB inputs are supported")

    batch = np.empty((len(images), channels, target_h, target_w), dtype=np.float32)
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
    inv_std_arr = (1.0 / np.asarray(std, dtype=np.float32)).reshape(3, 1, 1)

    for idx, image in enumerate(images):
        resized = prepare_crop(image, target_w, target_h, mode)
        chw = resized.astype(np.float32).transpose(2, 0, 1) * (1.0 / 255.0)
        batch[idx] = (chw - mean_arr) * inv_std_arr
    return batch


def crop_detection(
    frame: np.ndarray,
    det: object,
    crop_padding: float,
    min_box_size: int,
) -> Optional[Tuple[np.ndarray, Optional[np.ndarray]]]:
    if frame is None or frame.size == 0:
        return None
    frame_h, frame_w = frame.shape[:2]

    box = getattr(det, "box", None)
    box_x, box_y, box_w, box_h = (
        (int(box.x), int(box.y), int(box.width), int(box.height))
        if box is not None
        else (0, 0, 0, 0)
    )
    if box_w <= 0 or box_h <= 0:
        nbox = getattr(det, "normalized_box", None)
        if nbox is None:
            return None
        box_x = _round_half_away(float(nbox.x) * frame_w)
        box_y = _round_half_away(float(nbox.y) * frame_h)
        box_w = _round_half_away(float(nbox.width) * frame_w)
        box_h = _round_half_away(float(nbox.height) * frame_h)

    if box_w < min_box_size or box_h < min_box_size:
        return None

    pad_w = box_w * crop_padding / 2.0
    pad_h = box_h * crop_padding / 2.0
    x_start = max(0, min(frame_w, int(math.floor(box_x - pad_w))))
    y_start = max(0, min(frame_h, int(math.floor(box_y - pad_h))))
    x_end = max(0, min(frame_w, int(math.ceil(box_x + box_w + pad_w))))
    y_end = max(0, min(frame_h, int(math.ceil(box_y + box_h + pad_h))))
    if x_end <= x_start or y_end <= y_start:
        return None

    crop = frame[y_start:y_end, x_start:x_end].copy()
    crop_mask: Optional[np.ndarray] = None

    det_mask = getattr(det, "mask", None)
    if det_mask is not None and det_mask.size > 0:
        mask_arr = np.asarray(det_mask, dtype=np.uint8)
        if mask_arr.ndim == 2:
            if mask_arr.shape[0] == frame_h and mask_arr.shape[1] == frame_w:
                crop_mask = mask_arr[y_start:y_end, x_start:x_end].copy()
            else:
                orig_x1 = max(0, min(frame_w, box_x))
                orig_y1 = max(0, min(frame_h, box_y))
                orig_x2 = max(0, min(frame_w, box_x + box_w))
                orig_y2 = max(0, min(frame_h, box_y + box_h))
                orig_w = max(1, orig_x2 - orig_x1)
                orig_h = max(1, orig_y2 - orig_y1)
                resized_orig = cv2.resize(
                    mask_arr, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
                )
                canvas = np.zeros((y_end - y_start, x_end - x_start), dtype=np.uint8)
                ix1 = max(orig_x1, x_start)
                iy1 = max(orig_y1, y_start)
                ix2 = min(orig_x2, x_end)
                iy2 = min(orig_y2, y_end)
                if ix2 > ix1 and iy2 > iy1:
                    canvas[iy1 - y_start : iy2 - y_start, ix1 - x_start : ix2 - x_start] = (
                        resized_orig[iy1 - orig_y1 : iy2 - orig_y1, ix1 - orig_x1 : ix2 - orig_x1]
                    )
                crop_mask = canvas
    return crop, crop_mask


def pool_sequence_tokens(
    output: np.ndarray,
    batch_idx: int,
    mode: PoolingMode,
    num_prefix_tokens: int,
    grid_h: int,
    grid_w: int,
    mask: Optional[np.ndarray] = None,
) -> List[float]:
    arr = np.asarray(output, dtype=np.float32)
    if arr.ndim == 2:
        return arr[batch_idx].astype(np.float32).tolist()
    if arr.ndim == 4:
        return arr[batch_idx].mean(axis=(1, 2)).astype(np.float32).tolist()
    if arr.ndim != 3:
        raise ValueError(f"pool_sequence_tokens: expected 2D/3D/4D tensor, got shape {arr.shape}")

    tokens = arr[batch_idx]
    num_tokens = tokens.shape[0]
    if mode in (PoolingMode.NONE, PoolingMode.CLS):
        return tokens[0].tolist()

    safe_prefix = max(0, min(num_prefix_tokens, max(0, num_tokens - 1)))
    pooled: Optional[np.ndarray] = None

    if (
        mode == PoolingMode.MASK_MEAN
        and mask is not None
        and mask.size > 0
        and grid_h > 0
        and grid_w > 0
        and safe_prefix + (grid_h * grid_w) <= num_tokens
    ):
        mask_resized = cv2.resize(
            mask.astype(np.uint8), (grid_w, grid_h), interpolation=cv2.INTER_AREA
        )
        weights = mask_resized.astype(np.float32).reshape(-1) * (1.0 / 255.0)
        weight_sum = float(weights.sum())
        if weight_sum > 1.0e-6:
            patch_tokens = tokens[safe_prefix : safe_prefix + (grid_h * grid_w)]
            pooled = (patch_tokens * weights[:, None]).sum(axis=0) / weight_sum

    if pooled is None:
        patch_tokens = tokens[safe_prefix:]
        pooled = patch_tokens.mean(axis=0) if patch_tokens.shape[0] > 0 else tokens[0]

    if mode == PoolingMode.CLS_AND_MEAN:
        return np.concatenate([tokens[0], pooled], axis=0).astype(np.float32).tolist()
    return pooled.astype(np.float32).tolist()
