from __future__ import annotations

import math
from typing import List, Sequence

import numpy as np

from .types import FeatureVector

_NORM_EPS = 1.0e-12


def l2_normalize(vec: Sequence[float]) -> List[float]:
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.sqrt(np.sum(arr * arr)))
    if norm <= _NORM_EPS:
        return [float(val) for val in vec]
    return (arr / norm).astype(np.float32).tolist()


def cosine_similarity(lhs: Sequence[float], rhs: Sequence[float]) -> float:
    if len(lhs) != len(rhs):
        raise ValueError("cosine_similarity: embedding dimensions do not match")
    if not lhs:
        return 0.0
    left = np.asarray(lhs, dtype=np.float64)
    right = np.asarray(rhs, dtype=np.float64)
    denom = float(math.sqrt(float(np.sum(left * left))) * math.sqrt(float(np.sum(right * right))))
    if denom <= _NORM_EPS:
        return 0.0
    sim = float(np.dot(left, right) / denom)
    return max(-1.0, min(1.0, sim))


def cosine_distance(lhs: Sequence[float], rhs: Sequence[float]) -> float:
    return 1.0 - cosine_similarity(lhs, rhs)


def compute_cosine_distance_matrix(
    rows: Sequence[FeatureVector],
    cols: Sequence[FeatureVector],
    invalid_cost: float = 1.0,
) -> np.ndarray:
    matrix = np.full((len(rows), len(cols)), invalid_cost, dtype=np.float32)
    for row_idx, row_feat in enumerate(rows):
        if not row_feat.valid or not row_feat.data:
            continue
        for col_idx, col_feat in enumerate(cols):
            if not col_feat.valid or not col_feat.data:
                continue
            matrix[row_idx, col_idx] = cosine_distance(row_feat.data, col_feat.data)
    return matrix


def update_ema_embedding(
    track_emb: Sequence[float], obs_emb: Sequence[float], alpha: float = 0.9
) -> List[float]:
    if not obs_emb:
        return list(track_emb)
    if alpha < 0.0 or alpha > 1.0:
        raise ValueError("update_ema_embedding: alpha must be within [0.0, 1.0]")
    if not track_emb:
        return l2_normalize(obs_emb)
    if len(track_emb) != len(obs_emb):
        raise ValueError("update_ema_embedding: embedding dimensions do not match")
    blended = [
        alpha * float(prev) + (1.0 - alpha) * float(curr)
        for prev, curr in zip(track_emb, obs_emb)
    ]
    return l2_normalize(blended)
