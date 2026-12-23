from __future__ import annotations

import math

import pytest

from modules import (
    FeatureVector,
    compute_cosine_distance_matrix,
    cosine_distance,
    cosine_similarity,
    l2_normalize,
    update_ema_embedding,
)


def test_l2_normalize_and_cosine() -> None:
    normed = l2_normalize([3.0, 4.0])
    assert abs(normed[0] - 0.6) < 1e-5
    assert abs(normed[1] - 0.8) < 1e-5
    assert abs(cosine_similarity(normed, normed) - 1.0) < 1e-5
    assert abs(cosine_similarity(normed, [-4.0, 3.0])) < 1e-5
    assert abs(cosine_distance(normed, [-4.0, 3.0]) - 1.0) < 1e-5
    assert l2_normalize([0.0, 0.0]) == [0.0, 0.0]


def test_distance_matrix_and_invalid() -> None:
    rows = [FeatureVector(data=[1.0, 0.0], valid=True), FeatureVector(data=[], valid=False)]
    cols = [FeatureVector(data=[1.0, 0.0], valid=True), FeatureVector(data=[0.0, 1.0], valid=True)]
    mat = compute_cosine_distance_matrix(rows, cols, invalid_cost=2.0)
    assert mat.shape == (2, 2)
    assert abs(float(mat[0, 0]) - 0.0) < 1e-5
    assert abs(float(mat[0, 1]) - 1.0) < 1e-5
    assert float(mat[1, 0]) == 2.0
    assert float(mat[1, 1]) == 2.0


def test_ema_embedding_unit_norm() -> None:
    track = update_ema_embedding([], [1.0, 0.0], alpha=0.9)
    assert abs(track[0] - 1.0) < 1e-5
    updated = update_ema_embedding(track, [0.0, 1.0], alpha=0.5)
    norm = math.sqrt(sum(v * v for v in updated))
    assert abs(norm - 1.0) < 1e-5
    assert abs(updated[0] - updated[1]) < 1e-5
    with pytest.raises(ValueError):
        update_ema_embedding(updated, [1.0, 0.0], alpha=1.5)
