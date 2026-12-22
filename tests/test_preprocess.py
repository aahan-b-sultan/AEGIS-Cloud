"""Tests for preprocessing and augmentation contracts."""

from __future__ import annotations

import numpy as np

from app.services.preprocess import (
    DEFAULT_ABS_MAX,
    DEFAULT_ABS_MIN,
    augment_sequence,
    normalize_frame,
    normalize_sequence,
)


def test_normalize_frame_returns_two_bounded_channels():
    frame = np.linspace(-130.0, -80.0, 11 * 61, dtype=np.float32).reshape(11, 61)
    result = normalize_frame(frame)
    assert result.shape == (2, 11, 61)
    assert result.dtype == np.float32
    assert result.min() >= 0.0
    assert result.max() <= 1.0
    assert np.isclose(result[0].min(), 0.0)
    assert np.isclose(result[0].max(), 1.0)


def test_absolute_channel_uses_calibrated_range():
    frame = np.full((11, 61), DEFAULT_ABS_MIN, dtype=np.float32)
    result = normalize_frame(frame)
    assert np.isclose(result[1].mean(), 0.0)

    frame[:] = DEFAULT_ABS_MAX
    result = normalize_frame(frame)
    assert np.isclose(result[1].mean(), 1.0)


def test_normalize_sequence_stacks_per_frame_channels():
    sequence = np.random.default_rng(0).normal(
        -105.0, 12.0, size=(3, 11, 61)
    ).astype(np.float32)
    result = normalize_sequence(sequence)
    assert result.shape == (6, 11, 61)
    assert np.isfinite(result).all()


def test_augmentation_preserves_shape_and_is_finite():
    sequence = np.random.default_rng(1).normal(
        -105.0, 12.0, size=(3, 11, 61)
    ).astype(np.float32)
    rng = np.random.default_rng(123)
    for _ in range(10):
        augmented = augment_sequence(sequence, rng)
        assert augmented.shape == sequence.shape
        assert augmented.dtype == np.float32
        assert np.isfinite(augmented).all()
