"""PyTorch dataset for range-Doppler windows."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from app.services.preprocess import (
    DEFAULT_ABS_MAX,
    DEFAULT_ABS_MIN,
    augment_sequence,
    normalize_sequence,
)
from app.services.radar_data import LoadedRecording


class RadarWindowDataset(Dataset):
    """One sample per frame, with a causal sequence window."""

    def __init__(
        self,
        loaded: dict[str, LoadedRecording],
        keys: Sequence[str],
        *,
        sequence_length: int = 1,
        train: bool = False,
        abs_min: float = DEFAULT_ABS_MIN,
        abs_max: float = DEFAULT_ABS_MAX,
        seed: int = 42,
    ) -> None:
        if sequence_length < 1:
            raise ValueError("sequence_length must be >= 1")
        self.loaded = loaded
        self.sequence_length = sequence_length
        self.train = train
        self.abs_min = abs_min
        self.abs_max = abs_max
        self.rng = np.random.default_rng(seed)
        self.samples: list[tuple[str, int]] = []
        for key in keys:
            rec = loaded[key]
            for frame_index in range(len(rec)):
                self.samples.append((key, frame_index))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        key, frame_index = self.samples[index]
        frames = self.loaded[key].frames
        start = max(0, frame_index - self.sequence_length + 1)
        seq = frames[start : frame_index + 1]
        if seq.shape[0] < self.sequence_length:
            pad = np.repeat(seq[:1], self.sequence_length - seq.shape[0], axis=0)
            seq = np.concatenate([pad, seq], axis=0)
        if self.train:
            seq = augment_sequence(seq, self.rng)
        x = normalize_sequence(seq, self.abs_min, self.abs_max)
        y = self.loaded[key].label
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)
