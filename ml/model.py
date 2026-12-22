"""Compact CNN for 11 x 61 range-Doppler classification."""

from __future__ import annotations

import torch
from torch import nn


class RadarCNN(nn.Module):
    """Small convolutional network designed for 11 x 61 inputs.

    The architecture keeps the range axis intact through the first pooling
    stage, then pools both axes. It is deliberately compact enough for CPU
    inference on a Hugging Face free Space.
    """

    def __init__(
        self,
        in_channels: int = 2,
        num_classes: int = 3,
        width: int = 32,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.width = width
        self.dropout = dropout

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.SiLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.SiLU(inplace=True),
            )

        self.features = nn.Sequential(
            block(in_channels, width),
            nn.MaxPool2d((1, 2)),
            block(width, width * 2),
            nn.MaxPool2d((2, 2)),
            block(width * 2, width * 4),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_model(
    *,
    in_channels: int = 2,
    num_classes: int = 3,
    width: int = 32,
    dropout: float = 0.25,
) -> RadarCNN:
    return RadarCNN(
        in_channels=in_channels,
        num_classes=num_classes,
        width=width,
        dropout=dropout,
    )
