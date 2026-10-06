"""The audio ENF detector model.

A small two-branch network. The convolutional branch reads the band-limited
spectrogram and captures gross structure - presence/absence of a hum, its
nominal frequency, discontinuities and steps. The trace branch reads the
extracted-ENF statistics ``[peak, drift, std]`` and supplies the fine drift
information a coarse spectrogram cannot resolve, which is what separates the
hard genuine-vs-flat pair. The two are fused before the classifier head.

The model is deliberately compact: the inputs are tiny, so a large network would
only overfit and waste the GPU. ``AdaptiveAvgPool2d`` makes the conv branch
effective to small changes in spectrogram size.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ENFDetector(nn.Module):
    def __init__(self, n_classes: int = 6, n_trace: int = 3, dropout: float = 0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.conv_out = 64 * 4 * 4
        self.trace_fc = nn.Sequential(
            nn.BatchNorm1d(n_trace),          # normalises the differently-scaled stats
            nn.Linear(n_trace, 16), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(self.conv_out + 16, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, spec: torch.Tensor, trace: torch.Tensor) -> torch.Tensor:
        x = self.conv(spec).flatten(1)
        t = self.trace_fc(trace)
        return self.head(torch.cat([x, t], dim=1))
