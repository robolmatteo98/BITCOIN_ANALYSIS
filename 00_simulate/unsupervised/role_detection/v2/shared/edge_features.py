"""Transformations used by v2 edge attributes."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class EdgeFeatureScaler:
    """Log-transform and standardization parameters learned on one graph."""

    mean: torch.Tensor
    std: torch.Tensor

    @classmethod
    def fit(cls, values: torch.Tensor) -> "EdgeFeatureScaler":
        transformed = cls._log_transform(values)
        mean = transformed.mean(dim=0, keepdim=True)
        std = transformed.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
        return cls(mean=mean, std=std)

    @staticmethod
    def _log_transform(values: torch.Tensor) -> torch.Tensor:
        result = values.clone()
        # The first ten features are non-negative counts, amounts or times.
        # Reciprocity is already bounded in [0, 1] and is left unchanged.
        result[:, :10] = torch.sign(result[:, :10]) * torch.log1p(
            result[:, :10].abs()
        )
        return result

    def transform(self, values: torch.Tensor) -> torch.Tensor:
        transformed = self._log_transform(values)
        return (transformed - self.mean) / self.std


