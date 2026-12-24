"""2D DCT frequency-channel descriptors and SE/ECA descriptor controls."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


# Ordered low-to-mid frequency 2D DCT index bank supporting |Omega| in {1, 3, 5, 7, 9, 11}
ZIGZAG_DCT_INDICES: Tuple[Tuple[int, int], ...] = (
    (0, 0),
    (0, 1),
    (1, 0),
    (1, 1),
    (0, 2),
    (2, 0),
    (1, 2),
    (2, 1),
    (2, 2),
    (0, 3),
    (3, 0),
)


class DCTDescriptorBank(nn.Module):
    """Fixed 2D DCT basis bank summarizing per-channel spatial frequency energy.

    Default 9-basis set partitions into:
      Omega_L = {(0,0), (0,1), (1,0), (1,1)}
      Omega_H = {(0,2), (2,0), (1,2), (2,1), (2,2)}
    """

    def __init__(
        self,
        num_bases: int = 9,
        low_freqs: Tuple[Tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0), (1, 1)),
        high_freqs: Tuple[Tuple[int, int], ...] = ((0, 2), (2, 0), (1, 2), (2, 1), (2, 2)),
        grid_size: int = 8,
    ) -> None:
        super().__init__()
        self.num_bases = num_bases
        self.grid_size = grid_size
        if num_bases == len(low_freqs) + len(high_freqs):
            self.freqs = tuple(low_freqs) + tuple(high_freqs)
            self.num_low = len(low_freqs)
        else:
            self.freqs = ZIGZAG_DCT_INDICES[:num_bases]
            self.num_low = min(4, num_bases)

        basis = self._build_dct_basis(grid_size, self.freqs)  # (K, G, G)
        self.register_buffer("basis", basis, persistent=False)

    @staticmethod
    def _build_dct_basis(size: int, freqs: Tuple[Tuple[int, int], ...]) -> torch.Tensor:
        coords = torch.arange(size, dtype=torch.float32) + 0.5
        mats: List[torch.Tensor] = []
        for p, q in freqs:
            alpha_p = math.sqrt(1.0 / size) if p == 0 else math.sqrt(2.0 / size)
            alpha_q = math.sqrt(1.0 / size) if q == 0 else math.sqrt(2.0 / size)
            cos_p = torch.cos(math.pi * p * coords / size)
            cos_q = torch.cos(math.pi * q * coords / size)
            mats.append(alpha_p * alpha_q * torch.outer(cos_p, cos_q))
        return torch.stack(mats, dim=0)  # (K, size, size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute per-channel DCT descriptors.

        Returns:
            z_all: (B, C, K) full descriptor vector
            z_low: (B, C, K_L) low-frequency subset
            z_high: (B, C, K_H) high-frequency subset (may have K_H=0 if num_bases <= 4)
        """
        pooled = F.adaptive_avg_pool2d(x, (self.grid_size, self.grid_size))  # (B, C, G, G)
        # Project each channel onto the K DCT basis functions
        z_all = torch.einsum("bcgh,kgh->bck", pooled, self.basis.to(dtype=x.dtype, device=x.device))
        z_low = z_all[:, :, : self.num_low]
        z_high = z_all[:, :, self.num_low :]
        return z_all, z_low, z_high


class SEDescriptor(nn.Module):
    """Squeeze-and-Excitation (SE) global average pooling descriptor control."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        self.num_bases = 1
        self.fc = nn.Sequential(
            nn.Linear(channels, max(channels // reduction, 16)),
            nn.SiLU(inplace=True),
            nn.Linear(max(channels // reduction, 16), channels),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gap = x.mean(dim=(-2, -1))  # (B, C)
        z = self.fc(gap).unsqueeze(-1)  # (B, C, 1)
        return z, z, z[:, :, :0]


class ECADescriptor(nn.Module):
    """Efficient Channel Attention (ECA) 1D-conv descriptor control."""

    def __init__(self, channels: int, k_size: int = 5) -> None:
        super().__init__()
        self.num_bases = 1
        self.conv1d = nn.Conv1d(1, 1, kernel_size=k_size, padding=k_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gap = x.mean(dim=(-2, -1)).unsqueeze(1)  # (B, 1, C)
        z = self.conv1d(gap).transpose(1, 2)     # (B, C, 1)
        return z, z, z[:, :, :0]


def build_channel_descriptor(
    descriptor_type: str,
    channels: int,
    num_dct_bases: int = 9,
    low_freqs: Tuple[Tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0), (1, 1)),
    high_freqs: Tuple[Tuple[int, int], ...] = ((0, 2), (2, 0), (1, 2), (2, 1), (2, 2)),
) -> nn.Module:
    if descriptor_type == "dct":
        return DCTDescriptorBank(num_bases=num_dct_bases, low_freqs=low_freqs, high_freqs=high_freqs)
    if descriptor_type == "se":
        return SEDescriptor(channels=channels)
    if descriptor_type == "eca":
        return ECADescriptor(channels=channels)
    raise ValueError(f"Unsupported descriptor_type: {descriptor_type}")
