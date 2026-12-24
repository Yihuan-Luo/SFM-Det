"""Factory helpers for constructing detector variants from SFMConfig or YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Union

from sfm_det.config import SFMConfig
from sfm_det.models.detector import SFMDetector


def build_detector(cfg_or_path: Union[SFMConfig, str, Path]) -> SFMDetector:
    """Instantiate an SFMDetector from an SFMConfig instance or YAML file path."""
    if isinstance(cfg_or_path, (str, Path)):
        cfg = SFMConfig.from_yaml(cfg_or_path)
    else:
        cfg = cfg_or_path
    return SFMDetector(cfg)
