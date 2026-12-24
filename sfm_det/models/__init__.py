"""Top-level detector models and factory builders."""

from sfm_det.models.detector import SFMDetector
from sfm_det.models.builder import build_detector

__all__ = ["SFMDetector", "build_detector"]
