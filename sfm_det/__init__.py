"""Scale and Frequency Modeling for RGB-Infrared Aerial Object Detection."""

from sfm_det.config import SFMConfig
from sfm_det.models.builder import build_detector

__all__ = ["SFMConfig", "build_detector"]
__version__ = "1.0.0"
