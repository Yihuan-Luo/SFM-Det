"""Bridge exposing MSM-Net and FACA modules inside the Ultralytics multimodal fusion registry."""

from sfm_det.modules.msm_net import MSMNet
from sfm_det.modules.faca import FACA
from sfm_det.modules.ccff import CCFF, FSCFMerge

__all__ = ["MSMNet", "FACA", "CCFF", "FSCFMerge"]
