"""Backbone streams for paired RGB-infrared and RGB-only aerial detection."""

from sfm_det.backbones.mobile_mamba import DualMobileMambaBackbone, MobileMambaStream
from sfm_det.backbones.resnet_stream import ResNet18RGBBackbone

__all__ = ["DualMobileMambaBackbone", "MobileMambaStream", "ResNet18RGBBackbone"]
