"""Core neural architecture modules for scale and frequency RGB-infrared modeling."""

from sfm_det.modules.ssm_2d import SAMambaBlock, SelectiveScan2D
from sfm_det.modules.msm_net import MSMNet
from sfm_det.modules.dct_descriptors import DCTDescriptorBank, ECADescriptor, SEDescriptor, build_channel_descriptor
from sfm_det.modules.faca import FACA
from sfm_det.modules.ccff import CCFF, FSCFMerge
from sfm_det.modules.sep_dynamic_decoder import RTDETRDeformableDecoder, SepDynamicDecoder

__all__ = [
    "SelectiveScan2D",
    "SAMambaBlock",
    "MSMNet",
    "DCTDescriptorBank",
    "SEDescriptor",
    "ECADescriptor",
    "build_channel_descriptor",
    "FACA",
    "FSCFMerge",
    "CCFF",
    "SepDynamicDecoder",
    "RTDETRDeformableDecoder",
]
