"""Comparison baseline wrappers (Paired Faster R-CNN, Paired YOLOv13-L, and QFDet* unified evaluator)."""

from sfm_det.baselines.faster_rcnn_paired import PairedFasterRCNN
from sfm_det.baselines.yolov13_paired import PairedYOLOv13Runner
from sfm_det.baselines.qfdet_eval import evaluate_qfdet_predictions

__all__ = ["PairedFasterRCNN", "PairedYOLOv13Runner", "evaluate_qfdet_predictions"]
