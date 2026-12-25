"""Paired RGB-Infrared YOLOv13-L wrapper built on the repository's multimodal Ultralytics engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict


class PairedYOLOv13Runner:
    """Thin wrapper around ultralytics.YOLOMM for paired RGB-IR YOLO baselines."""

    def __init__(self, model_cfg: str = "ultralytics/cfg/models/mm/yolo11n-mm-mid.yaml") -> None:
        self.model_cfg = model_cfg

    def train(
        self,
        data_yaml: str | Path,
        epochs: int = 50,
        batch_size: int = 16,
        imgsz: int = 640,
        device: str = "0",
        project: str = "runs/baselines",
        name: str = "yolov13_paired",
    ) -> Dict[str, Any]:
        from ultralytics import YOLOMM

        model = YOLOMM(self.model_cfg)
        return model.train(
            data=str(data_yaml),
            epochs=epochs,
            batch=batch_size,
            imgsz=imgsz,
            device=device,
            project=project,
            name=name,
        )
