from __future__ import annotations

import config
from models.base_model import BaseModelService
from models.yolo_service import YOLOService
from models.detr_service import DETRService
from models.faster_rcnn_service import FasterRCNNService

def build_model_service(detector_name: str) -> BaseModelService:
    detector_name = detector_name.lower()

    if detector_name == "yolo":
        return YOLOService(
            model_path=config.YOLO_MODEL_PATH,
            device=config.DEFAULT_DEVICE,
        )

    if detector_name == "detr":
        return DETRService(
            model_name=config.DETR_MODEL_NAME,
            device=config.DEFAULT_DEVICE,
            score_threshold=config.DETR_SCORE_THRESHOLD,
        )

    if detector_name == "faster_rcnn":
        return FasterRCNNService(
            device=config.DEFAULT_DEVICE,
            score_threshold=config.FASTER_RCNN_SCORE_THRESHOLD,
        )

    raise NotImplementedError(f"Unknown detector '{detector_name}'")