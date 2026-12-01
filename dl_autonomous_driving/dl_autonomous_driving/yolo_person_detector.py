"""Person detection with a COCO-pretrained Ultralytics YOLO model."""

from dataclasses import dataclass
from typing import List

import numpy as np
from ultralytics import YOLO

# Class index of "person" in the COCO label set used by the pretrained models.
COCO_PERSON_CLASS_ID = 0


@dataclass(frozen=True)
class PersonDetection:
    """Axis-aligned person bounding box in pixel coordinates."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float
    score: float

    @property
    def width(self) -> float:
        """Box width in pixels."""
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        """Box height in pixels."""
        return self.y_max - self.y_min

    @property
    def center(self) -> tuple:
        """Box midpoint as (u, v) pixel coordinates."""
        return (0.5 * (self.x_min + self.x_max),
                0.5 * (self.y_min + self.y_max))

    @property
    def foot_point(self) -> tuple:
        """Bottom-center of the box, i.e. where the person touches the floor."""
        return (0.5 * (self.x_min + self.x_max), self.y_max)


class YoloPersonDetector:
    """Thin wrapper that runs YOLO and returns only person detections."""

    def __init__(self, model_path: str, confidence_threshold: float,
                 iou_threshold: float, image_size: int, device: str) -> None:
        """Load the model; an empty device string lets Ultralytics choose."""
        self._model = YOLO(model_path)
        if self._model.names.get(COCO_PERSON_CLASS_ID) != 'person':
            raise ValueError(
                f'Model {model_path} has no COCO "person" class at index '
                f'{COCO_PERSON_CLASS_ID}; a COCO-pretrained model is required.')
        self._confidence_threshold = confidence_threshold
        self._iou_threshold = iou_threshold
        self._image_size = image_size
        self._device = device or None

    def warmup(self) -> None:
        """
        Run one dummy inference so the first real frame is not delayed.

        The first call initialises CUDA kernels and fuses model layers, which
        can take more than a second.
        """
        dummy = np.zeros((self._image_size, self._image_size, 3), np.uint8)
        self.detect(dummy)

    def detect(self, bgr_image: np.ndarray) -> List[PersonDetection]:
        """Detect persons in a BGR image (OpenCV channel order)."""
        result = self._model.predict(
            bgr_image,
            classes=[COCO_PERSON_CLASS_ID],
            conf=self._confidence_threshold,
            iou=self._iou_threshold,
            imgsz=self._image_size,
            device=self._device,
            verbose=False,
        )[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        return [
            PersonDetection(float(x1), float(y1), float(x2), float(y2),
                            float(score))
            for (x1, y1, x2, y2), score in zip(boxes, scores)
        ]
