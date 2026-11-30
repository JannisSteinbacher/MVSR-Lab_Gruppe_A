"""Debug overlay for person detections."""

from typing import Optional, Sequence

import cv2
from dl_autonomous_driving.ground_projection import GroundPoint
from dl_autonomous_driving.yolo_person_detector import PersonDetection
import numpy as np

BOX_COLOR = (0, 200, 0)
TEXT_COLOR = (255, 255, 255)
HORIZON_COLOR = (200, 200, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _draw_label(image: np.ndarray, text: str, x: int, y: int) -> None:
    """Draw text on a filled background so it stays readable."""
    (width, height), baseline = cv2.getTextSize(text, FONT, 0.5, 1)
    y = max(y, height + baseline)
    cv2.rectangle(image, (x, y - height - baseline), (x + width, y),
                  BOX_COLOR, cv2.FILLED)
    cv2.putText(image, text, (x, y - baseline), FONT, 0.5, TEXT_COLOR, 1,
                cv2.LINE_AA)


def draw_detections(image: np.ndarray,
                    detections: Sequence[PersonDetection],
                    ground_points: Sequence[Optional[GroundPoint]],
                    cut_off: Sequence[bool],
                    horizon_row: Optional[float],
                    inference_ms: float) -> np.ndarray:
    """Return a copy of the image with boxes, distances and timing drawn."""
    canvas = image.copy()
    if horizon_row is not None:
        row = int(round(horizon_row))
        cv2.line(canvas, (0, row), (canvas.shape[1] - 1, row), HORIZON_COLOR,
                 1, cv2.LINE_AA)

    for detection, point, is_cut_off in zip(detections, ground_points,
                                            cut_off):
        x1, y1 = int(detection.x_min), int(detection.y_min)
        x2, y2 = int(detection.x_max), int(detection.y_max)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), BOX_COLOR, 2)
        u, v = detection.foot_point
        cv2.circle(canvas, (int(u), int(v)), 4, BOX_COLOR, cv2.FILLED)

        label = f'person {detection.score:.2f}'
        if point is not None:
            # A cut-off box means the feet are below the image border, so the
            # true distance is at most the projected value.
            prefix = '<' if is_cut_off else ''
            label += f' | {prefix}{point.z_forward:.2f} m'
        _draw_label(canvas, label, x1, y1)

    _draw_label(canvas, f'{len(detections)} person(s) | '
                f'{inference_ms:.1f} ms', 5, 20)
    return canvas
