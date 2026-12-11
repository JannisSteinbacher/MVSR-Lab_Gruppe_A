"""Debug overlay for person detections."""

from typing import Optional, Sequence

import cv2
from dl_autonomous_driving.corridor import TrackView
from dl_autonomous_driving.ground_projection import GroundPoint
from dl_autonomous_driving.person_at_stairs import (LANE, OTHER,
                                                    PersonInImage, STAIRS,
                                                    UNKNOWN)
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


STOP_COLOR = (0, 0, 220)
DRIVE_COLOR = (0, 170, 0)


def draw_status(image: np.ndarray, stopped: bool, reason: str) -> np.ndarray:
    """Return a copy with a large red STOP or green DRIVE label (top right)."""
    canvas = image.copy()
    text = 'STOP' if stopped else 'DRIVE'
    color = STOP_COLOR if stopped else DRIVE_COLOR
    (text_w, text_h), _ = cv2.getTextSize(text, FONT, 1.4, 3)
    (reason_w, reason_h), _ = cv2.getTextSize(reason, FONT, 0.5, 1)
    pad = 10
    box_w = max(text_w, reason_w) + 2 * pad
    box_h = text_h + reason_h + 3 * pad
    x1 = canvas.shape[1] - box_w - 5
    y1 = 5
    cv2.rectangle(canvas, (x1, y1), (x1 + box_w, y1 + box_h), color,
                  cv2.FILLED)
    cv2.putText(canvas, text, (x1 + (box_w - text_w) // 2, y1 + pad + text_h),
                FONT, 1.4, TEXT_COLOR, 3, cv2.LINE_AA)
    cv2.putText(canvas, reason, (x1 + pad, y1 + box_h - pad), FONT, 0.5,
                TEXT_COLOR, 1, cv2.LINE_AA)
    return canvas


# Bird's-eye inset: size (px), scale (px per m) and colours.
INSET_W, INSET_H = 220, 180
INSET_SCALE = 60.0
INSET_BG = (40, 40, 40)
CORRIDOR_COLOR = (120, 90, 0)
FOV_COLOR = (200, 200, 0)
TRACK_COLOR = (0, 200, 255)
CROSSING_COLOR = (255, 0, 255)


def draw_birdseye(image: np.ndarray, path: np.ndarray, half_width: float,
                  tracks: Sequence[TrackView], horizon: float,
                  tan_half_fov: float,
                  crossing: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Return a copy with a top view of corridor and tracks (bottom right).

    The robot is at the bottom centre, looking up. Tracks are drawn filled
    while detected and as rings while coasting out of view; the line shows
    the predicted path over the horizon. Red marks a corridor conflict.
    ``crossing`` (robot frame) is the stairs walker's crossing point, drawn
    as a magenta line across the lane.
    """
    canvas = image.copy()
    inset = np.full((INSET_H, INSET_W, 3), INSET_BG, np.uint8)
    origin = np.array([INSET_W / 2.0, INSET_H - 15.0])

    def pixel(point: np.ndarray) -> tuple:
        # Robot frame: x forward = up, y left = left.
        u, v = origin + INSET_SCALE * np.array([-point[1], -point[0]])
        return int(round(u)), int(round(v))

    width_px = max(int(round(2.0 * half_width * INSET_SCALE)), 1)
    cv2.polylines(inset, [np.array([pixel(p) for p in path], np.int32)],
                  False, CORRIDOR_COLOR, width_px)
    reach = INSET_H / INSET_SCALE
    for side in (1.0, -1.0):
        cv2.line(inset, pixel((0.0, 0.0)),
                 pixel((reach, side * reach * tan_half_fov)), FOV_COLOR, 1,
                 cv2.LINE_AA)
    cv2.rectangle(inset, pixel((0.1, 0.09)), pixel((-0.1, -0.09)),
                  TEXT_COLOR, cv2.FILLED)
    if crossing is not None:
        cv2.line(inset, pixel(crossing + (0.0, 0.6)),
                 pixel(crossing - (0.0, 0.6)), CROSSING_COLOR, 2, cv2.LINE_AA)

    for track in tracks:
        color = STOP_COLOR if track.conflict_time is not None else TRACK_COLOR
        end = track.position + track.velocity * horizon
        cv2.line(inset, pixel(track.position), pixel(end), color, 1,
                 cv2.LINE_AA)
        cv2.circle(inset, pixel(track.position), 6, color,
                   cv2.FILLED if track.visible else 2, cv2.LINE_AA)

    cv2.putText(inset, f'{len(tracks)} track(s)', (5, 15), FONT, 0.45,
                TEXT_COLOR, 1, cv2.LINE_AA)
    h, w = canvas.shape[:2]
    canvas[h - INSET_H - 5:h - 5, w - INSET_W - 5:w - 5] = inset
    return canvas


# person_at_stairs debug view (BGR).
ZONE_COLORS = {LANE: (0, 200, 0), OTHER: (0, 140, 255), STAIRS: (0, 0, 255),
               UNKNOWN: (160, 160, 160)}
STAIRS_BOX_COLOR = (255, 128, 0)
LINE_COLOR = (0, 220, 255)


def draw_stairs_watch(image: np.ndarray, line_mask: Optional[np.ndarray],
                      stairs_box: Optional[Sequence[float]],
                      persons: Sequence[PersonInImage], at_stairs: bool,
                      stairs_side: Optional[str],
                      stairs_distance: float = float('inf')) -> np.ndarray:
    """
    Return a copy with lines, stairs box, person zones and the state.

    Each person is drawn in the colour of its zone, with the image line from
    the robot (bottom centre) to its foot point that decides the zone.
    """
    canvas = image.copy()
    h, w = canvas.shape[:2]
    if line_mask is not None and line_mask.shape[:2] == (h, w):
        lines = line_mask > 0
        canvas[lines] = (0.5 * canvas[lines]
                         + 0.5 * np.array(LINE_COLOR)).astype(np.uint8)
    if stairs_box is not None:
        x0, y0, x1, y1 = (int(v) for v in stairs_box)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), STAIRS_BOX_COLOR, 2)
        label = 'stairs'
        if stairs_distance != float('inf'):
            label += f' {stairs_distance:.1f} m'
        cv2.putText(canvas, label, (x0, max(15, y0 - 5)), FONT, 0.5,
                    STAIRS_BOX_COLOR, 2, cv2.LINE_AA)
    robot = (w // 2, h - 1)
    for person in persons:
        color = ZONE_COLORS[person.zone]
        x0, y0, x1, y1 = (int(v) for v in person.box)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
        cv2.line(canvas, robot, person.foot, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, person.foot, 4, color, cv2.FILLED)
        label = person.zone
        if person.direction:
            label += f', {person.direction}'
        cv2.putText(canvas, label, (x0, max(15, y0 - 5)), FONT, 0.5, color, 2,
                    cv2.LINE_AA)
    status = ('PERSON AT STAIRS' if at_stairs else 'no person at stairs')
    status += f'   stairs: {stairs_side or "?"}'
    cv2.rectangle(canvas, (0, 0), (w, 24), (0, 0, 0), cv2.FILLED)
    cv2.putText(canvas, status, (6, 17), FONT, 0.55,
                STOP_COLOR if at_stairs else DRIVE_COLOR, 2, cv2.LINE_AA)
    return canvas
