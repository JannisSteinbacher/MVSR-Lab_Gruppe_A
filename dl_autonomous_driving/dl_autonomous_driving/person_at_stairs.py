"""
Decide from the camera image whether a person is on the stairs' side.

Port of tools/person_bei_stiege.py without ROS and without the networks: the
caller passes the person boxes, the yellow line mask and the stairs box of
one camera image.

Every person gets a zone per image:
    lane         the image line robot (bottom centre) -> foot point crosses
                 no yellow line
    stairs side  it crosses a line and the foot is on the same side of the
                 image (left/right) as the stairs, or the foot is close to
                 the stairs box (``margin`` person heights)
    other side   it crosses a line, on the side without stairs
    unknown      it crosses a line, but the stairs side is not known yet

Persons are followed over the images by their foot point; the sideways
movement gives the direction ("towards stairs" / "away").

State ``at_stairs`` (kept while the person is hidden or out of the image):
    becomes True   a person is on the stairs side for ``confirm`` images, or
                   a person walking towards the stairs leaves the image at
                   the stairs edge
    becomes False  for ``confirm`` images (images without persons do not
                   interrupt) a person is on the other side, or in the lane
                   walking away from the stairs, and nobody is on the stairs
                   side; or a person walking away leaves the image at the
                   other edge
The stairs side is remembered as well and only changes after the stairs were
seen on the other side in ``confirm`` images in a row. Then ``at_stairs`` and
the followed persons are reset, as they were worked out with the old side.
"""

from dataclasses import dataclass
import itertools
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

LANE, OTHER, STAIRS, UNKNOWN = 'lane', 'other side', 'stairs side', 'unknown'
TOWARDS, AWAY = 'towards stairs', 'away'
LEFT, RIGHT = 'left', 'right'

Box = Tuple[float, float, float, float]


@dataclass(frozen=True)
class StairsWatchConfig:
    """Tuning of the image logic; values explained in person_at_stairs.yaml."""

    margin: float = 0.65
    confirm: int = 3
    track_dist: float = 0.25
    track_memory: float = 2.0
    min_shift: float = 0.03
    edge: float = 0.05


@dataclass
class PersonInImage:
    """One detected person in the current image (for logic and display)."""

    box: Box
    foot: Tuple[int, int]
    zone: str
    direction: Optional[str] = None
    track_id: int = 0


class _ImageTrack:
    """A person followed over images by its foot point."""

    def __init__(self, track_id: int) -> None:
        self.id = track_id
        self.box: Optional[Box] = None
        self.foot: Tuple[int, int] = (0, 0)
        self.xs: List[int] = []
        self.direction: Optional[str] = None
        self.seen = 0.0
        self.gone = False


def crosses_line(mask: np.ndarray, p0: Tuple[int, int], p1: Tuple[int, int],
                 skip_px: int = 6) -> bool:
    """
    Check whether line pixels lie on the image line p0 -> p1.

    The last ``skip_px`` pixels before p1 are ignored, so a person standing
    right on a line does not count as being behind it.
    """
    n = int(max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1])))
    if n <= skip_px:
        return False
    xs = np.linspace(p0[0], p1[0], n).astype(int)[:n - skip_px]
    ys = np.linspace(p0[1], p1[1], n).astype(int)[:n - skip_px]
    h, w = mask.shape
    ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    return bool((mask[ys[ok], xs[ok]] > 0).any())


class PersonAtStairs:
    """Keeps the stairs side and the "person is at the stairs" state."""

    def __init__(self, config: StairsWatchConfig) -> None:
        """Start without stairs side, nobody at the stairs."""
        self.config = config
        self.stairs_side: Optional[str] = None
        self.at_stairs = False
        self._stairs_frames = 0
        self._side_pending = 0
        self._pending = 0
        self._tracks: List[_ImageTrack] = []
        self._ids = itertools.count(1)

    @property
    def stairs_visible(self) -> bool:
        """Stairs detected in the last ``confirm`` stairs images in a row."""
        return self._stairs_frames >= self.config.confirm

    def observe_stairs(self, box: Optional[Box],
                       image_width: int) -> Optional[str]:
        """
        Process the stairs detection of one image (None: no stairs).

        Returns a message when the remembered stairs side changed.
        """
        if box is None:
            self._stairs_frames = 0
            return None
        self._stairs_frames += 1
        seen = _side_of((box[0] + box[2]) / 2.0, image_width)
        if self.stairs_side is None:
            if not self.stairs_visible:
                return None
            self.stairs_side = seen
            return f'stairs seen on the {seen}'
        if seen == self.stairs_side:
            self._side_pending = 0
            return None
        self._side_pending += 1
        if self._side_pending < self.config.confirm:
            return None
        self.stairs_side, self._side_pending = seen, 0
        # State and directions were worked out with the old side (the robot
        # now comes from the other direction): start over.
        self.at_stairs, self._pending, self._tracks = False, 0, []
        return f'stairs now on the {seen} (state reset)'

    def observe_persons(self, stamp: float, line_mask: np.ndarray,
                        boxes: Sequence[Box], stairs_box: Optional[Box]
                        ) -> Tuple[List[PersonInImage], Optional[str]]:
        """
        Process the person boxes of one image taken at ``stamp`` (s).

        ``line_mask`` is the yellow line mask of the same camera (0 / 255),
        ``stairs_box`` the stairs in this image or None. Returns the persons
        with zone and direction, and a message if ``at_stairs`` changed.
        """
        h, w = line_mask.shape[:2]
        robot = (w // 2, h - 1)
        lines = cv2.dilate((line_mask > 0).astype(np.uint8) * 255,
                           np.ones((5, 5), np.uint8))
        persons = [self._classify(box, lines, robot, h, w, stairs_box)
                   for box in boxes]
        exited = self._update_tracks(persons, w, stamp)
        return persons, self._update_state(persons, exited)

    def _classify(self, box: Box, lines: np.ndarray, robot: Tuple[int, int],
                  h: int, w: int, stairs_box: Optional[Box]) -> PersonInImage:
        foot = (int((box[0] + box[2]) / 2.0), int(box[3]))
        near = False
        if stairs_box is not None:
            # Needed when the stairs lie across the view in front of the
            # robot: then the image side says little.
            m = self.config.margin * (box[3] - box[1])
            near = (stairs_box[0] - m <= foot[0] <= stairs_box[2] + m
                    and foot[1] <= stairs_box[3] + 0.15 * h)
        side = self.stairs_side
        if not crosses_line(lines, robot, foot):
            zone = LANE
        elif near or (side is not None and _side_of(foot[0], w) == side):
            zone = STAIRS
        elif side is None:
            zone = UNKNOWN
        else:
            zone = OTHER
        return PersonInImage(box=tuple(box), foot=foot, zone=zone)

    def _update_tracks(self, persons: List[PersonInImage], w: int,
                       stamp: float) -> Optional[str]:
        """
        Follow persons over images and set their direction.

        Returns TOWARDS / AWAY if a person walking that way just left the
        image at the edge on that side, else None.
        """
        side = self.stairs_side
        free = list(self._tracks)
        for p in persons:
            best = min(free, key=lambda t: _distance(t.foot, p.foot),
                       default=None)
            if (best is not None and _distance(best.foot, p.foot)
                    <= self.config.track_dist * w):
                free.remove(best)
                track = best
            else:
                track = _ImageTrack(next(self._ids))
                self._tracks.append(track)
            track.box, track.foot = p.box, p.foot
            track.seen, track.gone = stamp, False
            track.xs = (track.xs + [p.foot[0]])[-6:]
            dx = track.xs[-1] - track.xs[0]
            p.direction = None
            if side and len(track.xs) >= 2 and abs(dx) > (
                    self.config.min_shift * w):
                p.direction = TOWARDS if (dx < 0) == (side == LEFT) else AWAY
            track.direction = p.direction
            p.track_id = track.id

        exited = None
        edge = self.config.edge * w
        for track in free:
            if track.gone or track.box is None:
                continue
            track.gone = True
            if not side or not track.direction:
                continue
            left_edge, right_edge = track.box[0] < edge, track.box[2] > w - edge
            stairs_edge = left_edge if side == LEFT else right_edge
            other_edge = right_edge if side == LEFT else left_edge
            if track.direction == TOWARDS and stairs_edge:
                exited = TOWARDS
            elif track.direction == AWAY and other_edge:
                exited = AWAY
        self._tracks = [t for t in self._tracks
                        if stamp - t.seen <= self.config.track_memory]
        return exited

    def _update_state(self, persons: List[PersonInImage],
                      exited: Optional[str]) -> Optional[str]:
        """Set or reset ``at_stairs``; returns a message on a change."""
        if not self.at_stairs and exited == TOWARDS:
            return self._switch(True, 'person left the image towards the '
                                      'stairs')
        if self.at_stairs and exited == AWAY:
            return self._switch(False, 'person left the image away from the '
                                       'stairs')
        if not persons:
            return None                       # nobody seen: counter stays
        zones = [p.zone for p in persons]
        if not self.at_stairs:
            change = STAIRS in zones
        else:
            change = STAIRS not in zones and any(
                p.zone == OTHER or (p.zone == LANE and p.direction == AWAY)
                for p in persons)
        self._pending = self._pending + 1 if change else 0
        if self._pending < self.config.confirm:
            return None
        if self.at_stairs:
            return self._switch(False, 'person seen away from the stairs')
        return self._switch(True, 'person seen on the stairs side')

    def _switch(self, state: bool, why: str) -> str:
        self.at_stairs, self._pending = state, 0
        return (('PERSON AT STAIRS' if state else 'person no longer at stairs')
                + f' ({why})')


def _side_of(x: float, image_width: int) -> str:
    return LEFT if x < image_width // 2 else RIGHT


def _distance(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))
