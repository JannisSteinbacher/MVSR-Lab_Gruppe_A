"""
Monocular distance estimation via projection onto the flat floor.

The camera sits at a known, fixed height above a flat floor, so every image
pixel below the horizon corresponds to exactly one point on the floor. For a
detected person the bottom edge of the bounding box is where the feet touch
the floor, so its pixel position yields the distance.

A pixel (u, v) defines the viewing ray (a, b, 1) in the camera optical frame
(REP 103: x right, y down, z forward) with a = (u - c_x) / f_x and
b = (v - c_y) / f_y. The camera may be pitched by an angle theta (positive =
looking down), so the ray is first rotated into a level frame:

    y_level = b * cos(theta) + sin(theta)      (downward component)
    z_level = cos(theta) - b * sin(theta)      (forward component)

and then scaled so that it descends exactly the camera height h:

    s = h / y_level,   z_forward = s * z_level,   x_right = s * a

For theta = 0 this reduces to the classic z_forward = f_y * h / (v - c_y).
Even small pitch angles matter: near the horizon a shift of a few pixels
changes the distance by metres.
"""

from dataclasses import dataclass
import math
from typing import Optional


@dataclass(frozen=True)
class GroundPoint:
    """A point on the floor, relative to the camera (level, not pitched)."""

    x_right: float
    z_forward: float


class GroundPlaneProjector:
    """Back-projects image pixels onto the floor plane."""

    # Rows closer than this to the horizon map to (nearly) infinite distances
    # and are therefore treated as not projectable.
    MIN_ROWS_BELOW_HORIZON = 1.0

    def __init__(self, fx: float, fy: float, cx: float, cy: float,
                 camera_height: float, image_height: int,
                 camera_pitch: float = 0.0) -> None:
        """
        Store intrinsics (pixels), camera height (m) and pitch (rad).

        The pitch follows REP 103: positive values tilt the camera downwards.
        """
        if fx <= 0.0 or fy <= 0.0:
            raise ValueError('Focal lengths must be positive.')
        if camera_height <= 0.0:
            raise ValueError('Camera height must be positive.')
        self._fx = fx
        self._fy = fy
        self._cx = cx
        self._cy = cy
        self._camera_height = camera_height
        self._sin_pitch = math.sin(camera_pitch)
        self._cos_pitch = math.cos(camera_pitch)
        self._last_row = float(image_height - 1)
        # The horizon is the row whose ray is level (y_level = 0).
        self._horizon_row = cy - fy * math.tan(camera_pitch)

    @property
    def horizon_row(self) -> float:
        """Image row of the horizon (the floor vanishes at this row)."""
        return self._horizon_row

    @property
    def min_visible_distance(self) -> float:
        """
        Closest floor distance that is still inside the image (last row).

        Floor points closer than this are hidden below the image border.
        """
        return self.project(self._cx, self._last_row).z_forward

    def is_cut_off_at_bottom(self, v: float) -> bool:
        """Check whether a box bottom touches the lower image border."""
        return v >= self._last_row - 1.0

    def project(self, u: float, v: float) -> Optional[GroundPoint]:
        """
        Project pixel (u, v) onto the floor.

        Returns None if the pixel lies on or above the horizon, i.e. it does
        not see the floor at all.
        """
        if v - self._horizon_row < self.MIN_ROWS_BELOW_HORIZON:
            return None
        a = (u - self._cx) / self._fx
        b = (v - self._cy) / self._fy
        y_level = b * self._cos_pitch + self._sin_pitch
        z_level = self._cos_pitch - b * self._sin_pitch
        scale = self._camera_height / y_level
        return GroundPoint(x_right=scale * a, z_forward=scale * z_level)
