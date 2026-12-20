"""
2-D robot poses from wheel odometry, looked up at past time stamps.

Persons are tracked in the world-fixed odom frame. Each detection belongs to
the camera image it was computed from, which is up to a few hundred
milliseconds old when it arrives, so the robot pose at exactly the image time
stamp is needed. This module buffers the odometry and interpolates it.
"""

from collections import deque
from dataclasses import dataclass
import math
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Pose2D:
    """Robot pose in the odom frame: position (m) and heading (rad)."""

    x: float
    y: float
    yaw: float

    def to_world(self, x: float, y: float) -> Tuple[float, float]:
        """Convert a point from the robot frame into the odom frame."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.x + c * x - s * y, self.y + s * x + c * y

    def to_local(self, x: float, y: float) -> Tuple[float, float]:
        """Convert a point from the odom frame into the robot frame."""
        dx, dy = x - self.x, y - self.y
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return c * dx + s * dy, -s * dx + c * dy

    def rotation(self) -> np.ndarray:
        """2x2 rotation matrix from the robot frame into the odom frame."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([[c, -s], [s, c]])


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    """Heading (rotation about z) of a quaternion."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class OdometryBuffer:
    """Keeps the poses of the last ``duration`` seconds for look-ups."""

    def __init__(self, duration: float) -> None:
        """Create an empty buffer."""
        self._duration = duration
        self._stamps: deque = deque()
        self._poses: deque = deque()

    def add(self, stamp: float, pose: Pose2D) -> None:
        """Append a pose; poses older than the buffer duration are dropped."""
        if self._stamps and stamp < self._stamps[-1]:
            # Simulation was reset (time jumped back): start over.
            self._stamps.clear()
            self._poses.clear()
        self._stamps.append(stamp)
        self._poses.append(pose)
        while self._stamps[-1] - self._stamps[0] > self._duration:
            self._stamps.popleft()
            self._poses.popleft()

    def latest(self) -> Optional[Pose2D]:
        """Newest pose, or None if no odometry has been received."""
        return self._poses[-1] if self._poses else None

    def at(self, stamp: float) -> Optional[Pose2D]:
        """
        Pose at ``stamp``, linearly interpolated between two odometry poses.

        Stamps outside the buffered range return the oldest or newest pose.
        """
        if not self._poses:
            return None
        if stamp <= self._stamps[0]:
            return self._poses[0]
        if stamp >= self._stamps[-1]:
            return self._poses[-1]
        # The buffer is short (about 100 poses), a linear search is enough.
        for i in range(1, len(self._stamps)):
            if self._stamps[i] >= stamp:
                t0, t1 = self._stamps[i - 1], self._stamps[i]
                p0, p1 = self._poses[i - 1], self._poses[i]
                a = (stamp - t0) / (t1 - t0) if t1 > t0 else 1.0
                # Interpolate the heading along the shorter way round.
                dyaw = math.atan2(math.sin(p1.yaw - p0.yaw),
                                  math.cos(p1.yaw - p0.yaw))
                return Pose2D(p0.x + a * (p1.x - p0.x),
                              p0.y + a * (p1.y - p0.y),
                              p0.yaw + a * dyaw)
        return self._poses[-1]
