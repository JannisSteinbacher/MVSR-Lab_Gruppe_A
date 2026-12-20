"""
Persons on the floor: detections -> odom positions -> tracks -> map.

ROS-free core of person_stop_node:

    detections (level camera frame: x right, z forward)
        --odometry at the image stamp--> floor positions in the odom frame
        --Kalman tracker--> tracks with velocity
        --confirmed, measured tracks--> map of dynamics (learning)
"""

import dataclasses
import math
from typing import Iterable, List, Optional, Tuple

from dl_autonomous_driving.camera_model import CameraModel
from dl_autonomous_driving.map_of_dynamics import MapOfDynamics, MoDConfig
from dl_autonomous_driving.odometry import OdometryBuffer, Pose2D
from dl_autonomous_driving.person_tracker import (PersonTracker, Track,
                                                  TrackerConfig)
import numpy as np

# Odometry history for looking up the pose at (delayed) image time stamps.
ODOM_BUFFER_S = 2.0


class PersonWorld:
    """Odometry buffer, camera model, tracker and map of dynamics."""

    def __init__(self, camera: CameraModel, tracker: TrackerConfig,
                 mod: MoDConfig) -> None:
        """Create the parts; the camera's field of view comes later."""
        self.camera_defaults = camera
        self.camera: Optional[CameraModel] = None
        self.odometry = OdometryBuffer(ODOM_BUFFER_S)
        self.tracker = PersonTracker(tracker)
        self.mod = MapOfDynamics(mod)
        # Stamp and robot pose of the latest processed detection message.
        self.stamp = math.nan
        self.pose: Optional[Pose2D] = None

    def set_intrinsics(self, fx: float, cx: float) -> None:
        """Set the field of view from the camera matrix (first call wins)."""
        if self.camera is None:
            self.camera = dataclasses.replace(self.camera_defaults,
                                              tan_half_fov=cx / fx)

    def add_odometry(self, stamp: float, pose: Pose2D) -> None:
        """Store a wheel odometry pose."""
        self.odometry.add(stamp, pose)

    def update(self, stamp: float,
               points: Iterable[Tuple[float, float]]
               ) -> List[Tuple[np.ndarray, float]]:
        """
        Process the detections of one image taken at ``stamp``.

        ``points``: floor point under each person, (x right, z forward) in
        the level camera frame; NaN entries (feet not on the visible floor)
        are skipped. Returns the pauses that ended now (where, duration).
        Nothing happens before odometry and camera intrinsics are known.
        """
        pose = self.odometry.at(stamp)
        if pose is None or self.camera is None:
            return []
        camera = self.camera
        measurements = [camera.measurement(x, z, pose) for x, z in points
                        if math.isfinite(x) and math.isfinite(z)]
        mod = self.mod
        self.tracker.velocity_prior = \
            lambda position: mod.prior(position, stamp)
        self.tracker.update(stamp, measurements,
                            lambda position: camera.is_visible(position,
                                                               pose))
        self.stamp, self.pose = stamp, pose
        # Learn only from measured positions of trusted tracks.
        return mod.observe([(t.id, t.state[:2].copy(), t.state[2:].copy())
                            for t in self.learning_tracks()], stamp)

    def measured_tracks(self) -> List[Track]:
        """Return the tracks detected in the latest image (also tentative)."""
        return [t for t in self.tracker.tracks
                if t.visible and t.last_seen == t.stamp == self.stamp]

    def learning_tracks(self) -> List[Track]:
        """Return the confirmed tracks detected in the latest image."""
        return [t for t in self.measured_tracks()
                if self.tracker.is_confirmed(t)]

    def is_visible(self, position: np.ndarray,
                   pose: Optional[Pose2D] = None) -> bool:
        """Tell whether the detector would find a person at ``position``."""
        pose = self.pose if pose is None else pose
        if pose is None or self.camera is None:
            return False
        return self.camera.is_visible(np.asarray(position, float), pose)
