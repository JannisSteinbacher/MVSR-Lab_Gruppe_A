"""
Where the camera sees persons, and how accurate their floor positions are.

The person detector reports the floor point under a person relative to the
camera (level optical frame: x right, z forward). The robot frame
(base_link) has x forward and y left, and the camera sits ``camera_x`` in
front of base_link.
"""

from dataclasses import dataclass
import math

from dl_autonomous_driving.odometry import Pose2D
from dl_autonomous_driving.person_tracker import Measurement
import numpy as np


@dataclass(frozen=True)
class CameraModel:
    """Camera mounting, field of view and measurement noise."""

    camera_x: float = 0.08
    tan_half_fov: float = math.tan(math.radians(30.0))
    near_limit: float = 0.3
    max_range: float = 8.0
    edge_factor: float = 0.9
    sigma_min: float = 0.05
    sigma_forward_growth: float = 0.03
    sigma_lateral_growth: float = 0.02

    def measurement(self, x_right: float, z_forward: float,
                    pose: Pose2D) -> Measurement:
        """
        Convert a detection into a floor position (odom frame) + covariance.

        The forward error of the floor projection grows with the square of the
        distance (a pixel near the horizon covers a lot of floor), the lateral
        error grows linearly.
        """
        position = np.array(pose.to_world(self.camera_x + z_forward,
                                          -x_right))
        sigma_forward = self.sigma_min + self.sigma_forward_growth * z_forward ** 2
        sigma_lateral = self.sigma_min + self.sigma_lateral_growth * z_forward
        local = np.diag([sigma_forward ** 2, sigma_lateral ** 2])
        rotation = pose.rotation()
        return Measurement(position, rotation @ local @ rotation.T)

    def is_visible(self, position: np.ndarray, pose: Pose2D) -> bool:
        """
        Check whether a person at ``position`` (odom frame) should be detected.

        Persons too close (only legs in the image), too far (too small for the
        detector) or near the image border are not expected to be detected.
        """
        x, y = pose.to_local(float(position[0]), float(position[1]))
        forward = x - self.camera_x
        if not self.near_limit <= forward <= self.max_range:
            return False
        return abs(y) <= forward * self.tan_half_fov * self.edge_factor
