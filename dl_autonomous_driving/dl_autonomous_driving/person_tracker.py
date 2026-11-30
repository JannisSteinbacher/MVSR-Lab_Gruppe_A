"""
Multi-person tracking on the floor with constant-velocity Kalman filters.

Every person is a track with the state [x, y, vx, vy] in the odom frame
(world-fixed). Tracking in a world-fixed frame matters: in the camera frame a
standing person seems to move quickly whenever the robot turns.

Per detection message:
    1. predict every track to the image time stamp,
    2. associate detections and tracks (greedy, nearest Mahalanobis distance
       first, inside a chi-square gate),
    3. correct matched tracks with their detection,
    4. handle unmatched tracks (see below),
    5. start a new track for every unmatched detection.

Unmatched tracks: if the predicted position is inside the camera view, the
person should have been seen, so it counts as a miss and the track is deleted
after a few misses. If it is outside the view (beside the robot, or below the
image), the track keeps "coasting" on its prediction for ``coast_time``
seconds: a person who walked out of view is still there, and its predicted
path is still checked against the robot's corridor. Tentative tracks (fewer
than ``confirm_hits`` detections) never coast, so a single false detection
cannot block the robot for seconds.
"""

from dataclasses import dataclass
import itertools
from typing import Callable, List, Sequence, Tuple

import numpy as np

# Only the position is measured.
H = np.hstack([np.eye(2), np.zeros((2, 2))])


@dataclass(frozen=True)
class TrackerConfig:
    """Tuning of the tracker; the values are explained in person_stop.yaml."""

    process_noise: float = 1.0
    initial_speed_sigma: float = 1.5
    gate: float = 9.21
    confirm_hits: int = 3
    max_misses: int = 3
    coast_time: float = 3.0


@dataclass(frozen=True)
class Measurement:
    """Floor position of one detected person in the odom frame."""

    position: np.ndarray
    covariance: np.ndarray


def transition(dt: float, q: float) -> Tuple[np.ndarray, np.ndarray]:
    """State transition F and process noise Q for a time step ``dt``."""
    f = np.eye(4)
    f[0, 2] = f[1, 3] = dt
    # Continuous white-noise acceleration model with spectral density q.
    q_pos, q_cross, q_vel = dt ** 3 / 3.0, dt ** 2 / 2.0, dt
    noise = q * np.array([[q_pos, 0.0, q_cross, 0.0],
                          [0.0, q_pos, 0.0, q_cross],
                          [q_cross, 0.0, q_vel, 0.0],
                          [0.0, q_cross, 0.0, q_vel]])
    return f, noise


class Track:
    """One tracked person: Kalman state, covariance and bookkeeping."""

    def __init__(self, track_id: int, measurement: Measurement, stamp: float,
                 initial_speed_sigma: float) -> None:
        """Start at the measured position with unknown velocity."""
        self.id = track_id
        self.state = np.concatenate([measurement.position, np.zeros(2)])
        self.covariance = np.zeros((4, 4))
        self.covariance[:2, :2] = measurement.covariance
        self.covariance[2:, 2:] = np.eye(2) * initial_speed_sigma ** 2
        self.stamp = stamp
        self.last_seen = stamp
        self.hits = 1
        self.misses = 0
        self.visible = True

    def predicted(self, stamp: float,
                  q: float) -> Tuple[np.ndarray, np.ndarray]:
        """State and covariance at ``stamp`` (the track is not changed)."""
        f, noise = transition(max(stamp - self.stamp, 0.0), q)
        return f @ self.state, f @ self.covariance @ f.T + noise


class PersonTracker:
    """Keeps the list of tracks up to date."""

    def __init__(self, config: TrackerConfig) -> None:
        """Create a tracker without tracks."""
        self.config = config
        self.tracks: List[Track] = []
        self._ids = itertools.count(1)

    def is_confirmed(self, track: Track) -> bool:
        """Track has been detected often enough to be trusted."""
        return track.hits >= self.config.confirm_hits

    def predict(self, track: Track,
                stamp: float) -> Tuple[np.ndarray, np.ndarray]:
        """State and covariance of ``track`` at ``stamp``."""
        return track.predicted(stamp, self.config.process_noise)

    def update(self, stamp: float, measurements: Sequence[Measurement],
               is_visible: Callable[[np.ndarray], bool]) -> None:
        """
        Process all detections of one camera image taken at ``stamp``.

        ``is_visible`` tells whether a floor position (odom frame) lies in the
        part of the camera view where the detector would find a person.
        """
        for track in self.tracks:
            track.state, track.covariance = self.predict(track, stamp)
            track.stamp = max(stamp, track.stamp)

        matches = self._associate(measurements)
        matched_tracks = {t for t, _ in matches}
        matched_measurements = {m for _, m in matches}

        for t, m in matches:
            self._correct(self.tracks[t], measurements[m])

        survivors = []
        for i, track in enumerate(self.tracks):
            if i in matched_tracks:
                survivors.append(track)
            elif self._keep_unmatched(track, stamp, is_visible):
                track.visible = False
                survivors.append(track)
        self.tracks = survivors

        for m, measurement in enumerate(measurements):
            if m not in matched_measurements:
                self.tracks.append(Track(next(self._ids), measurement, stamp,
                                         self.config.initial_speed_sigma))

    def _associate(self, measurements: Sequence[Measurement]
                   ) -> List[Tuple[int, int]]:
        """Greedy nearest-neighbour matching (few persons, so sufficient)."""
        candidates = []
        for t, track in enumerate(self.tracks):
            for m, measurement in enumerate(measurements):
                residual = measurement.position - H @ track.state
                innovation = (H @ track.covariance @ H.T
                              + measurement.covariance)
                distance = float(residual @ np.linalg.solve(innovation,
                                                            residual))
                if distance < self.config.gate:
                    candidates.append((distance, t, m))
        matches, used_t, used_m = [], set(), set()
        for _, t, m in sorted(candidates):
            if t not in used_t and m not in used_m:
                matches.append((t, m))
                used_t.add(t)
                used_m.add(m)
        return matches

    @staticmethod
    def _correct(track: Track, measurement: Measurement) -> None:
        """Kalman measurement update."""
        residual = measurement.position - H @ track.state
        innovation = H @ track.covariance @ H.T + measurement.covariance
        gain = track.covariance @ H.T @ np.linalg.inv(innovation)
        track.state = track.state + gain @ residual
        track.covariance = (np.eye(4) - gain @ H) @ track.covariance
        track.last_seen = track.stamp
        track.hits += 1
        track.misses = 0
        track.visible = True

    def _keep_unmatched(self, track: Track, stamp: float,
                        is_visible: Callable[[np.ndarray], bool]) -> bool:
        """Decide whether a track without detection in this image survives."""
        if not self.is_confirmed(track):
            return False
        if is_visible(track.state[:2]):
            track.misses += 1
            return track.misses < self.config.max_misses
        return stamp - track.last_seen < self.config.coast_time
