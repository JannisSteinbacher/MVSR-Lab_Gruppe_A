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

New tracks: the velocity is known only after a few detections. Until then
(``velocity_unknown``) the go decision and the emergency stop add a worst-case
hypothesis: the person walks straight towards the robot's path at
``approach_speed`` (``approach_positions``). Without it, a person stepping
out from behind a corner is predicted to stand still until the velocity is
estimated, and by then is already on the path. The hypothesis applies only
within ``unknown_time`` of the first detection: far away the position noise
keeps the velocity uncertain for good, and a person walking across far
ahead would block the path all the time.
"""

from dataclasses import dataclass
import itertools
import math
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

# Only the position is measured.
H = np.hstack([np.eye(2), np.zeros((2, 2))])


@dataclass(frozen=True)
class TrackerConfig:
    """Tuning of the tracker; the values are explained in map_of_dynamics.yaml."""

    process_noise: float = 1.0
    initial_speed_sigma: float = 1.5
    gate: float = 9.21
    confirm_hits: int = 3
    max_misses: int = 3
    coast_time: float = 3.0
    approach_speed: float = 1.35
    unknown_hits: int = 4
    unknown_speed_sigma: float = 0.7
    unknown_time: float = 0.5


@dataclass(frozen=True)
class Measurement:
    """Floor position of one detected person in the odom frame."""

    position: np.ndarray
    covariance: np.ndarray


def approach_positions(position: np.ndarray, path: np.ndarray,
                       times: np.ndarray, speed: float) -> np.ndarray:
    """
    Positions of a person walking straight to the nearest path point.

    ``position`` and ``path`` (N x 2) in the same frame; the person keeps
    walking in that direction after reaching the path. Returns K x 2 for the
    K ``times`` (s from now).
    """
    position = np.asarray(position, float)
    offset = np.asarray(path, float) - position
    distance = np.hypot(offset[:, 0], offset[:, 1])
    i = int(np.argmin(distance))
    if distance[i] < 1e-6:
        return np.tile(position, (len(times), 1))
    direction = offset[i] / distance[i]
    return position + np.outer(np.asarray(times, float) * speed, direction)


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
                 initial_speed_sigma: float,
                 initial_velocity: Optional[np.ndarray] = None) -> None:
        """Start at the measured position, velocity unknown or from a prior."""
        self.id = track_id
        velocity = np.zeros(2) if initial_velocity is None else \
            np.asarray(initial_velocity, float)
        self.state = np.concatenate([measurement.position, velocity])
        self.covariance = np.zeros((4, 4))
        self.covariance[:2, :2] = measurement.covariance
        self.covariance[2:, 2:] = np.eye(2) * initial_speed_sigma ** 2
        self.stamp = stamp
        self.born = stamp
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
        # Optional: typical (velocity, std. dev.) at a floor position, e.g.
        # from the map of dynamics. New tracks start with it instead of
        # velocity 0 +- initial_speed_sigma.
        self.velocity_prior: Optional[Callable[
            [np.ndarray], Optional[Tuple[np.ndarray, float]]]] = None

    def is_confirmed(self, track: Track) -> bool:
        """Track has been detected often enough to be trusted."""
        return track.hits >= self.config.confirm_hits

    def velocity_unknown(self, track: Track) -> bool:
        """
        Tell whether a new, visible track's velocity is still unreliable.

        Only within ``unknown_time`` s of the first detection. A person 5.5 m
        away keeps a velocity std. dev. of ~0.8 m/s (position noise ~1 m
        forward); without the time limit person_stop would assume for as
        long as that person is in view that it walks towards the path.
        """
        if (self.config.approach_speed <= 0.0 or not track.visible
                or track.stamp - track.born >= self.config.unknown_time):
            return False
        if track.hits < self.config.unknown_hits:
            return True
        sigma = math.sqrt(float(np.linalg.eigvalsh(
            track.covariance[2:, 2:])[-1]))
        return sigma > self.config.unknown_speed_sigma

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
                velocity, sigma = None, self.config.initial_speed_sigma
                if self.velocity_prior is not None:
                    prior = self.velocity_prior(measurement.position)
                    if prior is not None:
                        velocity, sigma = prior
                self.tracks.append(Track(next(self._ids), measurement, stamp,
                                         sigma, velocity))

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
