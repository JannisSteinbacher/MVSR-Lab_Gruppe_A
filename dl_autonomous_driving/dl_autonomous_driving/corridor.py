"""
Check whether a person's predicted path crosses the driving corridor.

The corridor is the floor area the robot will drive over next: an arc of
``length`` metres starting at base_link, bent like the lane follower's current
velocity command (curvature = angular / linear velocity), widened by
``half_width`` to both sides. It is a fixed area, not time-aligned with the
robot's motion, which is conservative: a person who will cross anywhere in
the corridor within ``horizon`` seconds blocks the robot, even if the robot
might pass before or after.

Each track is predicted at time steps over the horizon. A step conflicts if
the predicted position is closer to the corridor centre line than
``half_width`` plus a safety margin that grows with the position
uncertainty (capped at ``max_margin``).

Tracks out of view get a second hypothesis: the person turns around right
now and walks back at the same speed. While a person is visible, a turn is
observed and the constant-velocity prediction adapts; out of view it is not,
and walkers in the warehouse turn around at the end of their path. Without
this, a robot that stopped for a crossing person drives on as soon as the
person has left the image, and creeps a bit closer to the crossing line with
every pass until the returning person walks into it.

Tracks out of view that walk away from a learned crossing along the
walker's line (map_of_dynamics.py) are predicted with the walker's learned
speed in that direction (``walk_away``). The tracker estimates the velocity
from the few images in which the person crossed the view, often only half
the real speed; predicted that slowly, the person stays in the corridor
after it has left, and the robot misses the gap in which it could cross.

Visible tracks whose velocity is not yet known (new tracks, see
person_tracker.py) get another hypothesis: the person walks straight towards
the path at walking speed. A person stepping out from behind a corner close
to the path stops the robot at once, not only once the velocity is known.
"""

from dataclasses import dataclass
import math
from typing import AbstractSet, List, Mapping, Optional

from dl_autonomous_driving.odometry import Pose2D
from dl_autonomous_driving.person_tracker import (approach_positions,
                                                  PersonTracker)
import numpy as np

# Below this linear speed the curvature w / v is meaningless (turning on the
# spot), so the corridor is straight.
MIN_SPEED = 0.02
# Tightest curve radius of the corridor (m); keeps it from curling up.
MIN_RADIUS = 0.3
PATH_STEP = 0.05


@dataclass(frozen=True)
class CorridorConfig:
    """Corridor geometry and prediction; values explained in person_stop.yaml."""

    length: float = 1.0
    half_width: float = 0.45
    horizon: float = 1.5
    time_step: float = 0.1
    sigma_factor: float = 1.0
    max_margin: float = 0.3


@dataclass(frozen=True)
class TrackView:
    """A track in the robot frame at the current time (for checks + display)."""

    track_id: int
    position: np.ndarray
    velocity: np.ndarray
    visible: bool
    conflict_time: Optional[float]


def walk_away_state(now_state: np.ndarray, velocity: np.ndarray,
                    since: float) -> np.ndarray:
    """
    State [x, y, vx, vy] of a track out of view now, walking at ``velocity``.

    ``now_state``: the tracker's prediction for now, ``since``: time (s)
    since the last measurement. Out of view the tracker only extrapolates, so
    the last measured position is now_state minus its velocity times since;
    from there the person walked at ``velocity``.
    """
    velocity = np.asarray(velocity, float)
    since = max(since, 0.0)
    position = now_state[:2] + (velocity - now_state[2:4]) * since
    return np.concatenate([position, velocity])


def centre_line(linear: float, angular: float, length: float) -> np.ndarray:
    """Points (robot frame, N x 2) along the corridor centre line."""
    s = np.arange(0.0, length + PATH_STEP / 2.0, PATH_STEP)
    curvature = angular / linear if linear > MIN_SPEED else 0.0
    curvature = float(np.clip(curvature, -1.0 / MIN_RADIUS, 1.0 / MIN_RADIUS))
    if abs(curvature) < 1e-6:
        return np.column_stack([s, np.zeros_like(s)])
    return np.column_stack([np.sin(curvature * s) / curvature,
                            (1.0 - np.cos(curvature * s)) / curvature])


def check_tracks(tracker: PersonTracker, pose: Pose2D, now: float,
                 path: np.ndarray, config: CorridorConfig,
                 turn_around: bool = True,
                 no_turn: AbstractSet[int] = frozenset(),
                 walk_away: Optional[Mapping[int, np.ndarray]] = None
                 ) -> List[TrackView]:
    """
    Predict every track over the horizon and find corridor conflicts.

    Returns one TrackView per track; ``conflict_time`` is the first time step
    (s from now) at which the person is predicted inside the corridor, or None.
    ``turn_around=False`` skips the turn-around hypothesis for tracks out of
    view (used while passing the stairs, where the person is known to pause);
    ``no_turn`` skips it for these track ids only (persons whose return the
    map of dynamics predicts). ``walk_away``: velocity (odom frame) to
    predict these track ids with instead of the tracker's estimate.
    """
    rotation_to_local = pose.rotation().T
    steps = np.arange(0.0, config.horizon + config.time_step / 2.0,
                      config.time_step)
    views = []
    walk_away = walk_away or {}
    for track in tracker.tracks:
        now_state, _ = tracker.predict(track, now)
        means, sigmas = [], []
        for step in steps:
            state, covariance = tracker.predict(track, now + step)
            means.append(state[:2])
            sigmas.append(math.sqrt(float(
                np.linalg.eigvalsh(covariance[:2, :2])[-1])))
        if track.id in walk_away:
            # Walks away from a learned crossing at the walker's speed.
            now_state = walk_away_state(now_state, walk_away[track.id],
                                        now - track.last_seen)
            means = now_state[:2] + np.outer(steps, now_state[2:])
        hypotheses = [np.array(means)]
        if turn_around and not track.visible and track.id not in no_turn:
            # Turned around now: from the current position, velocity negated.
            hypotheses.append(now_state[:2] - np.outer(steps, now_state[2:]))
        if tracker.velocity_unknown(track):
            # New track: may be walking straight towards the path.
            world_path = np.array([pose.to_world(x, y) for x, y in path])
            hypotheses.append(approach_positions(
                now_state[:2], world_path, steps,
                tracker.config.approach_speed))
        times = [_first_conflict(h, sigmas, steps, pose, path, config)
                 for h in hypotheses]
        times = [t for t in times if t is not None]
        views.append(TrackView(
            track_id=track.id,
            position=np.array(pose.to_local(now_state[0], now_state[1])),
            velocity=rotation_to_local @ now_state[2:],
            visible=track.visible,
            conflict_time=min(times) if times else None))
    return views


def _first_conflict(positions: np.ndarray, sigmas: List[float],
                    steps: np.ndarray, pose: Pose2D, path: np.ndarray,
                    config: CorridorConfig) -> Optional[float]:
    """First time step at which a predicted position is in the corridor."""
    for position, sigma, step in zip(positions, sigmas, steps):
        local = np.array(pose.to_local(position[0], position[1]))
        margin = min(config.sigma_factor * sigma, config.max_margin)
        clearance = float(np.min(np.linalg.norm(path - local, axis=1)))
        if clearance < config.half_width + margin:
            return float(step)
    return None
