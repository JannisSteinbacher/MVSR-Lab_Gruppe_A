"""
Special case at the stairs: wait until the crossing person is at the stairs.

Near the stairs a walker crosses the lane back and forth. The normal corridor
check lets the robot drive on as soon as the person has passed, and it then
creeps closer to the walker's line with every pass until the returning person
walks into it (README, section 7). Here the robot instead drives up to
``wait_distance`` in front of the point where the person crosses the middle
of the lane, holds there, and drives across once the person is at the
stairs (person_at_stairs node). No timing of the walker is assumed.

States:
    off       normal driving
    approach  stairs seen. Every crossing of the robot's axis (= middle of
              the lane) by a tracked person ahead is remembered as the
              crossing point (odom frame, so it stays put while the robot
              moves). Once the robot front is ``wait_distance`` in front of
              it: wait
    wait      hold until the person arrives at the stairs while the robot
              waits, then pass. The robot must see the change from "away" to
              "at the stairs" itself: if the person is already at the stairs
              when the robot reaches the line, it waits until the person has
              come back across and gone to the stairs again (otherwise the
              person may be about to leave the stairs)
    pass      drive across. Persons out of view are not assumed to turn
              around (see corridor.py), the person is known to be at the
              stairs. If the person is reported away from the stairs again
              before the robot front reached the line: wait again. Back to
              off once base_link is ``pass_distance`` past the line

The normal corridor check stays active in every state; this only adds a hold.
"""

from dataclasses import dataclass
import math
from typing import Dict, Iterable, Optional, Tuple

from dl_autonomous_driving.odometry import Pose2D
import numpy as np

OFF, APPROACH, WAIT, PASS = 'off', 'approach', 'wait', 'pass'


@dataclass(frozen=True)
class StairsConfig:
    """Stairs special case; values explained in person_stop.yaml."""

    wait_distance: float = 0.5
    robot_front: float = 0.038
    crossing_range: float = 3.0
    lane_tolerance: float = 0.5
    stairs_timeout: float = 10.0
    pass_distance: float = 0.4
    max_wait: float = 30.0
    max_pass_time: float = 10.0


class StairsCrossing:
    """State machine of the stairs special case (see module docstring)."""

    def __init__(self, config: StairsConfig) -> None:
        """Start in state off."""
        self.config = config
        self.state = OFF
        self.crossing: Optional[np.ndarray] = None
        self.message = ''
        self._crossing_time = -math.inf
        self._stairs_time = -math.inf
        self._at_stairs = False
        self._seen_away = False     # person away from stairs during wait
        self._state_since = 0.0
        self._last_positions: Dict[int, np.ndarray] = {}

    @property
    def turn_around(self) -> bool:
        """Whether out-of-view persons may turn around (corridor check)."""
        return self.state != PASS

    def stairs_visible(self, now: float) -> None:
        """Note that the stairs are in view."""
        self._stairs_time = now

    def person_at_stairs(self, at_stairs: bool) -> None:
        """Note the person_at_stairs state."""
        self._at_stairs = at_stairs
        if not at_stairs and self.state == WAIT:
            self._seen_away = True

    def observe(self, tracks: Iterable[Tuple[int, np.ndarray]], pose: Pose2D,
                now: float) -> None:
        """
        Look for persons crossing the robot's axis ahead.

        ``tracks``: (id, position in the odom frame) of the confirmed tracks
        detected in the current image; ``pose`` is the robot pose at the
        image time stamp.
        """
        positions = {i: np.asarray(p, float) for i, p in tracks}
        if self.state in (OFF, APPROACH):
            for i, position in positions.items():
                previous = self._last_positions.get(i)
                if previous is not None:
                    self._check_crossing(previous, position, pose, now)
        self._last_positions = positions

    def _check_crossing(self, p0: np.ndarray, p1: np.ndarray, pose: Pose2D,
                        now: float) -> None:
        # Both positions in the current robot frame: the robot moves too.
        y0 = pose.to_local(*p0)[1]
        y1 = pose.to_local(*p1)[1]
        if y0 == y1 or y0 * y1 > 0.0:
            return
        point = p0 + (p1 - p0) * (y0 / (y0 - y1))
        ahead = pose.to_local(*point)[0]
        if self.config.robot_front < ahead <= self.config.crossing_range:
            # A later crossing is seen from closer, so it is more accurate.
            self.crossing, self._crossing_time = point, now

    def step(self, pose: Pose2D, now: float) -> Optional[str]:
        """Advance the state; returns a hold reason, or None to drive."""
        cfg = self.config
        if self.state == OFF:
            if now - self._stairs_time > cfg.stairs_timeout:
                return None
            if now - self._crossing_time > cfg.stairs_timeout:
                self.crossing = None          # from somewhere else
            self._set(APPROACH, now, 'stairs ahead')

        if self.state == APPROACH:
            if self.crossing is None:
                if now - self._stairs_time > cfg.stairs_timeout:
                    self._set(OFF, now, 'stairs out of sight')
                return None
            ahead, lateral = self._front_to_crossing(pose)
            if ahead < 0.0 or abs(lateral) > cfg.lane_tolerance:
                # Front already over the line, or the lane turned away.
                self._set(OFF, now, 'crossing point not on the way')
                return None
            if ahead > cfg.wait_distance:
                return None
            self._set(WAIT, now, f'{ahead:.2f} m before the crossing point')

        if self.state == PASS:
            ahead, _ = self._front_to_crossing(pose)
            if ahead + cfg.robot_front < -cfg.pass_distance:
                self._set(OFF, now, 'crossing point passed')
                return None
            if now - self._state_since > cfg.max_pass_time:
                self._set(OFF, now, 'pass took too long')
                return None
            if self._at_stairs or ahead < 0.0:
                return None
            self._set(WAIT, now, 'person no longer at stairs')

        # WAIT
        if self._at_stairs and self._seen_away:
            self._set(PASS, now, 'person arrived at stairs')
            return None
        if now - self._state_since > cfg.max_wait:
            self._set(OFF, now, f'no arrival at the stairs within '
                                f'{cfg.max_wait:.0f} s')
            return None
        return 'waiting for person at stairs'

    def _front_to_crossing(self, pose: Pose2D) -> Tuple[float, float]:
        """Distance robot front -> crossing point (forward, lateral)."""
        x, y = pose.to_local(*self.crossing)
        return x - self.config.robot_front, y

    def _set(self, state: str, now: float, why: str) -> None:
        self.message = f'stairs: {self.state} -> {state} ({why})'
        self.state, self._state_since = state, now
        if state == WAIT:
            # Person already at the stairs: wait for the next arrival.
            self._seen_away = not self._at_stairs
        if state == OFF:
            self.crossing, self._crossing_time = None, -math.inf
