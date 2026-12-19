"""
Speed planning in space and time (ST graph) along the robot's own path.

The robot follows a fixed lane, so it does not have to choose *where* to
drive, only *when* and *how fast*. This module answers that question:

1. The path ahead (robot frame) is sampled every ``path_step`` metres up to
   ``length``: s = distance along the path.
2. Every source of occupancy (a tracked person under one motion hypothesis:
   constant velocity, turned around out of view, or walking straight to the
   path while its velocity is unknown; or a learned crossing point, see
   map_of_dynamics.py) blocks cells (t, s):
   at prediction time t the person is closer to the path point s than
   ``half_width`` plus a margin that grows with the position uncertainty.
3. The blocked cells are widened by ``time_buffer`` in time, so the robot
   passes at least that long before or after a person.
4. Candidate speed profiles are simulated with the acceleration limit:
   accelerate/brake to a constant target speed (``speed_levels`` targets
   between 0 and the speed cap) and "drive, then stop in front of the first
   blocked cell". The robot occupies [s - robot_rear, s + robot_front]. Of
   the profiles that touch no blocked cell, the one with the largest
   progress within the horizon wins. Its first step is the command.
5. Hysteresis per person: once the robot decided to let a person pass
   (yield), it does not change its mind and squeeze through in front of
   that person in a later cycle. The person's blocked cells are extended
   back to t = 0, so only "after the person" remains possible, until the
   person's constant-velocity prediction no longer touches the path.

The hard stop for persons right in front of the robot is not done here; it
stays in person_stop_node (short corridor check, always active).
"""

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

CV, TURN, APPROACH, LEARNED = 'cv', 'turn', 'approach', 'learned'


@dataclass(frozen=True)
class PlannerConfig:
    """Tuning of the speed planner; values explained in person_stop.yaml."""

    length: float = 3.0
    path_step: float = 0.05
    horizon: float = 4.0
    time_step: float = 0.1
    v_max: float = 0.22
    accel: float = 0.5
    speed_levels: int = 12
    time_buffer: float = 0.5
    half_width: float = 0.45
    sigma_factor: float = 1.0
    max_margin: float = 0.3
    robot_front: float = 0.038
    robot_rear: float = 0.102
    stop_gap: float = 0.05


@dataclass
class Occupancy:
    """Cells (time step k, path index i) blocked by one source."""

    label: str
    kind: str
    track_id: Optional[int]
    blocked: np.ndarray


@dataclass
class Profile:
    """A simulated speed profile: s and v at every time step."""

    name: str
    s: np.ndarray
    v: np.ndarray
    valid: bool = False


@dataclass
class Plan:
    """Result of one planning cycle (also used for the debug image)."""

    speed: float
    chosen: Profile
    candidates: List[Profile]
    blocked: np.ndarray
    widened: np.ndarray
    yielding: Set[int] = field(default_factory=set)
    reason: str = ''
    # No free profile: the sources that block even braking to a stop, with
    # the time (s) they touch the robot. Empty otherwise.
    blockers: List[Tuple[str, float]] = field(default_factory=list)


def resample_path(points: np.ndarray, step: float,
                  length: float) -> Optional[np.ndarray]:
    """
    Sample a polyline (robot frame, starting near the robot) every ``step``.

    The robot position (0, 0) is put in front, so s = 0 is base_link. The
    polyline is cut at ``length``. Returns None if it is too short to plan.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(points) == 0:
        return None
    # Start at the path point closest to the robot.
    start = int(np.argmin(np.hypot(points[:, 0], points[:, 1])))
    points = np.vstack([[0.0, 0.0], points[start:]])
    seg = np.hypot(*np.diff(points, axis=0).T)
    keep = np.concatenate([[True], seg > 1e-6])
    points = points[keep]
    if len(points) < 2:
        return None
    s_points = np.concatenate([[0.0], np.cumsum(np.hypot(
        *np.diff(points, axis=0).T))])
    total = min(float(s_points[-1]), length)
    if total < 2 * step:
        return None
    s = np.arange(0.0, total + step / 2.0, step)
    return np.column_stack([np.interp(s, s_points, points[:, 0]),
                            np.interp(s, s_points, points[:, 1])])


def blocked_cells(positions: np.ndarray, sigmas: Sequence[float],
                  path: np.ndarray, config: PlannerConfig) -> np.ndarray:
    """
    Cells (k, i) where a predicted person position is too close to the path.

    ``positions`` (K x 2, robot frame) and ``sigmas`` are the prediction at
    every time step. Positions behind the robot's rear are ignored: the path
    leads away from them.
    """
    positions = np.asarray(positions, dtype=float)
    margin = np.minimum(config.sigma_factor * np.asarray(sigmas, float),
                        config.max_margin)
    distance = np.linalg.norm(positions[:, None, :] - path[None, :, :],
                              axis=2)
    blocked = distance < (config.half_width + margin)[:, None]
    blocked[positions[:, 0] < -config.robot_rear] = False
    return blocked


def widen_in_time(blocked: np.ndarray, steps: int) -> np.ndarray:
    """Block a cell also ``steps`` time steps before and after."""
    if steps <= 0 or not blocked.any():
        return blocked.copy()
    out = blocked.copy()
    for shift in range(1, steps + 1):
        out[shift:] |= blocked[:-shift]
        out[:-shift] |= blocked[shift:]
    return out


def fill_back_in_time(blocked: np.ndarray) -> np.ndarray:
    """Block every cell from t = 0 up to the last time it is blocked."""
    # Reverse cumulative OR along the time axis.
    return np.flip(np.logical_or.accumulate(np.flip(blocked, 0), 0), 0)


class SpeedPlanner:
    """Chooses the speed along the path; keeps the yield decisions."""

    def __init__(self, config: PlannerConfig) -> None:
        """Create a planner without yield decisions."""
        self.config = config
        self.steps = int(round(config.horizon / config.time_step))
        self.buffer_steps = int(round(config.time_buffer / config.time_step))
        self.yielding: Set[int] = set()

    @property
    def times(self) -> np.ndarray:
        """Return the prediction times in s from now (steps + 1 values)."""
        return np.arange(self.steps + 1) * self.config.time_step

    # --- Profiles -------------------------------------------------------

    def time_to_reach(self, distance: float, v0: float,
                      v_cap: float) -> float:
        """
        Least time (s) to drive ``distance`` m from speed v0.

        Accelerating with ``accel`` up to min(v_cap, v_max), also beyond the
        horizon. Used for blocks the horizon does not show.
        """
        c = self.config
        v_top = max(min(v_cap, c.v_max), 1e-3)
        v0 = min(max(v0, 0.0), v_top)
        if distance <= 0.0:
            return 0.0
        t_acc = (v_top - v0) / c.accel
        d_acc = 0.5 * (v0 + v_top) * t_acc
        if distance >= d_acc:
            return t_acc + (distance - d_acc) / v_top
        # Reached during the acceleration: distance = v0 t + a t^2 / 2.
        return (math.sqrt(v0 * v0 + 2.0 * c.accel * distance) - v0) / c.accel

    def block_start_step(self, start: float,
                         time_to_clear: float) -> Optional[int]:
        """
        First blocked time step of a crossing blocked from ``start`` s on.

        None if the block does not concern the robot. A block beyond the
        horizon is invisible to the planner: if the robot cannot be across
        (``time_to_clear`` s plus the time buffer) before it, the crossing is
        blocked at the last step, so the robot does not enter it.
        """
        first = int(math.ceil(start / self.config.time_step))
        if first <= self.steps:
            return max(first, 0)
        if time_to_clear + self.config.time_buffer <= start:
            return None
        return self.steps

    def simulate(self, name: str, v0: float, target: float,
                 s_stop: Optional[float] = None) -> Profile:
        """Accelerate/brake from v0 towards target; optionally stop at s_stop."""
        c = self.config
        dv = c.accel * c.time_step
        s = np.zeros(self.steps + 1)
        v = np.zeros(self.steps + 1)
        v[0] = v0
        for k in range(self.steps):
            v_next = min(target, v[k] + dv) if target >= v[k] else \
                max(target, v[k] - dv)
            if s_stop is not None:
                v_next = min(v_next, math.sqrt(
                    2.0 * c.accel * max(0.0, s_stop - s[k])))
            s[k + 1] = s[k] + 0.5 * (v[k] + v_next) * c.time_step
            if s_stop is not None and s[k] <= s_stop:
                s[k + 1] = min(s[k + 1], s_stop)
            v[k + 1] = v_next
        return Profile(name, s, v)

    def first_hit(self, profile: Profile, grid: np.ndarray) -> Optional[int]:
        """First time step at which the robot's extent touches a blocked cell."""
        c = self.config
        n = grid.shape[1]
        low = np.floor((profile.s - c.robot_rear) / c.path_step).astype(int)
        high = np.ceil((profile.s + c.robot_front) / c.path_step).astype(int)
        for k in range(len(profile.s)):
            a, b = max(low[k], 0), min(high[k], n - 1)
            if a <= b and grid[k, a:b + 1].any():
                return k
        return None

    def candidates(self, v0: float, v_cap: float,
                   grid: np.ndarray) -> List[Profile]:
        """Constant-target profiles and the stop-before-first-block profile."""
        c = self.config
        v_cap = max(0.0, min(v_cap, c.v_max))
        levels = max(c.speed_levels, 2)
        out = [self.simulate(f'{target:.2f} m/s', v0, target)
               for target in np.linspace(v_cap, 0.0, levels)]
        rows = np.flatnonzero(grid.any(axis=0))
        if len(rows):
            s_stop = rows[0] * c.path_step - c.robot_front - c.stop_gap
            if s_stop > 0.0:
                out.append(self.simulate(f'stop at {s_stop:.2f} m', v0,
                                         v_cap, s_stop))
        return out

    # --- Planning -------------------------------------------------------

    def plan(self, path: np.ndarray, occupancies: Sequence[Occupancy],
             v0: float, v_cap: float) -> Plan:
        """
        Choose the speed for the next control step.

        ``v0`` is the current speed command, ``v_cap`` the highest speed the
        lane follower (and the learned crossings) allow right now.
        """
        shape = (self.steps + 1, len(path))
        by_track: Dict[int, np.ndarray] = {}
        for occ in occupancies:
            if occ.kind == CV and occ.track_id is not None:
                by_track[occ.track_id] = occ.blocked
        # Persons that have left the route release their yield decision.
        self.yielding = {t for t in self.yielding
                         if t in by_track and by_track[t].any()}

        blocked = np.zeros(shape, bool)
        for occ in occupancies:
            cells = occ.blocked
            if occ.kind == CV and occ.track_id in self.yielding:
                cells = fill_back_in_time(cells)
            blocked |= cells
        widened = widen_in_time(blocked, self.buffer_steps)

        profiles = self.candidates(v0, v_cap, widened)
        for profile in profiles:
            profile.valid = self.first_hit(profile, widened) is None
        valid = [p for p in profiles if p.valid]
        blockers: List[Tuple[str, float]] = []
        if valid:
            chosen = max(valid, key=lambda p: (round(p.s[-1], 3), p.v[1]))
            reason = 'free' if chosen is profiles[0] else chosen.name
        else:
            # Nothing avoids every cell (person coming towards the robot):
            # brake as hard as allowed; the hard stop in the node covers the
            # rest.
            chosen = self.simulate('brake', v0, 0.0)
            blockers = self._blockers(chosen, occupancies)
            reason = 'no free profile, braking'
            if blockers:
                reason += ': ' + ', '.join(f'{label} at {t:.1f} s'
                                           for label, t in blockers)

        self._update_yield(profiles[0], chosen, by_track)
        if self.yielding and chosen is not profiles[0]:
            reason += ' | yield to ' + ', '.join(
                str(t) for t in sorted(self.yielding))
        return Plan(speed=float(chosen.v[1]), chosen=chosen,
                    candidates=profiles, blocked=blocked, widened=widened,
                    yielding=set(self.yielding), reason=reason,
                    blockers=blockers)

    def _blockers(self, profile: Profile,
                  occupancies: Sequence[Occupancy]) -> List[Tuple[str, float]]:
        """List the sources a profile runs into, with the time (s), soonest."""
        out = []
        for occ in occupancies:
            cells = occ.blocked
            if occ.kind == CV and occ.track_id in self.yielding:
                cells = fill_back_in_time(cells)
            k = self.first_hit(profile, widen_in_time(cells,
                                                      self.buffer_steps))
            if k is not None:
                out.append((occ.label, k * self.config.time_step))
        return sorted(out, key=lambda item: item[1])

    def _update_yield(self, fastest: Profile, chosen: Profile,
                      by_track: Dict[int, np.ndarray]) -> None:
        """Remember persons the chosen profile lets pass first."""
        c = self.config
        for track_id, cells in by_track.items():
            if track_id in self.yielding or not cells.any():
                continue
            widened = widen_in_time(cells, self.buffer_steps)
            if self.first_hit(fastest, widened) is None:
                continue  # this person does not slow the robot down
            first_k = int(np.flatnonzero(cells.any(axis=1))[0])
            last_s = int(np.flatnonzero(cells.any(axis=0))[-1]) * c.path_step
            cleared = np.flatnonzero(chosen.s - c.robot_rear > last_s
                                     + c.path_step)
            before = (len(cleared) > 0
                      and cleared[0] + self.buffer_steps < first_k)
            if not before:
                self.yielding.add(track_id)
