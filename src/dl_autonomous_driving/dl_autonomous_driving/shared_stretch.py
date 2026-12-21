"""
Gemeinsames Stück: a stretch of the robot's path that persons walk *along*.

A crossing (crossing_watch.py) is walked across; here a person walks on the
robot's path itself, e.g. the square walker that comes from the side, turns
onto the lane at a corner and walks 4 m along it before it turns off again.
The robot must not stop on such a stretch, and it may only enter it if it
is off again before anybody can be at its position: a person walking in the
robot's direction is 4-5 times faster and would catch up from behind, where
the camera does not see.

Detection (find_stretches): path points whose map-of-dynamics cells were
passed by persons walking along the path direction (within along_angle,
either way) in the last active_time s, mostly (along_share) along and not
across (a crossing cell with one noisy velocity is no stretch), or where an
established track (live_min_hits) walks along the path right now. Runs of
such points longer than min_length m (gaps up to bridge m closed) form a
stretch. The path ahead is extended straight by
extend m: the lane follower's path ends 3.5 m ahead, a stretch often not.

Timetable (decide_stretch): every cell on the robot's way to the end of the
stretch that was passed recently, in any direction, is in the timetable:
also the corner where the walker comes in from the side, which is not part
of the stretch itself. The period of the stretch is the shortest interval
between two passes learned in any of its cells (one walker, one rhythm: a
cell that missed a pass shows a multiple of it). A cell's next pass is
expected one period (or its own shorter interval) after its last one; an
overdue cell may be passed any moment, unless the round it was due in has
already passed the stretch without it (a cell passed once by chance), and
intervals below min_period s are the same person turning in a cell. The
robot may start now if, for every expected pass, its body (moving as
RobotTiming predicts, slower in curves: drive_effort()) is at least
clearance m away along the path within time_buffer s of that pass, until
its rear has left the stretch. If no
start within one period works, there is no window (KEIN FENSTER): the robot
can never get through, e.g. a 4 m stretch that the robot needs 24 s for
while the walker comes every 18 s. Then it asks the lane follower to turn
around.
"""

from dataclasses import dataclass, field
import math
from typing import Any, List, Optional, Sequence, Tuple

from dl_autonomous_driving.gap_check import (drive_effort, from_effort,
                                             KEIN, LERNEN, RobotTiming,
                                             to_effort, TrackView, WENIG)
from dl_autonomous_driving.map_of_dynamics import (BIN_ANGLES, Cell,
                                                   MapOfDynamics)
import numpy as np


@dataclass(frozen=True)
class StretchConfig:
    """Tuning of the shared stretches; values explained in person_stop.yaml."""

    along_angle: float = 45.0
    min_passes: float = 0.5
    along_share: float = 0.5
    live_min_hits: int = 5
    radius: float = 0.3
    min_length: float = 1.0
    bridge: float = 0.5
    active_time: float = 40.0
    extend: float = 3.0
    watch_distance: float = 1.2
    min_period: float = 4.0
    clearance: float = 0.75
    time_buffer: float = 1.0
    window_step: float = 0.5
    turn_wait: float = 2.0
    turn_again: float = 30.0


@dataclass
class Stretch:
    """A shared stretch ahead: arc lengths of the (extended) path."""

    s0: float                    # first point walked along (m)
    s1: float                    # last point walked along (m)
    start: np.ndarray            # odom position of s0
    end: np.ndarray              # odom position of s1
    cells: List[Tuple[float, Cell]]   # (arc length, cell) walked along
    live: List[TrackView]        # persons walking on it now
    # (arc length, cell) passed recently anywhere on the robot's way from
    # its position to the end of the stretch (the timetable).
    timetable: List[Tuple[float, Cell]] = field(default_factory=list)
    # Path spacing (m) and effort per path point (gap_check.drive_effort).
    step: float = 0.05
    effort: np.ndarray = field(default_factory=lambda: np.zeros(1))


@dataclass(frozen=True)
class StretchDecision:
    """Whether the robot may enter the stretch now."""

    go: bool
    mode: str
    reason: str


def extend_path(path: np.ndarray, length: float, step: float) -> np.ndarray:
    """Continue a path (any frame) straight by ``length`` m."""
    if len(path) < 2 or length <= 0.0:
        return path
    direction = path[-1] - path[-2]
    norm = float(np.hypot(*direction))
    if norm < 1e-9:
        return path
    extra = np.arange(1, int(round(length / step)) + 1) * step
    return np.vstack([path, path[-1] + np.outer(extra, direction / norm)])


def _along(heading: float, angle: float, config: StretchConfig) -> bool:
    return abs(math.cos(angle - heading)) \
        >= math.cos(math.radians(config.along_angle))


def find_stretches(path: np.ndarray, step: float, mod: MapOfDynamics,
                   tracks: Sequence[TrackView], now: float,
                   half_width: float, config: StretchConfig,
                   slowdown: float = 0.0,
                   robot_path: Optional[np.ndarray] = None
                   ) -> List[Stretch]:
    """
    Shared stretches on ``path`` (odom frame, spacing ``step`` m).

    ``robot_path``: the same path in the robot frame (for the driving time).
    """
    if len(path) < 3:
        return []
    tangent = np.gradient(path, axis=0)
    heading = np.arctan2(tangent[:, 1], tangent[:, 0])
    cos_limit = math.cos(math.radians(config.along_angle))
    marked = np.zeros(len(path), bool)
    cells_at: List[List[Tuple[float, Any, Cell]]] = []
    passed_at: List[List[Tuple[float, Any, Cell]]] = []
    for i, point in enumerate(path):
        along = np.abs(np.cos(BIN_ANGLES - heading[i])) >= cos_limit
        here = []
        for key, cell in mod.cells_near(point, config.radius, now):
            if now - cell.last_pass > config.active_time:
                continue
            walked = float(cell.directions[along].sum())
            if walked >= config.min_passes and walked \
                    >= config.along_share * float(cell.directions.sum()):
                here.append((i * step, key, cell))
        cells_at.append(here)
        marked[i] = bool(here)
        passed_at.append([(i * step, key, cell) for key, cell
                          in mod.cells_near(point, half_width, now)
                          if now - cell.last_pass <= config.active_time])
    live: List[TrackView] = []
    for track in tracks:
        if not track.confirmed or track.unknown \
                or track.hits < config.live_min_hits:
            continue
        speed = float(np.hypot(*track.velocity))
        if speed < 0.3:
            continue
        distance = np.hypot(*(path - track.position).T)
        i = int(np.argmin(distance))
        if distance[i] > half_width:
            continue
        if _along(heading[i], math.atan2(track.velocity[1],
                                         track.velocity[0]), config):
            live.append(track)
            reach = int(round(0.5 / step))
            marked[max(i - reach, 0):i + reach + 1] = True
    # Close short gaps, then cut into runs.
    bridge = int(round(config.bridge / step))
    idx = np.flatnonzero(marked)
    for k in range(len(idx) - 1):
        if 1 < idx[k + 1] - idx[k] <= bridge + 1:
            marked[idx[k]:idx[k + 1]] = True
    out = []
    effort = drive_effort(path if robot_path is None else robot_path, step,
                          slowdown)
    i = 0
    while i < len(path):
        if not marked[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(path) and marked[j + 1]:
            j += 1
        if (j - i) * step >= config.min_length:
            on = [t for t in live if float(np.min(np.hypot(
                *(path[i:j + 1] - t.position).T))) <= half_width]
            cells = list({key: (s, cell) for k in range(i, j + 1)
                          for s, key, cell in cells_at[k]}.values())
            # Nearest arc length per cell up to the end of the stretch.
            table: dict = {}
            for k in range(j, -1, -1):
                for s, key, cell in passed_at[k]:
                    table[key] = (s, cell)
            out.append(Stretch(i * step, j * step, path[i].copy(),
                               path[j].copy(), cells, on,
                               list(table.values()), step, effort))
        i = j + 1
    return out


def _intervals(cell: Cell, config: StretchConfig) -> List[float]:
    # Shorter intervals are the same person turning or lingering in a cell.
    return [v for v in (cell.last_interval, cell.prev_interval)
            if not math.isnan(v) and v >= config.min_period]


def period_of(stretch: Stretch, config: StretchConfig = StretchConfig()
              ) -> float:
    """Shortest learned interval between passes of its cells (NaN: none)."""
    intervals = [v for _, cell in stretch.cells
                 for v in _intervals(cell, config)]
    return min(intervals) if intervals else math.nan


def travel(t: np.ndarray, v0: float, timing: RobotTiming) -> np.ndarray:
    """Distance (m) the robot drives in ``t`` s when it starts now."""
    v_max, accel = timing.v_max, timing.accel
    t = np.maximum(np.asarray(t, float) - max(timing.extra, 0.0), 0.0)
    ramp = max(v_max - v0, 0.0) / accel
    return np.where(t < ramp, v0 * t + 0.5 * accel * t * t,
                    v0 * ramp + 0.5 * accel * ramp * ramp
                    + v_max * (t - ramp))


def conflict(stretch: Stretch, now: float, delay: float, front: float,
             length: float, half_width: float, period: float, v0: float,
             timing: RobotTiming, config: StretchConfig) -> Optional[str]:
    """
    Check a start in ``delay`` s against the timetable of the stretch.

    ``front``: arc length of the robot front now; ``length``: robot length
    (front + rear). Returns why it does not work, or None.
    """
    out_at = stretch.s1 + half_width + length          # front, rear is off
    front_effort = to_effort(stretch.effort, stretch.step, front)

    def front_after(t: float) -> float:
        """Arc length of the robot front t s after the start."""
        return from_effort(stretch.effort, stretch.step, front_effort
                           + float(travel(t, start, timing)))

    start = v0 if delay <= 0.0 else 0.0
    t_out = delay + timing.time(max(to_effort(
        stretch.effort, stretch.step, out_at) - front_effort, 0.0),
                                v0 if delay <= 0.0 else 0.0) \
        + config.time_buffer
    latest = max((cell.last_pass for _, cell in stretch.cells),
                 default=-math.inf)
    for s_k, cell in stretch.timetable or stretch.cells:
        own = min(_intervals(cell, config), default=period)
        every = min(own, period)
        due = cell.last_pass + every
        if due < now:
            if latest >= due - 0.5 * every:
                continue        # its round went by without it: stale
            due = now                       # overdue: any moment
        rounds = np.arange(due, now + t_out + config.time_buffer + every,
                           every)
        for when in rounds:
            lo = max(when - config.time_buffer - now - delay, 0.0)
            hi = when + config.time_buffer - now - delay
            if hi < 0.0:
                # Expected before the robot starts: it waits in front.
                continue
            rear = front_after(lo) - length
            head = front_after(hi)
            if rear - config.clearance <= s_k <= head + config.clearance:
                return f'Person bei {s_k:.1f} m in {when - now:.1f} s'
    return None


def decide_stretch(stretch: Stretch, now: float, front: float,
                   length: float, half_width: float, v0: float,
                   timing: RobotTiming, config: StretchConfig
                   ) -> StretchDecision:
    """Decide whether the robot may enter the stretch now (module doc)."""
    for track in stretch.live:
        # A person on it walking towards the robot, or slower than the
        # robot: wait. One walking away faster is in the timetable.
        offset = np.dot(track.velocity, stretch.end - stretch.start)
        speed = float(np.hypot(*track.velocity))
        if offset <= 0.0 or speed < timing.v_max + 0.3:
            return StretchDecision(False, WENIG,
                                   f'Stück: Person {track.track_id} darauf')
    period = period_of(stretch, config)
    if math.isnan(period):
        return StretchDecision(False, LERNEN, 'Stück: lerne den Takt')
    why = conflict(stretch, now, 0.0, front, length, half_width, period,
                   v0, timing, config)
    if why is None:
        return StretchDecision(True, WENIG,
                               f'Stück frei (Takt {period:.1f} s)')
    for delay in np.arange(config.window_step, period + 1e-6,
                           config.window_step):
        if conflict(stretch, now, float(delay), front, length, half_width,
                    period, 0.0, timing, config) is None:
            return StretchDecision(False, WENIG,
                                   f'Stück: {why}, Fenster in {delay:.1f} s')
    return StretchDecision(False, KEIN,
                           f'Stück: kein Fenster (Takt {period:.1f} s, '
                           f'{stretch.s1 - stretch.s0:.1f} m)')
