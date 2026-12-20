"""
Map of Dynamics: where persons walk in the warehouse, learned online.

The floor (odom frame) is divided into square cells. Every time a confirmed,
visible, moving track enters a cell, that counts as one *pass* of the cell,
with the walking direction (8 bins), the speed and the times since the
previous passes of the same cell. Walkers pass a cell in a regular rhythm;
a back-and-forth walker with different pauses on both sides alternates
between a short and a long interval, so the next interval is predicted as
the one before the last (period-2 rhythm; equal to the last one for a
regular rhythm). All counts fade exponentially with ``half_life`` (sim
time), so the map follows changes in the walkers' behaviour.

How long persons stay away is learned in two ways:

- Return times: when a cell is passed again in the opposite direction, the
  time since the previous pass is stored for the direction of that previous
  pass. A back-and-forth walker that passed towards its long pause comes
  back after (walk out + pause + walk back); this needs only the crossing
  itself in view.
- Pauses: a track that was seen walking, stops (speed below
  ``pause_speed``), and later walks off (leaves ``pause_radius``) adds the
  duration of its pause to the cell where it stood, and whether it turned
  back. Only pauses seen from the arrival to the departure count, and only
  if the person was measured standing for at least half of it (a turn at a
  corner only slows the track down briefly).

Gaps (stored by the person_stop node, see crossing_watch.py): the time from
a pass of a crossing of the robot's path in one direction until the next
pass of anybody, measured only while the camera saw the whole crossing
without a break. record_gap() stores them in the cell of the crossing
point, gaps_for() returns them; they are saved with the map.

Uses:
    crossings()        learned crossing points on the robot's path: path
                       cells passed often by persons walking *across* the
                       path. person_stop watches a crossing found here
                       before the camera sees anybody (crossing_fsm.py).
    expected_return()  when a person away from a crossing can be back in it:
                       from the moment the person was seen to stop at a
                       learned pause spot; else from the last pass and the
                       learned return time for its direction; else, if the
                       last pass went towards a pause spot where persons
                       turn back, walk there + pause + walk back. More
                       precise than the rhythm and aware of the direction;
                       dropped once the person is overdue, then the rhythm
                       applies.
    leaver_return()    earliest time the person of the last pass can be
                       back: its distance at the last measurement, walked
                       back at once. Keeps a crossing free while the camera
                       sees that person walk away, also before any rhythm
                       or return time is learned (a walker passing once).
    prior()           typical velocity at a position, the initial velocity
                       of a new track if one direction clearly dominates
                       there.

The map is stored in a JSON file on shutdown and loaded on start. It is in
the odom frame, which is only consistent between runs that start at the same
spawn pose (wheel odometry drifts ~1 cm over 75 m in the simulation).
"""

import dataclasses
from dataclasses import dataclass
import json
import math
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

BINS = 8
BIN_ANGLES = np.arange(BINS) * 2.0 * math.pi / BINS
# A pass is counted once per track and cell within this time (s), so a
# person standing on a cell border is not counted over and over.
REPEAT_GUARD = 1.0
# Inter-pass intervals shorter than this are the same pass seen twice.
MIN_INTERVAL = 0.3
# Walkers' lines are considered up to this distance (m) from a crossing.
MAX_REACH = 4.0
# Walking speed assumed at least (m/s) for arrival times: earlier is safer.
MIN_WALK_SPEED = 1.0
# A standing person measured within this time (s) is "in view now".
SEEN_NOW = 0.5
# Walking on at more than 120 deg to the arrival (cos < -0.5) is going back.
BACK_COS = -0.5
# Pause spots count as turning points if at least this share of the pauses
# there ended with going back.
TURN_SHARE = 0.5
# A predicted return is dropped this long (s) after the latest return ever
# seen: the person did not come back as learned.
RETURN_GRACE = 2.0

Key = Tuple[int, int]
Sequence2 = Tuple[float, float]


def cross(a: Sequence2, b: Sequence2) -> float:
    """Return the z component of the cross product of two floor vectors."""
    return float(a[0] * b[1] - a[1] * b[0])


def leaving_crossing(position: Sequence2, velocity: Sequence2,
                     crossing: Sequence2, direction: Sequence2,
                     tolerance: float) -> bool:
    """
    Tell whether a person walks away from a crossing along the walker's line.

    ``crossing``: crossing point, ``direction``: walking direction of its
    last pass (unit vector), both odom frame. The person is on the line
    through the crossing (at most ``tolerance`` m beside it, at most
    MAX_REACH m along it) and moves away from the crossing point.
    """
    offset = np.asarray(position, float) - np.asarray(crossing, float)
    if abs(cross(direction, offset)) > tolerance \
            or abs(float(np.dot(offset, direction))) > MAX_REACH:
        return False
    return float(np.dot(velocity, offset)) > 0.0


def direction_bin(angle: float) -> int:
    """Index of the direction bin of a heading (rad)."""
    return int(round(angle / (2.0 * math.pi / BINS))) % BINS


@dataclass(frozen=True)
class MoDConfig:
    """Tuning of the map of dynamics; values explained in map_of_dynamics.yaml."""

    cell_size: float = 0.25
    half_life: float = 600.0
    min_speed: float = 0.2
    max_interval: float = 30.0
    hotspot_passes: float = 2.0
    hotspot_radius: float = 0.3
    crossing_angle: float = 45.0
    default_interval: float = 4.0
    interval_factor: float = 0.7
    recent_factor: float = 2.5
    max_recent: float = 40.0
    prior_passes: float = 2.0
    prior_share: float = 0.6
    prior_sigma: float = 0.6
    pause_speed: float = 0.4
    pause_radius: float = 0.5
    pause_min: float = 1.0
    max_pause: float = 30.0
    pause_factor: float = 0.9
    pause_memory: int = 8
    pause_min_count: float = 0.5
    standing_timeout: float = 10.0


class Cell:
    """Learned statistics of one floor cell."""

    __slots__ = ('passes', 'directions', 'speed', 'last_pass',
                 'last_interval', 'prev_interval', 'last_direction',
                 'returns', 'pause_count', 'turn_count', 'pauses', 'stamp',
                 'last_track', 'gaps')

    def __init__(self, now: float) -> None:
        """Create an empty cell."""
        self.passes = 0.0
        self.directions = np.zeros(BINS)
        self.speed = 0.0
        self.last_pass = -math.inf
        self.last_interval = math.nan
        self.prev_interval = math.nan
        self.last_direction = math.nan   # heading of the last pass (rad)
        # Direction bin of a pass -> recent times (s) until the next pass in
        # the opposite direction.
        self.returns: Dict[int, List[float]] = {}
        self.pause_count = 0.0           # pauses here, faded like passes
        self.turn_count = 0.0            # of these: went back afterwards
        self.pauses: List[float] = []    # recent pause durations (s)
        self.stamp = now
        self.last_track: Optional[int] = None  # track of the last pass
        # Direction bin of a pass of a crossing -> recent times (s) until
        # the next pass (any direction, anybody), see record_gap().
        self.gaps: Dict[int, List[float]] = {}

    def next_interval(self) -> float:
        """Predicted time between the last and the next pass (NaN: unknown)."""
        if math.isnan(self.prev_interval):
            return self.last_interval
        return self.prev_interval


@dataclass(frozen=True)
class Crossing:
    """A learned crossing point on the robot's path."""

    s: float
    index: int
    position: np.ndarray
    passes: float
    last_pass: float
    interval: float
    speed: float
    # Walking direction of the last pass (unit vector), None if unknown.
    direction: Optional[np.ndarray] = None
    # Learned time from a pass in that direction until the person is back
    # (shortest and longest seen), NaN if unknown.
    back_after: float = math.nan
    back_latest: float = math.nan
    # Time of the pass these return times count from (nearest cell).
    back_from: float = math.nan
    # Arc length (m) of the walker's line nearest to the robot: the first
    # cell walked across the path (or pause spot in the crossing), projected
    # onto it. Before s if the
    # crossing has several lines (a corner where the walker steps onto the
    # lane, merged with a curve of the path behind it). NaN: as s.
    near_s: float = math.nan
    # Track that made the last pass (this run only), None if unknown.
    last_track: Optional[int] = None

    def hold_start(self, person_radius: float, clearance: float,
                   stop_gap: float) -> float:
        """
        First blocked arc length (m) for the robot front.

        A planner that stops ``stop_gap`` before the first blocked cell then
        keeps ``clearance`` between the robot front and the body edge of a
        person (``person_radius``) on the nearest part of the walker's line.
        """
        near = self.s if math.isnan(self.near_s) else self.near_s
        return near - person_radius - clearance + stop_gap


@dataclass(eq=False)
class HeldCrossing:
    """A learned crossing close ahead, fixed in the odom frame (by identity)."""

    near: np.ndarray        # nearest point of the walker's line (hold point)
    centre: np.ndarray      # crossing point (Crossing.position)
    seen: float             # last time the map reported it
    # When the robot decided to drive across (NaN: not decided). Kept by
    # the speed planner that uses the crossing.
    committed: float = math.nan


class CrossingMemory:
    """
    Keeps learned crossings close ahead in place.

    The map reports a crossing at the middle of its strongest 0.25 m cells.
    Cells that are passed again shift that point by 0.1-0.2 m from one cycle
    to the next, and with it the hold point and the time the robot needs to
    get across. A robot waiting in front of the crossing then creeps closer
    with every pass, or starts to cross and stops on the walker's line.

    Once the hold point of a crossing is ``latch_distance`` m ahead or
    closer, its geometry (nearest point of the walker's line and crossing
    point, odom frame) is frozen. Later reports of the same crossing (within
    ``match_radius`` m) keep the map's timing (passes, rhythm, return times)
    but get the frozen geometry, projected onto the current path. A crossing
    the map has not reported for ``timeout`` s is forgotten.
    """

    def __init__(self, latch_distance: float, match_radius: float = 0.5,
                 timeout: float = 2.0) -> None:
        """Create an empty memory."""
        self.latch_distance = latch_distance
        self.match_radius = match_radius
        self.timeout = timeout
        self.held: List[HeldCrossing] = []

    def stabilize(self, crossings: Sequence['Crossing'], path: np.ndarray,
                  step: float, now: float, hold_start
                  ) -> List[Tuple['Crossing', Optional[HeldCrossing]]]:
        """
        Crossings with frozen geometry where it is held.

        ``path``: odom frame, starting at the robot, spacing ``step``;
        ``hold_start(crossing)``: first blocked arc length (m) of a
        crossing. Returns (crossing, held entry or None) per crossing.
        """
        self.held = [h for h in self.held if now - h.seen <= self.timeout]
        free = list(self.held)
        out = []
        for crossing in crossings:
            held = min((h for h in free if np.hypot(
                *(h.centre - crossing.position)) <= self.match_radius),
                key=lambda h: np.hypot(*(h.centre - crossing.position)),
                default=None)
            if held is None:
                if hold_start(crossing) > self.latch_distance:
                    out.append((crossing, None))
                    continue
                near_index = min(int(round(
                    (crossing.s if math.isnan(crossing.near_s)
                     else crossing.near_s) / step)), len(path) - 1)
                held = HeldCrossing(near=path[near_index].copy(),
                                    centre=crossing.position.copy(),
                                    seen=now)
                self.held.append(held)
            else:
                free.remove(held)
            held.seen = now
            centre = int(np.argmin(np.hypot(*(path - held.centre).T)))
            near = int(np.argmin(np.hypot(*(path - held.near).T)))
            out.append((dataclasses.replace(
                crossing, s=centre * step, index=centre,
                position=held.centre.copy(),
                near_s=min(near, centre) * step), held))
        return out


@dataclass(frozen=True)
class PauseSpot:
    """A place where persons pause, and for how long."""

    position: np.ndarray
    count: float        # pauses seen there, faded like passes
    shortest: float     # shortest of the recent pauses (s)
    longest: float      # longest of the recent pauses (s)
    pause: float        # predicted pause (s): pause_factor * shortest
    turn_share: float   # share of the pauses after which persons went back


@dataclass
class Standing:
    """A person seen standing still: a pause that is not over yet."""

    anchor: np.ndarray      # mean position while standing
    start: float            # when the person stopped
    last_seen: float
    last_slow: float        # last time measured below pause_speed
    heading: float          # walking direction on arrival, NaN if not seen
    samples: int = 1


@dataclass(frozen=True)
class Return:
    """When a person away from a crossing can be back in it."""

    time: float         # s from now until the person can be in the crossing
    seen: bool          # True: person seen standing beside the crossing
    remaining: float    # s until the person leaves its pause (0: any time)
    reason: str         # for the status line


class MapOfDynamics:
    """Sparse grid of cells, updated from tracks (see module docstring)."""

    def __init__(self, config: MoDConfig) -> None:
        """Create an empty map."""
        self.config = config
        self.cells: Dict[Key, Cell] = {}
        self._last_cell: Dict[int, Key] = {}
        self._counted: Dict[Tuple[int, Key], float] = {}
        self._standing: Dict[int, Standing] = {}
        # Track id -> (time, heading) when last seen walking.
        self._moving: Dict[int, Tuple[float, float]] = {}
        # Track id -> (time, position, speed) of its last measurement.
        self._seen: Dict[int, Tuple[float, np.ndarray, float]] = {}

    # --- Learning -------------------------------------------------------

    def key(self, position: Sequence2) -> Key:
        """Cell index of a floor position."""
        size = self.config.cell_size
        return (int(math.floor(position[0] / size)),
                int(math.floor(position[1] / size)))

    def centre(self, key: Key) -> np.ndarray:
        """Floor position of a cell centre."""
        size = self.config.cell_size
        return (np.array(key, float) + 0.5) * size

    def _decayed(self, cell: Cell, now: float) -> Cell:
        """Apply the exponential fading up to ``now``."""
        if now > cell.stamp:
            factor = 0.5 ** ((now - cell.stamp) / self.config.half_life)
            cell.passes *= factor
            cell.directions *= factor
            cell.pause_count *= factor
            cell.turn_count *= factor
            cell.stamp = now
        return cell

    def observe(self, tracks: Iterable[Tuple[int, np.ndarray, np.ndarray]],
                now: float) -> List[Tuple[np.ndarray, float]]:
        """
        Learn from confirmed, currently detected tracks.

        ``tracks``: (track id, position, velocity) in the odom frame.
        Returns the pauses that ended now: (where, duration in s).
        """
        c = self.config
        alive = set()
        ended = []
        for track_id, position, velocity in tracks:
            alive.add(track_id)
            key = self.key(position)
            previous = self._last_cell.get(track_id)
            self._last_cell[track_id] = key
            speed = float(np.hypot(*velocity))
            self._seen[track_id] = (now, np.array(position, float), speed)
            pause = self._observe_pause(track_id, np.asarray(position, float),
                                        np.asarray(velocity, float), now)
            if pause is not None:
                ended.append(pause)
            if previous is None or previous == key or speed < c.min_speed:
                continue
            if now - self._counted.get((track_id, key), -math.inf) \
                    < REPEAT_GUARD:
                continue
            self._counted[(track_id, key)] = now
            self._add_pass(key, velocity, speed, now, track_id)
        for track_id in list(self._last_cell):
            if track_id not in alive:
                del self._last_cell[track_id]
        self._counted = {k: t for k, t in self._counted.items()
                         if now - t < REPEAT_GUARD}
        # Out of view for a while: the pause may be over unseen.
        self._standing = {i: s for i, s in self._standing.items()
                          if now - s.last_seen <= c.standing_timeout}
        self._moving = {i: m for i, m in self._moving.items()
                        if now - m[0] <= c.max_pause}
        self._seen = {i: m for i, m in self._seen.items()
                      if now - m[0] <= c.max_recent}
        return ended

    def _observe_pause(self, track_id: int, position: np.ndarray,
                       velocity: np.ndarray, now: float
                       ) -> Optional[Tuple[np.ndarray, float]]:
        """Follow a track's pauses; returns (where, duration) when one ends."""
        c = self.config
        speed = float(np.hypot(*velocity))
        heading = math.atan2(velocity[1], velocity[0])
        standing = self._standing.get(track_id)
        if standing is None:
            if speed < c.pause_speed:
                moving = self._moving.get(track_id)
                self._standing[track_id] = Standing(
                    position.copy(), now, now, now,
                    math.nan if moving is None else moving[1])
            elif speed >= c.min_speed:
                self._moving[track_id] = (now, heading)
            return None
        if np.hypot(*(position - standing.anchor)) <= c.pause_radius:
            standing.last_seen = now
            if speed < c.pause_speed:
                standing.last_slow = now
                standing.samples += 1
                standing.anchor = standing.anchor + (
                    position - standing.anchor) / standing.samples
            return None
        # Walked off. The person left the anchor pause_radius / speed ago.
        del self._standing[track_id]
        self._moving[track_id] = (now, heading)
        duration = now - standing.start - c.pause_radius / max(
            speed, c.pause_speed)
        if (math.isnan(standing.heading)          # start unknown
                or not c.pause_min <= duration <= c.max_pause
                # mostly slowed down (a turn), not standing
                or standing.last_slow - standing.start < duration / 2.0):
            return None
        turned = math.cos(heading - standing.heading) < BACK_COS
        self._add_pause(standing.anchor, duration, turned, now)
        return standing.anchor.copy(), duration

    def _add_pause(self, position: np.ndarray, duration: float,
                   turned: bool, now: float) -> None:
        key = self.key(position)
        cell = self.cells.get(key)
        if cell is None:
            cell = self.cells[key] = Cell(now)
        self._decayed(cell, now)
        cell.pause_count += 1.0
        cell.turn_count += 1.0 if turned else 0.0
        cell.pauses = (cell.pauses + [duration])[-self.config.pause_memory:]

    def _add_pass(self, key: Key, velocity: np.ndarray, speed: float,
                  now: float, track_id: Optional[int] = None) -> None:
        cell = self.cells.get(key)
        if cell is None:
            cell = self.cells[key] = Cell(now)
        self._decayed(cell, now)
        angle = math.atan2(velocity[1], velocity[0])
        cell.directions[direction_bin(angle)] += 1.0
        cell.speed = speed if cell.passes < 1e-9 else \
            0.8 * cell.speed + 0.2 * speed
        cell.passes += 1.0
        gap = now - cell.last_pass
        if (MIN_INTERVAL < gap < self.config.max_interval
                and not math.isnan(cell.last_direction)
                and math.cos(angle - cell.last_direction) < BACK_COS):
            # Came back: how long it takes after a pass in that direction.
            back = direction_bin(cell.last_direction)
            cell.returns[back] = (cell.returns.get(back, []) + [gap])[
                -self.config.pause_memory:]
        cell.last_direction = angle
        cell.last_track = track_id
        if MIN_INTERVAL < gap < self.config.max_interval:
            cell.prev_interval, cell.last_interval = cell.last_interval, gap
        elif gap >= self.config.max_interval:
            # Long break: the old rhythm says nothing about the next pass.
            cell.prev_interval = cell.last_interval = math.nan
        cell.last_pass = now

    # --- Queries --------------------------------------------------------

    def _near_items(self, position: np.ndarray, radius: float,
                    now: float) -> List[Tuple[Key, Cell]]:
        size = self.config.cell_size
        reach = int(math.ceil(radius / size))
        cx, cy = self.key(position)
        out = []
        for ix in range(cx - reach, cx + reach + 1):
            for iy in range(cy - reach, cy + reach + 1):
                cell = self.cells.get((ix, iy))
                if cell is None:
                    continue
                if np.hypot(*(self.centre((ix, iy)) - position)) \
                        <= radius + size / 2.0:
                    out.append(((ix, iy), self._decayed(cell, now)))
        return out

    def cells_near(self, position: np.ndarray, radius: float,
                   now: float) -> List[Tuple[Key, Cell]]:
        """Cells within ``radius`` m of a position, faded to ``now``."""
        return self._near_items(np.asarray(position, float), radius, now)

    def _near(self, position: np.ndarray, radius: float,
              now: float) -> List[Cell]:
        return [cell for _, cell in self._near_items(position, radius, now)]

    def crossings(self, path: np.ndarray, step: float,
                  now: float) -> List[Crossing]:
        """
        Learned crossing points along ``path`` (odom frame, spacing ``step``).

        A path point is part of a crossing if the cells around it were passed
        at least ``hotspot_passes`` times by persons walking at more than
        ``crossing_angle`` to the path direction. Neighbouring points are
        merged; each crossing is reported at the middle of its strongest
        points, and ``near_s`` says where the first of its cells walked
        across lies along the path.
        """
        c = self.config
        if len(path) < 2 or not self.cells:
            return []
        tangent = np.gradient(path, axis=0)
        heading = np.arctan2(tangent[:, 1], tangent[:, 0])
        across = np.abs(np.sin(BIN_ANGLES[None, :] - heading[:, None])) \
            >= math.sin(math.radians(c.crossing_angle))
        scores = np.zeros(len(path))
        near = []
        # Per path point: centres of the cells walked across there, each on
        # its own as often as a hotspot needs (single passes are mostly
        # tracking noise beside the walker's line).
        walked = []
        for i, point in enumerate(path):
            items = self._near_items(point, c.hotspot_radius, now)
            cells = [cell for _, cell in items]
            near.append(cells)
            scores[i] = sum(float(cell.directions[across[i]].sum())
                            for cell in cells)
            walked.append([self.centre(key) for key, cell in items
                           if cell.directions[across[i]].sum()
                           >= c.hotspot_passes])
        spots = [spot.position for spot in self.pause_spots(now)]
        hot = scores >= c.hotspot_passes
        out = []
        i = 0
        while i < len(path):
            if not hot[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(path) and hot[j + 1]:
                j += 1
            # Middle of the strongest points: neighbouring points often have
            # the same score (same cells in reach); the first of them would
            # jump by up to a cell as the path samples move with the robot.
            run = scores[i:j + 1]
            top = np.flatnonzero(run >= run.max() - 1e-9)
            best = i + int(round(float(top.mean())))
            cells = list({id(cell): cell for k in range(i, j + 1)
                          for cell in near[k]}.values())
            # Rhythm of the most-passed cell that has one.
            timed = [cell for cell in cells
                     if not math.isnan(cell.next_interval())]
            interval = max(timed, key=lambda cell: cell.passes
                           ).next_interval() if timed else math.nan
            weight = sum(cell.passes for cell in cells)
            latest = max(cells, key=lambda cell: cell.last_pass)
            # Direction and return times from the cell nearest to the
            # crossing point: farther along the walker's line the person
            # turns back sooner (or later) than on the path itself.
            direction, back, back_from = None, [], math.nan
            known = [(np.hypot(*(self.centre(key) - path[best])), cell)
                     for key, cell in self._near_items(
                         path[best], c.hotspot_radius, now)
                     if not math.isnan(cell.last_direction)]
            if known:
                # Of the cells next to the path (e.g. both sides of it) the
                # one passed last.
                closest = min(distance for distance, _ in known)
                nearest = max((cell for distance, cell in known
                               if distance <= closest + c.cell_size / 2.0),
                              key=lambda cell: cell.last_pass)
                direction = np.array([math.cos(nearest.last_direction),
                                      math.sin(nearest.last_direction)])
                back_from = nearest.last_pass
                b = direction_bin(nearest.last_direction)
                back = [t for k in (b - 1, b, b + 1)
                        for t in nearest.returns.get(k % BINS, [])]
            # Nearest cell of the walker's line along the path (or learned
            # pause spot in the crossing, e.g. the corner where the walker
            # turns onto the lane): the path point closest to its centre.
            centres = [centre for k in range(i, j + 1)
                       for centre in walked[k]] + [
                spot for spot in spots
                if np.min(np.hypot(*(path[i:j + 1] - spot).T))
                <= c.hotspot_radius]
            near_s = min((float(np.argmin(np.hypot(*(path - centre).T)))
                          * step for centre in centres), default=best * step)
            out.append(Crossing(
                s=best * step, index=best, position=path[best].copy(),
                passes=float(scores[best]),
                last_pass=latest.last_pass,
                interval=interval,
                speed=sum(cell.speed * cell.passes for cell in cells)
                / max(weight, 1e-9),
                direction=direction,
                back_after=min(back) if back else math.nan,
                back_latest=max(back) if back else math.nan,
                back_from=back_from,
                near_s=min(near_s, best * step),
                last_track=latest.last_track))
            i = j + 1
        return out

    # --- Gaps -----------------------------------------------------------

    def record_gap(self, position: Sequence2, heading: float, gap: float,
                   now: float) -> None:
        """
        Store the time from a pass until the next pass of a crossing.

        ``position``: crossing point (odom frame), ``heading``: walking
        direction of the first pass (rad). Only gaps measured while the
        whole crossing was in view belong here: a pass missed in between
        would make the gap look longer than it is.
        """
        key = self.key(position)
        cell = self.cells.get(key)
        if cell is None:
            cell = self.cells[key] = Cell(now)
        self._decayed(cell, now)
        b = direction_bin(heading)
        cell.gaps[b] = (cell.gaps.get(b, []) + [float(gap)])[
            -self.config.pause_memory:]

    def gaps_for(self, position: Sequence2, heading: float, radius: float,
                 now: float) -> List[float]:
        """Return the stored gaps after passes in ``heading`` (``radius`` m)."""
        b = direction_bin(heading)
        return [g for _, cell in self._near_items(
                    np.asarray(position, float), radius, now)
                for k in (b - 1, b, b + 1)
                for g in cell.gaps.get(k % BINS, [])]

    # --- Pauses ---------------------------------------------------------

    def pause_at(self, position: Sequence2,
                 now: float) -> Optional[PauseSpot]:
        """Learned pause within ``pause_radius`` of a position, or None."""
        c = self.config
        items = [(key, cell) for key, cell in self._near_items(
            np.asarray(position, float), c.pause_radius, now) if cell.pauses]
        count = sum(cell.pause_count for _, cell in items)
        if count < c.pause_min_count:
            return None
        centre = sum(self.centre(key) * cell.pause_count
                     for key, cell in items) / count
        durations = [d for _, cell in items for d in cell.pauses]
        return PauseSpot(position=centre, count=count,
                         shortest=min(durations), longest=max(durations),
                         pause=c.pause_factor * min(durations),
                         turn_share=sum(cell.turn_count for _, cell in items)
                         / count)

    def pause_spots(self, now: float) -> List[PauseSpot]:
        """All learned pause spots (nearby cells merged)."""
        keys = sorted((key for key, cell in self.cells.items()
                       if cell.pauses),
                      key=lambda k: -self._decayed(self.cells[k],
                                                   now).pause_count)
        spots: List[PauseSpot] = []
        for key in keys:
            centre = self.centre(key)
            if any(np.hypot(*(centre - spot.position))
                   <= self.config.pause_radius for spot in spots):
                continue
            spot = self.pause_at(centre, now)
            if spot is not None:
                spots.append(spot)
        return spots

    def expected_return(self, crossing: Crossing, tangent: Sequence2,
                        now: float, clearance: float) -> Optional[Return]:
        """
        When a person away from ``crossing`` can be back in it.

        ``tangent``: direction of the robot's path at the crossing;
        ``clearance``: distance (m) from the crossing point at which a person
        blocks it. In this order:

        1. A person seen standing at a learned pause spot on a line across
           the path leaves after the learned pause and walks back.
        2. The learned return time for the direction of the last pass.
        3. The last pass went towards a pause spot where persons turn back:
           walk there, pause, walk back.

        None if nothing applies or the person is overdue (then the rhythm
        applies).
        """
        c = self.config
        tangent = np.asarray(tangent, float)
        tangent = tangent / max(float(np.hypot(*tangent)), 1e-9)
        speed = max(crossing.speed, MIN_WALK_SPEED)
        min_sine = math.sin(math.radians(c.crossing_angle))
        spots = self.pause_spots(now)
        best: Optional[Return] = None
        for standing in self._standing.values():
            in_view = now - standing.last_seen < SEEN_NOW
            if not in_view and standing.start < crossing.last_pass:
                continue  # crossed since (or someone else did)
            offset = crossing.position - standing.anchor
            distance = float(np.hypot(*offset))
            if not clearance < distance <= MAX_REACH or abs(
                    cross(tangent, offset / distance)) < min_sine:
                continue  # in the crossing (tracker), far, or not across
            spot = self._spot_near(spots, standing.anchor)
            if spot is None:
                continue
            arrived = not math.isnan(standing.heading)
            towards = arrived and float(np.dot(
                [math.cos(standing.heading), math.sin(standing.heading)],
                offset)) > 0.0
            if spot.turn_share < TURN_SHARE and not towards:
                continue  # persons walk on there, away from the crossing
            # Arrival not seen: since when is unknown, may leave any time.
            leave = standing.start + spot.pause if arrived else now
            remaining = max(0.0, leave - now)
            found = Return(remaining + (distance - clearance) / speed, True,
                           remaining, 'person pausing')
            if best is None or found.time < best.time:
                best = found
        if best is not None or crossing.direction is None \
                or not math.isfinite(crossing.back_from):
            return best
        since = now - crossing.back_from
        if math.isfinite(crossing.back_after):
            if since > crossing.back_latest + RETURN_GRACE:
                return None  # overdue: did not come back as learned
            return Return(max(0.0, crossing.back_after - clearance / speed
                              - since), False, 0.0, 'learned return')
        nearest = None
        for spot in spots:
            offset = spot.position - crossing.position
            along = float(np.dot(offset, crossing.direction))
            if (spot.turn_share >= TURN_SHARE and 0.0 < along <= MAX_REACH
                    and abs(cross(crossing.direction, offset))
                    <= c.pause_radius
                    and (nearest is None or along < nearest[0])):
                nearest = (along, spot)
        if nearest is None:
            return None
        along, spot = nearest
        slowest = max(crossing.speed, 0.1)
        if since > 2.0 * along / slowest + spot.longest + RETURN_GRACE:
            return None  # overdue
        leave = along / speed + spot.pause - since
        return Return(max(0.0, leave + max(along - clearance, 0.0) / speed),
                      False, max(0.0, leave), 'pause ahead')

    def leaver_return(self, crossing: Crossing, now: float,
                      clearance: float) -> Optional[Return]:
        """
        Earliest time the person of the crossing's last pass can be back.

        That person was last measured d m from the crossing point. Turning
        round at once and walking back at the walker's speed, it is within
        ``clearance`` m of the point after (d - clearance) / speed. The bound
        grows while the camera sees the person walking away and counts down
        from the last measurement once it is out of view. It holds for this
        person only: None if the track of the last pass is not known.
        """
        track_id = crossing.last_track
        seen = None if track_id is None else self._seen.get(track_id)
        if seen is None:
            return None
        stamp, position, speed = seen
        distance = float(np.hypot(*(position - crossing.position)))
        speed = max(speed, crossing.speed, MIN_WALK_SPEED)
        time = stamp - now + max(distance - clearance, 0.0) / speed
        return Return(max(0.0, time), False, 0.0,
                      f'track {track_id} left, {distance:.1f} m away')

    def _spot_near(self, spots: List[PauseSpot],
                   position: np.ndarray) -> Optional[PauseSpot]:
        near = [s for s in spots
                if np.hypot(*(s.position - position))
                <= self.config.pause_radius]
        return min(near, key=lambda s: np.hypot(*(s.position - position)),
                   default=None)

    def expected_pass(self, crossing: Crossing,
                      now: float) -> Optional[float]:
        """
        Seconds from now until a person may pass the crossing again.

        None if nobody passed recently (no walker active there). 0 if the
        next pass is already due.
        """
        c = self.config
        interval = crossing.interval
        if math.isnan(interval):
            interval = c.default_interval
        since = now - crossing.last_pass
        if since > min(c.max_recent, c.recent_factor * interval):
            return None
        return max(0.0, c.interval_factor * interval - since)

    @staticmethod
    def approach_points(crossing: Crossing, normal: np.ndarray,
                        reach: float, step: float = 0.25) -> np.ndarray:
        """
        Floor points from which a walker could reach the crossing in time.

        Along the path normal at the crossing, both sides, up to ``reach`` m.
        If the camera sees all of them, the tracker will notice anybody
        coming, and the learned crossing need not be blocked.
        """
        distances = np.arange(step, max(reach, step) + 1e-9, step)
        offsets = np.concatenate([distances, -distances])
        return crossing.position + offsets[:, None] * np.asarray(normal)

    def prior(self, position: np.ndarray,
              now: float) -> Optional[Tuple[np.ndarray, float]]:
        """Typical velocity at ``position`` and its std. dev., or None."""
        c = self.config
        cells = self._near(np.asarray(position, float), c.cell_size, now)
        directions = sum((cell.directions for cell in cells),
                         np.zeros(BINS))
        total = float(directions.sum())
        if total < c.prior_passes:
            return None
        best = int(np.argmax(directions))
        if directions[best] / total < c.prior_share:
            return None
        speed = (sum(cell.speed * cell.passes for cell in cells)
                 / max(sum(cell.passes for cell in cells), 1e-9))
        angle = BIN_ANGLES[best]
        return (speed * np.array([math.cos(angle), math.sin(angle)]),
                c.prior_sigma)

    def summary(self, now: float) -> List[Tuple[np.ndarray, float, float,
                                                float]]:
        """(centre, passes, dominant angle, share) of every cell, for display."""
        out = []
        for key, cell in self.cells.items():
            self._decayed(cell, now)
            total = float(cell.directions.sum())
            if total < 1e-3:
                continue
            best = int(np.argmax(cell.directions))
            out.append((self.centre(key), cell.passes, BIN_ANGLES[best],
                        cell.directions[best] / total))
        return out

    # --- Storage --------------------------------------------------------

    def save(self, filename: str, now: float) -> None:
        """Write the map to a JSON file (times stored as ages)."""
        cells = []
        for key, cell in self.cells.items():
            self._decayed(cell, now)
            if cell.passes < 0.05 and cell.pause_count < 0.05 \
                    and not cell.gaps:
                continue
            cells.append({
                'key': list(key), 'passes': cell.passes,
                'directions': [float(v) for v in cell.directions],
                'speed': cell.speed,
                'pause_count': cell.pause_count,
                'turn_count': cell.turn_count,
                'pauses': [float(d) for d in cell.pauses],
                'returns': {str(k): [float(t) for t in v]
                            for k, v in cell.returns.items()},
                'gaps': {str(k): [float(t) for t in v]
                         for k, v in cell.gaps.items()},
                'pass_age': (now - cell.last_pass
                             if math.isfinite(cell.last_pass) else None),
                'last_interval': (None if math.isnan(cell.last_interval)
                                  else cell.last_interval),
                'prev_interval': (None if math.isnan(cell.prev_interval)
                                  else cell.prev_interval)})
        folder = os.path.dirname(filename)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(filename, 'w') as f:
            json.dump({'cell_size': self.config.cell_size, 'frame': 'odom',
                       'cells': cells}, f)

    def load(self, filename: str, now: float) -> int:
        """Read a map written by save(); returns the number of cells."""
        with open(filename) as f:
            data = json.load(f)
        if abs(data.get('cell_size', 0.0) - self.config.cell_size) > 1e-9:
            return 0  # different grid, start empty
        self.cells = {}
        for entry in data['cells']:
            cell = Cell(now)
            cell.passes = float(entry['passes'])
            cell.directions = np.array(entry['directions'], float)
            cell.speed = float(entry['speed'])
            cell.pause_count = float(entry.get('pause_count', 0.0))
            cell.turn_count = float(entry.get('turn_count', 0.0))
            cell.pauses = [float(d) for d in entry.get('pauses', [])]
            cell.returns = {int(k): [float(t) for t in v]
                            for k, v in entry.get('returns', {}).items()}
            cell.gaps = {int(k): [float(t) for t in v]
                         for k, v in entry.get('gaps', {}).items()}
            age = entry.get('pass_age')
            # Old passes are not "recent": nobody was seen there this run.
            cell.last_pass = -math.inf if age is None else now - age \
                - self.config.max_recent
            for name in ('last_interval', 'prev_interval'):
                value = entry.get(name)
                setattr(cell, name, math.nan if value is None
                        else float(value))
            self.cells[tuple(entry['key'])] = cell
        return len(self.cells)
