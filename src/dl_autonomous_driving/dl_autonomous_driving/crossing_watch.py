"""
Crossings of the robot's path: where persons walk across, and when.

A crossing is a point on the robot's path (odom frame) with the path
direction there (``tangent``) and its normal (the walker's line, roughly).
It is created from a person seen walking across the path ahead (live) or
from a learned crossing of the map of dynamics, and stays fixed in the odom
frame from then on, so the robot's stop points do not move with the map's
0.25 m cells.

Passes: on every detection message each crossing checks the tracks near it.
A pass is a sign change of a track's offset along the normal, at most
``pass_reach`` m from the crossing point along the path. Direction +1: along
the normal (to the left of the robot's path), -1: to the right.

Position: a crossing created from a person far ahead is placed where that
person's noisy track would cross the path, often 0.5 m off. Every pass
shows where the walker's line really crosses: the crossing point moves
along the path by ``refine_rate`` times the pass offset (not while the robot
is crossing, ``frozen``). Across the path it follows the current path
(snap()): a crossing placed from an earlier, bent path estimate lay 0.18 m
beside the lane, the strip was never fully in view and no gap was learned.

Gaps: the time from a pass in one direction until the next pass (anybody,
any direction) is how long the robot has after such a pass. It is stored in
the map of dynamics, but only if the camera saw the crossing without a break
between the two passes: a pass missed out of view would make the gap look
longer than it is and the robot would start into a returning person. "Saw
the crossing" means the strip ``view_half_width`` m on both sides of the
path, which every person crossing the path walks through: at 0.25 m a
walker at 1.35 m/s is in it for ~2.6 images at 7 Hz, enough for the two
detections a pass needs. That is the view from the hold point; from the
watch point the camera sees the whole zone. Decisions do not need
that unbroken view: any pass after the last one comes at least the shortest
learned gap later.
"""

from dataclasses import dataclass
import math
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from dl_autonomous_driving.map_of_dynamics import MapOfDynamics
from dl_autonomous_driving.odometry import Pose2D
import numpy as np

# Walking speed assumed when no pass has been measured (m/s).
DEFAULT_WALK_SPEED = 1.0
# Slower measured passes are clipped to this for zone times (m/s).
MIN_WALK_SPEED = 0.5
# Remembered passes per crossing (display, speeds).
PASS_MEMORY = 8
# A track's last offset is kept this long (s) for the sign change test.
OFFSET_MEMORY = 1.0


@dataclass(frozen=True)
class WatchConfig:
    """Tuning of the crossing watch; values explained in person_stop.yaml."""

    half_width: float = 0.45
    pass_reach: float = 1.0
    min_gap: float = 0.5
    max_gap: float = 30.0
    max_frame_gap: float = 0.6
    pass_min_hits: int = 2
    min_pass_speed: float = 0.3
    match_radius: float = 0.75
    forget_time: float = 10.0
    gap_radius: float = 0.5
    refine_rate: float = 0.5
    view_half_width: float = 0.2
    takt_tolerance: float = 1.0
    handover_time: float = 0.7
    handover_radius: float = 1.0
    activity_radius: float = 0.75


@dataclass(frozen=True)
class Pass:
    """One pass of a person through a crossing."""

    time: float
    direction: int      # +1 along the crossing's normal, -1 against it
    track_id: int
    speed: float


# --- Path geometry ------------------------------------------------------

def resample_path(points: np.ndarray, step: float,
                  length: float) -> Optional[np.ndarray]:
    """
    Sample a polyline (robot frame, starting near the robot) every ``step``.

    The robot position (0, 0) is put in front, so s = 0 is base_link. The
    polyline is cut at ``length``. Returns None if it is too short.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(points) == 0:
        return None
    start = int(np.argmin(np.hypot(points[:, 0], points[:, 1])))
    points = np.vstack([[0.0, 0.0], points[start:]])
    keep = np.concatenate([[True],
                           np.hypot(*np.diff(points, axis=0).T) > 1e-6])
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


def arc_path(linear: float, angular: float, length: float,
             step: float) -> np.ndarray:
    """Return the arc (robot frame) of the current command, ``length`` m."""
    s = np.arange(0.0, length + step / 2.0, step)
    if abs(linear) < 1e-6 or abs(angular / max(abs(linear), 1e-6)) < 1e-6:
        return np.column_stack([s, np.zeros_like(s)])
    radius = linear / angular
    return np.column_stack([radius * np.sin(s / radius),
                            radius * (1.0 - np.cos(s / radius))])


def path_tangents(path: np.ndarray) -> np.ndarray:
    """Return the unit direction of the path at every sample."""
    tangent = np.gradient(path, axis=0)
    return tangent / np.maximum(np.hypot(*tangent.T), 1e-9)[:, None]


def to_world(pose: Pose2D, points: np.ndarray) -> np.ndarray:
    """Convert N x 2 points from the robot frame to the odom frame."""
    return np.asarray(points, float) @ pose.rotation().T \
        + np.array([pose.x, pose.y])


def to_local(pose: Pose2D, points: np.ndarray) -> np.ndarray:
    """Convert N x 2 points from the odom frame to the robot frame."""
    return (np.asarray(points, float) - np.array([pose.x, pose.y])) \
        @ pose.rotation()


# --- Crossings ----------------------------------------------------------

class WatchedCrossing:
    """A crossing of the robot's path, fixed in the odom frame."""

    def __init__(self, crossing_id: int, centre: np.ndarray,
                 tangent: np.ndarray, source: str, now: float) -> None:
        """Create a crossing at ``centre`` with the path direction there."""
        self.id = crossing_id
        self.centre = np.asarray(centre, float).copy()
        tangent = np.asarray(tangent, float)
        self.tangent = tangent / max(float(np.hypot(*tangent)), 1e-9)
        self.normal = np.array([-self.tangent[1], self.tangent[0]])
        self.source = source            # 'live' or 'map'
        self.created = now
        self.seen_on_path = now
        self.last_pass: Optional[Pass] = None
        # Latest pass known (seen here or from the map of dynamics).
        self.last_activity = now
        self.passes: List[Pass] = []
        self.directions_seen = set()
        # Start of the current unbroken full view of the crossing zone.
        self.watched_since = math.nan
        self._last_frame = math.nan
        # Track id -> (stamp, offset along the path, offset along normal,
        # hits).
        self._offsets: Dict[int, Tuple[float, float, float, int]] = {}
        # Takt-Regel: gaps measured with a break in the view (direction ->
        # recent gaps). A pass missed in the break makes them too long, so
        # they only count next to a gap seen without a break (gaps()).
        self.unsure: Dict[int, List[float]] = {}
        self._tolerance = 1.0
        # Bookkeeping of the decision (gap_check.py).
        self.mode = ''
        self.zone_clear_since = math.nan
        # Recent times (s) the zone stayed free between two persons in it.
        self.free_times: List[float] = []
        # No position updates while the robot drives across.
        self.frozen = False

    def occupy(self, now: float, shortest: float, longest: float
               ) -> None:
        """Somebody is in the zone: note how long it was free before."""
        free = now - self.zone_clear_since          # NaN: was not free
        if shortest <= free <= longest:
            self.free_times = (self.free_times + [free])[-PASS_MEMORY:]
        self.zone_clear_since = math.nan

    def snap(self, point: np.ndarray, tangent: np.ndarray) -> None:
        """Put the crossing on the current path (nearest ``point``)."""
        if self.frozen:
            return
        norm = float(np.hypot(*tangent))
        if norm < 1e-9:
            return
        self.centre = np.asarray(point, float).copy()
        self.tangent = np.asarray(tangent, float) / norm
        self.normal = np.array([-self.tangent[1], self.tangent[0]])

    def local(self, position: np.ndarray) -> Tuple[float, float]:
        """Return the offset (along the path, along the normal) in m."""
        offset = np.asarray(position, float) - self.centre
        return (float(np.dot(offset, self.tangent)),
                float(np.dot(offset, self.normal)))

    def heading(self, direction: int) -> float:
        """Return the walking direction (rad, odom) of a pass."""
        n = direction * self.normal
        return math.atan2(n[1], n[0])

    def zone_points(self, half_width: float) -> np.ndarray:
        """Return the crossing point and the strip edges on both sides."""
        return self.centre + np.outer([-half_width, 0.0, half_width],
                                      self.normal)

    def watching_since(self, time: float) -> bool:
        """Tell whether the strip was in view without a break since ``time``."""
        return math.isfinite(self.watched_since) \
            and self.watched_since <= time

    def walk_speed(self) -> float:
        """Return the slowest recent pass speed (m/s), for zone times."""
        if not self.passes:
            return DEFAULT_WALK_SPEED
        return max(min(p.speed for p in self.passes), MIN_WALK_SPEED)

    def gaps(self, direction: int, mod: MapOfDynamics, radius: float,
             now: float) -> List[float]:
        """
        Return the usable gaps after a pass in ``direction``.

        Gaps seen without a break in the view (stored in the map of
        dynamics), plus the gaps measured with a break that fit them
        (Takt-Regel): not longer than the shortest unbroken one plus
        takt_tolerance s. Had a pass been missed in every such break, it
        would have to happen each round at the very moment the camera
        looked away, while the unbroken measurement saw none. A broken
        gap that is shorter counts anyway: the real gap was at most that
        long. Without an unbroken gap nothing counts.
        """
        sure = mod.gaps_for(self.centre, self.heading(direction), radius,
                            now)
        if not sure:
            return []
        limit = min(sure) + self._tolerance
        return sure + [g for g in self.unsure.get(direction, [])
                       if g <= limit]

    def observe(self, stamp: float,
                tracks: Iterable[Tuple[int, np.ndarray, np.ndarray, int]],
                fully_visible: bool, config: WatchConfig,
                mod: Optional[MapOfDynamics]) -> List[Pass]:
        """
        Log the passes in one detection message.

        ``tracks``: (id, position, velocity, hits) of the tracks detected in
        this image, odom frame; ``fully_visible``: the strip of the crossing
        is in the camera's view. Returns the new passes. A pass needs two
        detections of the same track on both sides, the second one of a
        track detected at least ``pass_min_hits`` times.
        """
        self._tolerance = config.takt_tolerance
        tracks = list(tracks)
        # Somebody near the crossing (seen now): it is in use, also if she
        # walks onto the path there instead of across (no pass).
        for _, position, _, _ in tracks:
            if float(np.hypot(*(np.asarray(position) - self.centre))) \
                    <= config.activity_radius:
                self.last_activity = max(self.last_activity, stamp)
        broken = math.isfinite(self._last_frame) \
            and stamp - self._last_frame > config.max_frame_gap
        if not fully_visible:
            self.watched_since = math.nan
        elif broken or math.isnan(self.watched_since):
            self.watched_since = stamp
        self._last_frame = stamp
        new = []
        seen = {track_id for track_id, _, _, _ in tracks}
        for track_id, position, velocity, hits in tracks:
            a, b = self.local(position)
            previous = self._offsets.get(track_id)
            self._offsets[track_id] = (stamp, a, b, hits)
            speed = float(np.hypot(*velocity))
            if previous is None:
                # Handover: close in front of the camera the detector loses
                # a person for a few images (only her legs in view) and the
                # tracker starts a new track on the other side. A track lost
                # just before, close by, on the other side, is the same
                # person; her speed is the distance over the time.
                previous = self._handover(track_id, stamp, a, b, seen,
                                          config)
                if previous is None:
                    continue
                t0, a0, b0, _ = previous
                moved = float(np.hypot(a - a0, b - b0))
                speed = moved / max(stamp - t0, 1e-3)
            elif hits < config.pass_min_hits:
                continue
            t0, a0, b0, _ = previous
            if (stamp - t0 > OFFSET_MEMORY or (b0 < 0.0) == (b < 0.0)
                    or max(abs(a0), abs(a)) > config.pass_reach):
                continue
            if speed < config.min_pass_speed:
                continue
            f = b0 / (b0 - b)
            time = t0 + f * (stamp - t0)
            if self.last_pass is not None \
                    and time - self.last_pass.time < config.min_gap:
                continue  # the same pass seen twice (jitter at the line)
            if not self.frozen:
                # Shift along the path only: offsets along the normal (sign
                # changes) stay valid.
                along = a0 + f * (a - a0)
                self.centre = self.centre \
                    + config.refine_rate * along * self.tangent
            done = Pass(time, 1 if b > b0 else -1, track_id, speed)
            self._record(done, config, mod)
            new.append(done)
        self._offsets = {i: o for i, o in self._offsets.items()
                         if stamp - o[0] <= OFFSET_MEMORY}
        return new

    def _handover(self, track_id: int, stamp: float, a: float, b: float,
                  seen: set, config: WatchConfig
                  ) -> Optional[Tuple[float, float, float, int]]:
        """Find a just lost track on the other side (see observe())."""
        best = None
        for other, (t0, a0, b0, hits0) in self._offsets.items():
            if other == track_id or other in seen \
                    or hits0 < config.pass_min_hits \
                    or not 0.0 < stamp - t0 <= config.handover_time \
                    or (b0 < 0.0) == (b < 0.0) \
                    or float(np.hypot(a - a0, b - b0)) \
                    > config.handover_radius:
                continue
            if best is None or t0 > best[1][0]:
                best = (other, (t0, a0, b0, hits0))
        if best is None:
            return None
        del self._offsets[best[0]]          # hand over only once
        return best[1]

    def _record(self, done: Pass, config: WatchConfig,
                mod: Optional[MapOfDynamics]) -> None:
        last = self.last_pass
        if (mod is not None and last is not None
                and done.time - last.time <= config.max_gap):
            gap = done.time - last.time
            if self.watching_since(last.time):
                mod.record_gap(self.centre, self.heading(last.direction),
                               gap, done.time)
            else:
                self.unsure[last.direction] = (self.unsure.get(
                    last.direction, []) + [gap])[-PASS_MEMORY:]
        self.last_pass = done
        self.last_activity = max(self.last_activity, done.time)
        self.passes = (self.passes + [done])[-PASS_MEMORY:]
        self.directions_seen.add(done.direction)


class CrossingWatcher:
    """All crossings near the robot's path."""

    def __init__(self, config: WatchConfig) -> None:
        """Create an empty watcher."""
        self.config = config
        self.crossings: List[WatchedCrossing] = []
        self._next_id = 1

    def ensure(self, centre: np.ndarray, tangent: np.ndarray, source: str,
               now: float, last_pass: float = math.nan) -> WatchedCrossing:
        """
        Return the crossing near ``centre``; create one if there is none.

        ``last_pass``: latest pass the map of dynamics knows there (a new
        map crossing starts with it instead of now as its last activity).
        """
        near = [(float(np.hypot(*(c.centre - centre))), c)
                for c in self.crossings]
        near = [(d, c) for d, c in near if d <= self.config.match_radius]
        if near:
            crossing = min(near, key=lambda item: item[0])[1]
        else:
            crossing = WatchedCrossing(self._next_id, centre, tangent,
                                       source, now)
            if math.isfinite(last_pass):
                crossing.last_activity = min(now, last_pass)
            self._next_id += 1
            self.crossings.append(crossing)
        crossing.seen_on_path = now
        return crossing

    def forget(self, now: float, keep: Optional[WatchedCrossing]) -> None:
        """Drop crossings not on the path for ``forget_time`` s."""
        self.crossings = [c for c in self.crossings
                          if c is keep or now - c.seen_on_path
                          <= self.config.forget_time]

    def merge(self) -> Dict[WatchedCrossing, WatchedCrossing]:
        """
        Merge crossings that moved within ``match_radius`` of each other.

        Two estimates of the same walker's line (from noisy far tracks)
        converge as passes refine them. The one with more passes is kept.
        Returns dropped -> kept.
        """
        dropped: Dict[WatchedCrossing, WatchedCrossing] = {}
        for i, a in enumerate(self.crossings):
            for b in self.crossings[i + 1:]:
                if a in dropped or b in dropped:
                    continue
                if np.hypot(*(a.centre - b.centre)) > self.config.match_radius:
                    continue
                keep, drop = (a, b) if (len(a.passes), -a.id) >= (
                    len(b.passes), -b.id) else (b, a)
                keep.seen_on_path = max(keep.seen_on_path, drop.seen_on_path)
                keep.last_activity = max(keep.last_activity,
                                         drop.last_activity)
                if keep.last_pass is None or (
                        drop.last_pass is not None
                        and drop.last_pass.time > keep.last_pass.time):
                    keep.last_pass = drop.last_pass
                keep.directions_seen |= drop.directions_seen
                for direction, gaps in drop.unsure.items():
                    keep.unsure[direction] = (keep.unsure.get(
                        direction, []) + gaps)[-PASS_MEMORY:]
                keep.free_times = (keep.free_times
                                   + drop.free_times)[-PASS_MEMORY:]
                keep.frozen = keep.frozen or drop.frozen
                dropped[drop] = keep
        self.crossings = [c for c in self.crossings if c not in dropped]
        return dropped

    def observe(self, stamp: float, pose: Pose2D,
                tracks: Iterable[Tuple[int, np.ndarray, np.ndarray, int]],
                is_visible: Callable[[np.ndarray, Pose2D], bool],
                mod: Optional[MapOfDynamics]) -> List[Tuple[
                    WatchedCrossing, Pass]]:
        """Log the passes of one detection message at all crossings."""
        tracks = list(tracks)
        out = []
        for crossing in self.crossings:
            visible = all(is_visible(point, pose) for point in
                          crossing.zone_points(self.config.view_half_width))
            for done in crossing.observe(stamp, tracks, visible,
                                         self.config, mod):
                out.append((crossing, done))
        return out


def live_crossings(tracks: Iterable[Tuple[int, np.ndarray, np.ndarray]],
                   path: np.ndarray, reach: float, half_width: float,
                   crossing_angle: float, min_speed: float,
                   horizon: float = 4.0, step: float = 0.1
                   ) -> List[Tuple[int, int]]:
    """
    Find path points (index) that persons walk across, with the track id.

    ``tracks``: (id, position, velocity) of confirmed tracks with a known
    velocity, ``path``: odom frame, up to ``reach`` m. A person counts if its
    straight walk (from 1 s ago to ``horizon`` s ahead) comes within
    ``half_width`` of the path at more than ``crossing_angle`` degrees.
    """
    if path is None or len(path) < 2:
        return []
    path = np.asarray(path, float)
    lengths = np.concatenate([[0.0], np.cumsum(np.hypot(
        *np.diff(path, axis=0).T))])
    path = path[lengths <= reach + 1e-9]
    if len(path) < 2:
        return []
    tangents = path_tangents(path)
    min_sine = math.sin(math.radians(crossing_angle))
    times = np.arange(-1.0, horizon + step / 2.0, step)
    out = []
    for track_id, position, velocity in tracks:
        speed = float(np.hypot(*velocity))
        if speed < min_speed:
            continue
        walk = np.asarray(position, float) + np.outer(times, velocity)
        distance = np.hypot(walk[:, None, 0] - path[None, :, 0],
                            walk[:, None, 1] - path[None, :, 1])
        k, i = np.unravel_index(int(np.argmin(distance)), distance.shape)
        if distance[k, i] > half_width:
            continue
        sine = abs(float(tangents[i, 0] * velocity[1]
                         - tangents[i, 1] * velocity[0])) / speed
        if sine >= min_sine:
            out.append((int(i), int(track_id)))
    return out
