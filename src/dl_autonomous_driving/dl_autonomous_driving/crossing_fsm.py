"""
State machine: when the robot drives, waits, and crosses.

    FAHREN       follow the lane. A person walking across the path ahead, or
                 a crossing learned by the map of dynamics (passed within
                 inactive_time), within detect_distance -> ANFAHREN.
    ANFAHREN     drive to the stop point of the crossing (full speed, the
                 last slow_distance m at approach_speed), brake there. Stop point: the watch point
                 (watch_distance m before the walker's line: the camera sees
                 the whole crossing zone, gaps are learned) while the
                 crossing is being learned or has no window, the hold point
                 (hold_distance m before the line) once a window is learned
                 (VIEL / WENIG ZEIT). If the gap check says go -> ÜBERQUEREN.
    BEOBACHTEN   standing at the stop point; the map of dynamics and the
                 crossing watch keep learning; the gap check runs every
                 cycle -> ÜBERQUEREN.
    ÜBERQUEREN   full speed (the lane follower's command) until the robot's
                 rear has left the zone -> FAHREN. The time needed is
                 measured (RobotTiming) unless a stop interrupted it.

Independent of the state:
    Notstopp     a person predicted inside the short corridor ahead within
                 corridor_horizon s stops the robot; it drives on after
                 release_delay s without such a person.
    Detektor     no detection message for detection_timeout s: stop.

A robot that finds itself already inside the zone of a crossing (a person
seen late) does not stop on the walker's line but drives across.

Gemeinsames Stück (shared_stretch.py): a stretch of the path that persons
walk along. The robot stops before it (watch point while the rhythm is
learned, hold point after), enters only if it is off again before anybody
can be at its position, and never stops on it (only the emergency stop
can). Crossings on such a stretch (e.g. the corner where the walker turns
onto the lane) are part of it, not targets of their own. If the stretch
has no window at all, the robot asks the lane follower to turn around.
"""

from dataclasses import dataclass, replace
import math
from typing import Any, List, Optional, Sequence, Tuple

from dl_autonomous_driving.crossing_watch import (CrossingWatcher,
                                                  live_crossings,
                                                  path_tangents, to_local,
                                                  to_world, WatchConfig,
                                                  WatchedCrossing)
from dl_autonomous_driving.gap_check import (decide, GapConfig,
                                             READY_MODES, RobotTiming,
                                             TrackView)
from dl_autonomous_driving.map_of_dynamics import MapOfDynamics
from dl_autonomous_driving.odometry import Pose2D
from dl_autonomous_driving.person_tracker import approach_positions
from dl_autonomous_driving.shared_stretch import (decide_stretch,
                                                  extend_path,
                                                  find_stretches, KEIN,
                                                  LERNEN, Stretch,
                                                  StretchConfig)
import numpy as np

FAHREN = 'FAHREN'
ANFAHREN = 'ANFAHREN'
BEOBACHTEN = 'BEOBACHTEN'
UEBERQUEREN = 'ÜBERQUEREN'


@dataclass(frozen=True)
class StopConfig:
    """Geometry and behaviour; values explained in person_stop.yaml."""

    v_max: float = 0.22
    accel: float = 0.5
    approach_speed: float = 0.12
    slow_distance: float = 1.0
    detect_distance: float = 3.0
    robot_front: float = 0.038
    robot_rear: float = 0.102
    hold_distance: float = 0.55
    watch_distance: float = 0.5
    stop_tolerance: float = 0.03
    on_path_tolerance: float = 0.5
    corridor_length: float = 0.6
    corridor_horizon: float = 0.8
    release_delay: float = 0.3
    detection_timeout: float = 3.0
    crossing_angle: float = 45.0
    approach_speed_person: float = 1.35
    initial_extra: float = 0.5


@dataclass(frozen=True)
class Output:
    """Result of one control cycle."""

    v_cap: float                 # speed limit (m/s); 0 = stand
    state: str
    reason: str
    target: Optional[WatchedCrossing] = None
    stop_s: float = math.nan     # stop point of the robot front (m ahead)
    crossing_s: float = math.nan  # walker's line (m ahead)
    decision: Optional[Any] = None   # Decision / StretchDecision
    stopped_by: str = ''         # 'Notstopp' / 'Detektor' or ''
    stretch: Optional[Stretch] = None  # shared stretch ahead / driven on
    turn_around: bool = False    # ask the lane follower to turn around


class CrossingFSM:
    """Decides each cycle how fast the robot may drive (see module doc)."""

    def __init__(self, config: StopConfig, gap: GapConfig,
                 watch: WatchConfig,
                 stretch: StretchConfig = StretchConfig()) -> None:
        """Start in FAHREN."""
        self.config = config
        self.gap = gap
        self.watch = watch
        self.stretch = stretch
        # Shared stretch being driven on: (start, end) in the odom frame.
        self.on_stretch: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._no_window_since = math.nan
        self._turn_asked = -math.inf
        self._blocked = False
        self._conflict_reason: Optional[str] = None
        self.timing = RobotTiming(config.v_max, config.accel,
                                  config.initial_extra)
        self.watcher = CrossingWatcher(watch)
        self.state = FAHREN
        self.target: Optional[WatchedCrossing] = None
        self._conflict_free_since = -math.inf
        self._conflict = False
        self.last_timing_sample = math.nan

    # --- Helpers ----------------------------------------------------------

    def _crossing_s(self, crossing: WatchedCrossing, pose: Pose2D,
                    path: np.ndarray, step: float) -> Optional[float]:
        """
        Arc length (m) of a crossing on the path; None if not on it.

        A crossing ahead on the path is moved onto it (snap()).

        Behind base_link (the robot is on the crossing) the arc length is
        negative: the distance along the robot's heading.
        """
        local = to_local(pose, crossing.centre[None])[0]
        if local[0] < 0.0:
            if abs(local[1]) > self.config.on_path_tolerance:
                return None
            return float(local[0])
        distance = np.hypot(*(path - local).T)
        i = int(np.argmin(distance))
        if distance[i] > self.config.on_path_tolerance:
            return None
        if 0 < i < len(path) - 1:
            # Across the path only (along it the passes place the crossing).
            tangent = path[i + 1] - path[i - 1]
            tangent = tangent / max(float(np.hypot(*tangent)), 1e-9)
            foot = path[i] + float(np.dot(local - path[i], tangent)) * tangent
            ends = to_world(pose, np.array([path[i], path[i] + tangent]))
            crossing.snap(to_world(pose, foot[None])[0], ends[1] - ends[0])
        return i * step

    def _behind(self, crossing: WatchedCrossing, pose: Pose2D) -> bool:
        """Tell whether the robot's rear has left the zone (either way)."""
        x = float(to_local(pose, crossing.centre[None])[0, 0])
        return x < -(self.watch.half_width + self.config.robot_rear)

    def _notstopp(self, tracks: Sequence[TrackView], pose: Pose2D,
                  path: np.ndarray, step: float) -> Optional[str]:
        """Find a person predicted inside the short corridor ahead."""
        c = self.config
        n = int(math.ceil((c.robot_front + c.corridor_length) / step)) + 1
        corridor = path[:max(n, 2)]
        times = np.arange(0.0, c.corridor_horizon + 0.05, 0.1)
        for track in tracks:
            if not track.confirmed and track.hits < 2:
                continue
            position = to_local(pose, track.position[None])[0]
            if not track.confirmed or track.unknown:
                if track.confirmed and track.unknown:
                    walk = approach_positions(position, corridor, times,
                                              c.approach_speed_person)
                else:
                    walk = position[None]
            else:
                velocity = to_local(pose, (track.position
                                           + track.velocity)[None])[0] \
                    - position
                walk = position + np.outer(times, velocity)
            distance = np.hypot(walk[:, None, 0] - corridor[None, :, 0],
                                walk[:, None, 1] - corridor[None, :, 1])
            if float(distance.min()) < self.watch.half_width:
                return f'Notstopp: Person {track.track_id} vor dem Roboter'
        return None

    def _candidates(self, now: float, pose: Pose2D, path: np.ndarray,
                    tracks: Sequence[TrackView],
                    mod: MapOfDynamics) -> None:
        """Create / refresh crossings from live tracks and the map."""
        c = self.config
        step = float(np.hypot(*(path[1] - path[0])))
        path_odom = to_world(pose, path)
        tangents = path_tangents(path_odom)
        live = live_crossings(
            [(t.track_id, t.position, t.velocity) for t in tracks
             if t.confirmed and not t.unknown],
            path_odom, c.detect_distance + c.watch_distance,
            self.watch.half_width, c.crossing_angle,
            self.watch.min_pass_speed)
        # Persons crossing at the robot (in the zone already) or behind it
        # are the emergency stop's business, not a crossing ahead.
        first = int(math.ceil((c.robot_front + self.watch.half_width)
                              / step))
        for i, _ in live:
            if i >= first:
                self.watcher.ensure(path_odom[i], tangents[i], 'live', now)
        for crossing in mod.crossings(path_odom, step, now):
            if crossing.s > c.detect_distance + c.watch_distance:
                continue
            if now - crossing.last_pass > self.gap.inactive_time:
                continue  # nobody walks there right now
            i = crossing.index
            self.watcher.ensure(path_odom[i], tangents[i], 'map', now,
                                crossing.last_pass)

    # --- Main -------------------------------------------------------------

    def step(self, now: float, pose: Optional[Pose2D],
             path: Optional[np.ndarray], step: float,
             tracks: Sequence[TrackView], mod: MapOfDynamics,
             v_now: float, latency: float,
             detector_alive: bool) -> Output:
        """
        One control cycle.

        ``path``: robot frame, starting at base_link, spacing ``step`` m;
        ``tracks``: persons at the current time (odom frame); ``v_now``:
        robot speed (m/s); ``latency``: image-to-decision delay (s).
        """
        if pose is None or path is None or len(path) < 2:
            self._update_conflict(None, now)
            return self._finish(Output(0.0, self.state,
                                       'keine Odometrie / kein Weg'),
                                None, detector_alive)
        stretch, out_s = self._stretch_step(now, pose, path, step, tracks,
                                            mod, v_now, detector_alive)
        out_c = self._crossing_step(now, pose, path, step, tracks, mod,
                                    v_now, latency, detector_alive, stretch)
        if out_s is None:
            return out_c
        out_s = self._finish(out_s, self._conflict_reason, detector_alive)
        if self.on_stretch is not None or out_s.v_cap <= out_c.v_cap \
                or out_s.turn_around:
            # On the stretch only the emergency stop may stop the robot.
            return out_s
        return replace(out_c, stretch=out_s.stretch)

    def _crossing_step(self, now: float, pose: Pose2D, path: np.ndarray,
                       step: float, tracks: Sequence[TrackView],
                       mod: MapOfDynamics, v_now: float, latency: float,
                       detector_alive: bool,
                       stretch: Optional[Tuple[np.ndarray, np.ndarray]]
                       ) -> Output:
        """Crossings: speed limit and state (stretch: skip its crossings)."""
        c = self.config
        self._candidates(now, pose, path, tracks, mod)
        on_path: List[Tuple[float, WatchedCrossing]] = []
        for crossing in self.watcher.crossings:
            s = self._crossing_s(crossing, pose, path, step)
            if s is not None and not self._behind(crossing, pose):
                crossing.seen_on_path = now
                if not self._on_stretch(crossing, stretch):
                    on_path.append((s, crossing))
        self.watcher.forget(now, self.target)
        merged = self.watcher.merge()
        if self.target is not None and self.target in merged:
            self.target = merged[self.target]

        # Target: keep it while it is on the path; done once behind.
        if self.target is not None:
            if self._behind(self.target, pose):
                if self.state == UEBERQUEREN:
                    sample = self.timing.finish(now)
                    if sample is not None:
                        self.last_timing_sample = sample
                self.target.frozen = False
                self.state, self.target = FAHREN, None
            elif all(cr is not self.target for _, cr in on_path):
                self.timing.abort()
                self.target.frozen = False
                self.state, self.target = FAHREN, None
        if self.target is None:
            ahead = [(s, cr) for s, cr in on_path
                     if s - self.watch.half_width - c.robot_front
                     <= c.detect_distance]
            if ahead:
                self.target = min(ahead, key=lambda item: item[0])[1]
                self.state = ANFAHREN
        conflict = self._notstopp(tracks, pose, path, step)
        blocked = self._update_conflict(conflict, now)
        self._blocked, self._conflict_reason = blocked, conflict
        if self.target is None:
            return self._finish(Output(c.v_max, FAHREN, 'Weg frei'),
                                conflict, detector_alive)

        target = self.target
        s_c = next(s for s, cr in on_path if cr is target)
        hw = self.watch.half_width
        distance = s_c + hw + c.robot_rear       # base until rear is through
        hold_total = c.hold_distance + c.robot_front + hw + c.robot_rear
        decision = decide(target, now, tracks, mod, self.timing, distance,
                          v_now, latency, hold_total, hw,
                          self.watch.pass_reach, self.watch.gap_radius,
                          self.gap)
        front = c.robot_front
        in_zone = front > s_c - hw

        if self.state == UEBERQUEREN:
            return self._finish(Output(c.v_max, UEBERQUEREN, decision.reason
                                       if decision.go else 'fahre rüber',
                                       target, math.nan, s_c, decision),
                                conflict, detector_alive)

        if decision.go or in_zone:
            if not blocked and detector_alive:
                self.state = UEBERQUEREN
                target.frozen = True
                self.timing.start(now, distance, v_now)
                reason = decision.reason if decision.go else \
                    'schon im Übergang, fahre rüber'
                return self._finish(Output(c.v_max, UEBERQUEREN, reason,
                                           target, math.nan, s_c, decision),
                                    conflict, detector_alive)

        ready = decision.mode in READY_MODES
        stop_front = s_c - (c.hold_distance if ready else c.watch_distance)
        if not ready and front > stop_front + c.stop_tolerance:
            # Already closer than the watch point: wait at the hold point.
            stop_front = s_c - c.hold_distance
        gap = stop_front - front
        if gap <= c.stop_tolerance:
            v_cap, state = 0.0, BEOBACHTEN
        else:
            v_cap = min(c.approach_speed if gap <= c.slow_distance
                        else c.v_max,
                        math.sqrt(2.0 * c.accel * max(gap, 0.0)))
            state = ANFAHREN
        self.state = state
        return self._finish(Output(v_cap, state, decision.reason, target,
                                   stop_front, s_c, decision),
                            conflict, detector_alive)

    def _on_stretch(self, crossing: WatchedCrossing,
                    stretch: Optional[Tuple[np.ndarray, np.ndarray]]
                    ) -> bool:
        """Tell whether a crossing lies on the shared stretch (or its ends)."""
        if stretch is None:
            return False
        start, end = stretch
        axis = end - start
        length = float(np.hypot(*axis))
        offset = crossing.centre - start
        if length < 1e-6:
            return float(np.hypot(*offset)) <= self.watch.half_width + 0.3
        along = float(np.dot(offset, axis)) / length
        across = abs(float(np.cross(axis, offset))) / length
        margin = self.watch.half_width + 0.3
        return -margin <= along <= length + margin and across <= margin

    def _stretch_step(self, now: float, pose: Pose2D, path: np.ndarray,
                      step: float, tracks: Sequence[TrackView],
                      mod: MapOfDynamics, v_now: float,
                      detector_alive: bool
                      ) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray]],
                                 Optional[Output]]:
        """Shared stretch: (start, end) to skip crossings on, and output."""
        c, cfg = self.config, self.stretch
        hw = self.watch.half_width
        if self.on_stretch is not None:
            end = to_local(pose, self.on_stretch[1][None])[0]
            if end[0] < -(hw + c.robot_rear):
                self.on_stretch = None        # rear is off the stretch
            else:
                return self.on_stretch, Output(
                    c.v_max, UEBERQUEREN, 'Stück: fahre durch')
        path_odom = to_world(pose, path)
        extended = extend_path(path_odom, cfg.extend, step)
        stretches = [st for st in find_stretches(extended, step, mod, tracks,
                                                 now, hw, cfg)
                     if st.s0 - hw - c.robot_front
                     <= c.detect_distance + c.watch_distance]
        if not stretches:
            self._no_window_since = math.nan
            return None, None
        st = min(stretches, key=lambda item: item.s0)
        ends = (st.start, st.end)
        front = c.robot_front
        length = c.robot_front + c.robot_rear
        if not st.cells:
            # Only a person walking on the path right now, nothing learned:
            # neither drive through nor skip crossings, just wait for her.
            ends = None
        elif front > st.s0 - hw:
            # Already on it (seen late): never stop there, drive through.
            self.on_stretch = ends
            return ends, Output(c.v_max, UEBERQUEREN,
                                'Stück: schon darauf, fahre durch',
                                stretch=st)
        decision = decide_stretch(st, now, front, length, hw, v_now,
                                  self.timing, cfg)
        if decision.go and not self._conflict and detector_alive:
            self.on_stretch = ends
            self._no_window_since = math.nan
            return ends, Output(c.v_max, UEBERQUEREN, decision.reason,
                                decision=decision, stretch=st)
        distance = cfg.watch_distance if decision.mode == LERNEN \
            else c.hold_distance
        stop_front = st.s0 - hw - distance
        if front > stop_front + c.stop_tolerance:
            stop_front = min(st.s0 - hw - c.hold_distance, front)
        gap = stop_front - front
        if gap <= c.stop_tolerance:
            v_cap, state = 0.0, BEOBACHTEN
        else:
            v_cap = min(c.approach_speed if gap <= c.slow_distance
                        else c.v_max,
                        math.sqrt(2.0 * c.accel * max(gap, 0.0)))
            state = ANFAHREN
        turn = False
        if decision.mode == KEIN and state == BEOBACHTEN:
            if math.isnan(self._no_window_since):
                self._no_window_since = now
            if now - self._no_window_since >= cfg.turn_wait \
                    and now - self._turn_asked >= cfg.turn_again:
                self._turn_asked = now
                turn = True
        else:
            self._no_window_since = math.nan
        return ends, Output(v_cap, state, decision.reason + (
            ', drehe um' if turn else ''), None, stop_front, st.s0,
            decision, stretch=st, turn_around=turn)

    def _update_conflict(self, conflict: Optional[str], now: float) -> bool:
        """Emergency stop with release delay; True while it holds."""
        if conflict is not None:
            self._conflict = True
            self._conflict_free_since = math.inf
        elif self._conflict:
            if math.isinf(self._conflict_free_since):
                self._conflict_free_since = now
            if now - self._conflict_free_since >= self.config.release_delay:
                self._conflict = False
        return self._conflict

    def _finish(self, out: Output, conflict: Optional[str],
                detector_alive: bool) -> Output:
        """Apply the emergency stop and the detector watchdog."""
        if not detector_alive:
            if self.state == UEBERQUEREN:
                self.timing.abort()
            return replace(out, v_cap=0.0, reason='Detektor schweigt',
                           stopped_by='Detektor', turn_around=False)
        if self._conflict:
            if self.state == UEBERQUEREN:
                self.timing.abort()
            reason = conflict if conflict is not None else \
                'Notstopp: warte kurz'
            return replace(out, v_cap=0.0, reason=reason,
                           stopped_by='Notstopp')
        return out
