"""
Decide whether the gap is long enough to drive across a crossing.

The robot may start across if the person cannot be back in the crossing
zone before the robot is through:

    remaining = shortest learned gap after a pass in this direction
                - time since that pass - zone entry time of the person
    go if remaining >= T_cross + time_buffer

T_cross (RobotTiming): time from the start until the robot's rear has left
the zone: distance / v_max + acceleration ramp + a learned extra. Curves
count as longer distance (drive_effort: the lane follower slows down there).
The extra is measured on every crossing (odometry: start command until rear
past the zone) and covers the time from command to motion; until the first
crossing it is ``initial_extra``. Here the median of the recent extras
counts: one slow crossing elsewhere would otherwise close the window of a
crossing with a short gap for good, as only crossing it brings new
measurements. time_buffer covers the difference.
On a shared stretch (shared_stretch.py) the largest one counts.

Modes, per crossing, from the learned gaps (spielraum = slack):

    spielraum(d) = shortest gap after a pass in direction d
                   - zone exit + entry time - latency - T_cross from hold
                   - time_buffer

    LERNEN        no direction learned yet (fewer than min_returns gaps)
    VIEL ZEIT     every direction seen has spielraum >= spielraum_viel: wait
                  until the person is gone again (bestaetigung_viel s zone
                  free), then cross
    WENIG ZEIT    only some directions have spielraum >= 0: wait for a pass
                  in such a direction (towards the long pause) and start at
                  once
    KEIN FENSTER  all directions learned, none has spielraum >= 0
    UNGENUTZT     nobody passed for inactive_time s and nobody is near

The decision itself is the same in every mode (remaining >= need); the mode
only says whether to confirm and where to wait (watch or hold point). From
VIEL to WENIG the mode changes at once (more cautious), back only with
``hysterese`` s more slack.

Close to a corner of a walkway the camera may never see the walker pass the
whole line, so no gap is learned, although she is seen in the zone every
round. Then the times the zone stayed free between two visits decide: after
min_returns of them the robot starts if the shortest one leaves enough time.

Without anything learned the robot also starts if the person of the last
pass is in view, walking away, and so far away that it cannot be back in
time even if it turned round at once.
"""

from dataclasses import dataclass, field
import math
from statistics import median
from typing import Dict, List, Optional, Sequence

from dl_autonomous_driving.crossing_watch import WatchedCrossing
from dl_autonomous_driving.map_of_dynamics import MapOfDynamics
import numpy as np

LERNEN = 'LERNEN'
VIEL = 'VIEL ZEIT'
WENIG = 'WENIG ZEIT'
KEIN = 'KEIN FENSTER'
UNGENUTZT = 'UNGENUTZT'
# Modes in which the robot waits at the (near) hold point.
READY_MODES = (VIEL, WENIG, UNGENUTZT)
DIRECTION_NAMES = {1: 'nach links', -1: 'nach rechts'}
# A track measured within this time (s) is "in view now".
SEEN_NOW = 0.5
# Zone free for less (s): the same person, lost for a moment. Longer than
# LONGEST_FREE (s) is no rhythm (as watch.max_gap).
SHORTEST_FREE = 1.0
LONGEST_FREE = 30.0
# Path starting at more than this (rad) to the side: turn on the spot first;
# distance (m) at v_max that takes as long as turning by 1 rad (0.22 m/s,
# 0.8 rad/s).
TURN_ON_SPOT = math.radians(60.0)
TURN_EFFORT = 0.275
# Prediction step (s) for persons that may enter the zone.
PREDICTION_STEP = 0.1


def drive_effort(path: np.ndarray, step: float, slowdown: float
                 ) -> np.ndarray:
    """
    Return per path point the distance (m) that takes as long at v_max.

    The lane follower drives v_max / (1 + slowdown * |curvature|); its
    curvature is that of the path over its lookahead (0.8 m). If the path
    (robot frame) starts to the side or behind, the robot first turns on the
    spot.
    """
    s = np.arange(len(path)) * step
    if len(path) < 3:
        return s
    # Direction over 0.2 m (single points are noisy), turn over 0.8 m.
    k = max(int(round(0.1 / step)), 1)
    i = np.arange(len(path))
    chord = path[np.minimum(i + k, len(path) - 1)] - path[np.maximum(i - k, 0)]
    heading = np.unwrap(np.arctan2(chord[:, 1], chord[:, 0]))
    w = max(int(round(0.4 / step)), 1)
    a, b = np.maximum(i - w, 0), np.minimum(i + w, len(path) - 1)
    curvature = np.abs(heading[b] - heading[a]) / ((b - a) * step)
    slow = 1.0 + slowdown * curvature
    effort = np.concatenate([[0.0], np.cumsum(
        0.5 * (slow[1:] + slow[:-1]) * step)])
    turn = abs(math.atan2(path[2, 1], path[2, 0]))
    if turn > TURN_ON_SPOT:
        effort[1:] += turn * TURN_EFFORT
    return effort


def to_effort(effort: np.ndarray, step: float, s: float) -> float:
    """Arc length (m) -> effort (m); beyond the path ends straight."""
    end = (len(effort) - 1) * step
    return float(np.interp(s, np.arange(len(effort)) * step, effort)) \
        + max(s - end, 0.0) + min(s, 0.0)


def from_effort(effort: np.ndarray, step: float, value: float) -> float:
    """Inverse of to_effort()."""
    return float(np.interp(value, effort, np.arange(len(effort)) * step)) \
        + max(value - float(effort[-1]), 0.0) + min(value, 0.0)


@dataclass(frozen=True)
class GapConfig:
    """Tuning of the gap decision; values explained in person_stop.yaml."""

    time_buffer: float = 0.5
    min_returns: int = 2
    spielraum_viel: float = 3.0
    hysterese: float = 0.5
    bestaetigung_viel: float = 1.0
    modus: str = 'auto'
    inactive_time: float = 40.0
    near_radius: float = 4.0
    approach_speed: float = 1.35


@dataclass(frozen=True)
class TrackView:
    """A tracked person at the current time (odom frame)."""

    track_id: int
    position: np.ndarray
    velocity: np.ndarray
    confirmed: bool
    unknown: bool       # velocity not known yet (new track)
    hits: int
    last_seen: float


@dataclass(frozen=True)
class Decision:
    """Result of the gap check for one crossing."""

    go: bool
    mode: str
    reason: str
    remaining: float = math.nan
    need: float = math.nan
    spielraum: Dict[int, float] = field(default_factory=dict)


class RobotTiming:
    """Time the robot needs across a crossing, learned from its crossings."""

    def __init__(self, v_max: float, accel: float, initial_extra: float,
                 memory: int = 8) -> None:
        """Model: distance / v_max + ramp + extra (learned)."""
        self.v_max = v_max
        self.accel = accel
        self.initial_extra = initial_extra
        self.memory = memory
        self.samples: List[float] = []
        self._start: Optional[tuple] = None

    @property
    def extra(self) -> float:
        """Return the largest recent extra time (s); initial_extra before."""
        if not self.samples:
            return self.initial_extra
        return max(0.0, max(self.samples))

    @property
    def typical_extra(self) -> float:
        """Return the median recent extra time (s); initial_extra before."""
        if not self.samples:
            return self.initial_extra
        return max(0.0, median(self.samples))

    def model(self, distance: float, v_now: float) -> float:
        """Return the driving time without the extra: cruise + ramp."""
        v0 = min(max(v_now, 0.0), self.v_max)
        ramp = (self.v_max - v0) ** 2 / (2.0 * self.accel * self.v_max)
        return max(distance, 0.0) / self.v_max + ramp

    def time(self, distance: float, v_now: float) -> float:
        """Return how long (s) ``distance`` m take, starting at ``v_now``."""
        return self.model(distance, v_now) + self.extra

    def typical_time(self, distance: float, v_now: float) -> float:
        """Return time() with the median instead of the largest extra."""
        return self.model(distance, v_now) + self.typical_extra

    def start(self, now: float, distance: float, v_now: float) -> None:
        """Start timing a crossing (distance until the rear is through)."""
        self._start = (now, self.model(distance, v_now))

    def abort(self) -> None:
        """Drop the running measurement (the crossing was interrupted)."""
        self._start = None

    def finish(self, now: float) -> Optional[float]:
        """Finish the measurement (rear through); store and return the extra."""
        if self._start is None:
            return None
        started, model = self._start
        self._start = None
        sample = now - started - model
        self.samples = (self.samples + [sample])[-self.memory:]
        return sample

    @property
    def running(self) -> bool:
        """Tell whether a crossing is being timed."""
        return self._start is not None


def spielraum(crossing: WatchedCrossing, mod: MapOfDynamics, now: float,
              need_hold: float, latency: float, half_width: float,
              gap_radius: float, min_returns: int) -> Dict[int, float]:
    """Return the slack (s) per learned direction from the hold point."""
    zone = 2.0 * half_width / crossing.walk_speed()
    out = {}
    for direction in (1, -1):
        gaps = crossing.gaps(direction, mod, gap_radius, now)
        if len(gaps) >= min_returns:
            out[direction] = min(gaps) - zone - latency - need_hold
    return out


def classify(slack: Dict[int, float], seen: Sequence[int], previous: str,
             config: GapConfig) -> str:
    """Return the mode of a crossing from the slack per direction."""
    if not slack:
        return LERNEN
    all_learned = all(d in slack for d in seen)
    worst = min(slack.values())
    limit = config.spielraum_viel + (config.hysterese
                                     if previous != VIEL else 0.0)
    if all_learned and worst >= limit:
        return VIEL
    if max(slack.values()) >= 0.0:
        return WENIG
    return KEIN if all_learned else LERNEN


def decide(crossing: WatchedCrossing, now: float,
           tracks: Sequence[TrackView], mod: MapOfDynamics,
           timing: RobotTiming, distance: float, v_now: float,
           latency: float, hold_distance_total: float, half_width: float,
           pass_reach: float, gap_radius: float,
           config: GapConfig) -> Decision:
    """
    Decide whether the robot may start across ``crossing`` now.

    ``distance``: m the robot base must drive until its rear has left the
    zone; ``hold_distance_total``: the same from the hold point (both as
    effort, see drive_effort()).
    """
    need = timing.typical_time(distance, v_now) + config.time_buffer
    need_hold = timing.typical_time(hold_distance_total, 0.0) + config.time_buffer
    slack = spielraum(crossing, mod, now, need_hold, latency, half_width,
                      gap_radius, config.min_returns)
    seen = sorted(crossing.directions_seen | set(slack))
    mode = classify(slack, seen, crossing.mode, config)
    if config.modus == 'viel' and mode in (VIEL, WENIG):
        mode = VIEL
    elif config.modus == 'wenig' and mode in (VIEL, WENIG):
        mode = WENIG
    crossing.mode = mode

    def no(reason: str, **kwargs) -> Decision:
        return Decision(False, crossing.mode, reason, need=need,
                        spielraum=slack, **kwargs)

    # Somebody in the zone, or about to enter it before the robot is
    # through.
    occupied = None
    threat = None
    for track in tracks:
        a, b = crossing.local(track.position)
        if track.hits >= 2 and abs(b) < half_width and abs(a) < pass_reach:
            occupied = track
            break
        if not track.confirmed:
            continue
        if track.unknown:
            distance_to = float(np.hypot(*(track.position - crossing.centre)))
            if distance_to - half_width < config.approach_speed * need:
                threat = (track, 'neue Person, Richtung unbekannt')
            continue
        for t in np.arange(0.0, need + PREDICTION_STEP / 2.0,
                           PREDICTION_STEP):
            a_t, b_t = crossing.local(track.position + track.velocity * t)
            if abs(b_t) < half_width and abs(a_t) < pass_reach:
                threat = (track, f'Person {track.track_id} in {t:.1f} s im '
                                 'Übergang')
                break
    if occupied is not None:
        crossing.occupy(now, SHORTEST_FREE, LONGEST_FREE)
        return no(f'Person {occupied.track_id} im Übergang')
    if math.isnan(crossing.zone_clear_since):
        crossing.zone_clear_since = now
    if threat is not None:
        return no(threat[1])

    # Nobody uses the crossing any more.
    last = crossing.last_activity
    nobody_near = all(float(np.hypot(*(t.position - crossing.centre)))
                      > config.near_radius for t in tracks)
    if now - last >= config.inactive_time and nobody_near:
        crossing.mode = UNGENUTZT
        return Decision(True, UNGENUTZT,
                        f'seit {now - last:.0f} s kein Durchgang',
                        need=need, spielraum=slack)

    # Free times of the zone (no gap learned, see module doc).
    free_left = min(crossing.free_times) - (now - crossing.zone_clear_since) \
        if len(crossing.free_times) >= config.min_returns else -math.inf
    by_free_time = Decision(True, crossing.mode, 'Übergang noch '
                            f'{free_left:.1f} s frei >= {need:.1f} s',
                            remaining=free_left, need=need, spielraum=slack)

    lp = crossing.last_pass
    if lp is None:
        if free_left >= need:
            return by_free_time
        return no('warte auf den ersten Durchgang')

    # Person of the last pass in view and far enough away (no learning
    # needed): even turning round at once it cannot be back in time.
    leaver = next((t for t in tracks if t.track_id == lp.track_id),
                  None)
    if leaver is not None and now - leaver.last_seen <= SEEN_NOW:
        # Distance to the zone (|a| <= pass_reach, |b| <= half_width) along
        # her own way, also when she walks off diagonally. A person on the
        # robot's path itself (|b| < half_width) is not a leaver: she walks
        # along the path (shared_stretch.py).
        a, b = crossing.local(leaver.position)
        walking_away = abs(b) >= half_width and float(np.dot(
            leaver.velocity, leaver.position - crossing.centre)) > 0.0
        speed = max(float(np.hypot(*leaver.velocity)), 1.0)
        back = float(np.hypot(max(abs(a) - pass_reach, 0.0),
                              abs(b) - half_width)) / speed
        others = [t for t in tracks if t.track_id != lp.track_id and float(
            np.hypot(*(t.position - crossing.centre))) <= config.near_radius]
        if walking_away and not others and back >= need:
            return Decision(True, crossing.mode,
                            f'Person {leaver.track_id} {abs(b):.1f} m weg',
                            remaining=back, need=need, spielraum=slack)

    gaps = crossing.gaps(lp.direction, mod, gap_radius, now)
    name = DIRECTION_NAMES[lp.direction]
    if len(gaps) < config.min_returns:
        if free_left >= need:
            return by_free_time
        return no(f'lerne: {len(gaps)}/{config.min_returns} Lücken '
                  f'{name}')
    entry = half_width / crossing.walk_speed()
    remaining = min(gaps) - (now - lp.time) - entry
    if remaining < need:
        return no(f'Lücke {name} zu kurz: {remaining:.1f} s < '
                  f'{need:.1f} s', remaining=remaining)
    if crossing.mode == VIEL:
        free = now - crossing.zone_clear_since
        if free < config.bestaetigung_viel:
            return no(f'bestätige: Übergang {free:.1f} s frei',
                      remaining=remaining)
    return Decision(True, crossing.mode,
                    f'Lücke {name}: {remaining:.1f} s >= {need:.1f} s',
                    remaining=remaining, need=need, spielraum=slack)
