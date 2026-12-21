"""
Collects the numbers of one run from the true robot pose.

Feed RunMetrics.update() with every pose; RunMetrics.summary() returns the
numbers of the run so far. No ROS in here.
"""

from collections import deque
import math

import numpy as np

# Burger seen from above, relative to its pose (m): the collision box in
# length, the wheels in width.
ROBOT_FRONT, ROBOT_REAR, ROBOT_HALF_WIDTH = 0.038, 0.102, 0.089

START_DISTANCE = 0.03      # the run starts once the robot moved this far (m)
SPEED_WINDOW = 0.25        # the speed is averaged over this time (s)
STANDING_SPEED = 0.02      # below this speed (m/s) the robot stands
JUMP_DISTANCE = 0.3        # farther in one step (m): moved by hand
CONTACT_RELEASE = 0.05     # a contact ends this far (m) away from it
# Offset from the lane centre: only while driving along a lane (all lanes are
# parallel to x or y; heading within MAX_LANE_ANGLE of that) between two lines
# at most MAX_LANE_WIDTH apart, i.e. not in curves and junctions.
MIN_OFFSET_SPEED = 0.05
MAX_LANE_ANGLE = math.radians(10.0)
MAX_LANE_WIDTH = 2.2

DRIVE, WATCH, CROSS = 'FAHREN', 'BEOBACHTEN', 'ÜBERQUEREN'
EMERGENCY = 'Notstopp'


def _outline(step=0.01):
    """Points on the robot's outline in the robot frame."""
    xs = np.arange(-ROBOT_REAR, ROBOT_FRONT + step, step)
    ys = np.arange(-ROBOT_HALF_WIDTH, ROBOT_HALF_WIDTH + step, step)
    return np.vstack([
        *[np.column_stack([xs, np.full_like(xs, y)])
          for y in (-ROBOT_HALF_WIDTH, ROBOT_HALF_WIDTH)],
        *[np.column_stack([np.full_like(ys, x), ys])
          for x in (-ROBOT_REAR, ROBOT_FRONT)]])


def _rounded(value, digits=3):
    return None if value is None or not math.isfinite(value) \
        else round(float(value), digits)


class Course:
    """The lanes to drive, sampled every 0.1 m."""

    def __init__(self, sections, reach):
        """Sample the sections (name -> [start, end], m)."""
        self._reach = reach
        self._points, self._driven = {}, {}
        for name, (start, end) in sections.items():
            start, end = np.array(start, float), np.array(end, float)
            count = int(np.linalg.norm(end - start) / 0.1) + 1
            self._points[name] = np.linspace(start, end, count)
            self._driven[name] = np.zeros(count, bool)

    def visit(self, position):
        """Mark everything within reach of the position as driven."""
        for name, points in self._points.items():
            self._driven[name] |= np.linalg.norm(
                points - position, axis=1) <= self._reach

    def coverage(self):
        """Return the driven share of the whole course."""
        return float(np.concatenate(list(self._driven.values())).mean())

    def section_coverage(self):
        """Return the driven share of every section."""
        return {name: round(float(driven.mean()), 3)
                for name, driven in self._driven.items()}


class RunMetrics:
    """Numbers and events of one run."""

    def __init__(self, walkers, line_map, config):
        """Prepare a run (config: config/evaluation.yaml)."""
        self._walkers, self._lines = walkers, line_map
        self._criteria = config['criteria']
        self._person_radius = config['person_radius']
        self._encounter_distance = config['encounter_distance']
        self._course = Course(config['course']['sections'],
                              config['course']['reach'])
        self._outline = _outline()

        self.start_time = None
        self.time = None
        self.events = []
        self.encounters, self.crossings = [], []
        self._history = deque()
        self._first = None
        self._pose = None
        self._distance = self._line_distance = 0.0
        self._standing_time = self._standing_since = 0.0
        self._longest_standstill = 0.0
        self._min_gap = {w.name: math.inf for w in walkers}
        self._min_clearance = math.inf
        self._offsets = []
        self._touching_line = False
        self._touching_person = {w.name: False for w in walkers}
        self._open_encounters = {}
        self._crossing = None
        self._waited = 0.0
        self._state, self._emergency = '', False
        self._completed_at = None

    @property
    def started(self):
        """Whether the robot has moved."""
        return self.start_time is not None

    @property
    def completed(self):
        """Whether enough of the course has been driven."""
        return self._completed_at is not None

    @property
    def elapsed(self):
        """Simulation time (s) since the start of the run."""
        return self.time - self.start_time if self.started else 0.0

    def _count(self, kind):
        return sum(event['event'] == kind for event in self.events)

    def _event(self, kind, detail=''):
        x, y, _ = self._pose
        self.events.append({'time_s': round(self.elapsed, 2), 'event': kind,
                            'x': round(x, 3), 'y': round(y, 3),
                            'detail': detail})

    def _motion(self, time, x, y, yaw):
        """Return speed (m/s) and turn rate (rad/s) over the last moments."""
        self._history.append((time, x, y, yaw))
        while time - self._history[0][0] > SPEED_WINDOW:
            self._history.popleft()
        t0, x0, y0, yaw0 = self._history[0]
        if time <= t0:
            return 0.0, 0.0
        turn = math.remainder(yaw - yaw0, math.tau)
        return (math.hypot(x - x0, y - y0) / (time - t0), turn / (time - t0))

    def update(self, time, x, y, yaw, state='', reason=''):
        """
        Process the true pose at a simulation time.

        state and reason come from /person_stop/state. Returns a row for
        trace.csv, or None before the start and for repeated time stamps.
        """
        if self.time is not None and time <= self.time:
            return None
        if self._first is None:
            self._first = (x, y)
        dt = time - self.time if self.time is not None else 0.0
        self.time = time
        speed, turn = self._motion(time, x, y, yaw)
        if not self.started:
            if math.dist((x, y), self._first) < START_DISTANCE:
                return None
            self.start_time = time
            self._standing_since = time
            self._pose = (x, y, yaw)
            self._event('start')

        step = math.dist((x, y), self._pose[:2])
        self._pose = (x, y, yaw)
        if step > JUMP_DISTANCE:
            self._event('moved_by_hand', f'{step:.2f} m')
        else:
            self._distance += step

        standing = speed < STANDING_SPEED
        if standing:
            self._standing_time += dt
        # Turning on the spot is no standstill.
        if not standing or abs(turn) > 0.05:
            self._standing_since = time
        self._longest_standstill = max(self._longest_standstill,
                                       time - self._standing_since)

        gaps = self._update_persons(time, x, y, yaw, speed, state)
        self._update_crossing(dt, state, reason, standing, min(gaps.values()))
        clearance, offset = self._update_lane(step, x, y, yaw, speed)
        self._course.visit(np.array([x, y]))
        if not self.completed and \
                self._course.coverage() >= self._criteria['min_coverage']:
            self._completed_at = self.elapsed
            self._event('course_completed')
        return {'time_s': round(self.elapsed, 3), 'x': _rounded(x),
                'y': _rounded(y), 'yaw': _rounded(yaw),
                'speed': _rounded(speed), 'state': state, 'reason': reason,
                **{f'gap_{name}': _rounded(gap)
                   for name, gap in gaps.items()},
                'line_clearance': _rounded(clearance),
                'lane_offset': _rounded(offset)}

    def _update_persons(self, time, x, y, yaw, speed, state):
        """Track gaps, contacts and encounters; return the gap per walker."""
        cos, sin = math.cos(yaw), math.sin(yaw)
        gaps = {}
        for walker in self._walkers:
            name = walker.name
            dx, dy = walker.position(time) - np.array([x, y])
            ahead, left = cos * dx + sin * dy, cos * dy - sin * dx
            outside = (max(ahead - ROBOT_FRONT, -ROBOT_REAR - ahead, 0.0),
                       max(abs(left) - ROBOT_HALF_WIDTH, 0.0))
            gap = max(math.hypot(*outside) - self._person_radius, 0.0)
            gaps[name] = gap
            self._min_gap[name] = min(self._min_gap[name], gap)
            if gap <= 0.0 and not self._touching_person[name]:
                self._touching_person[name] = True
                moving = speed >= STANDING_SPEED
                self._event('collision_moving' if moving
                            else 'collision_standing',
                            f'{name}, robot {speed:.2f} m/s, {state}')
            elif gap > CONTACT_RELEASE:
                self._touching_person[name] = False
            self._update_encounter(name, gap, speed, state)
        return gaps

    def _update_encounter(self, name, gap, speed, state):
        if gap >= self._encounter_distance:
            self._open_encounters.pop(name, None)
            return
        encounter = self._open_encounters.get(name)
        if encounter is None:
            encounter = {'time_s': round(self.elapsed, 2), 'walker': name,
                         'min_gap_m': math.inf}
            self._open_encounters[name] = encounter
            self.encounters.append(encounter)
        if gap < encounter['min_gap_m']:
            encounter.update(min_gap_m=round(gap, 3),
                             robot_speed_at_min=round(speed, 3),
                             state_at_min=state)

    def _update_crossing(self, dt, state, reason, standing, gap):
        """Follow person_stop's state: waiting, crossing, emergency stops."""
        emergency = reason.startswith(EMERGENCY)
        if emergency and not self._emergency:
            self._event('emergency_stop', reason)
        self._emergency = emergency
        if state != self._state:
            if self._crossing is not None:
                self._crossing['duration_s'] = round(
                    self.elapsed - self._crossing['time_s'], 2)
                self._crossing = None
            if state == CROSS:
                self._crossing = {'time_s': round(self.elapsed, 2),
                                  'waited_s': round(self._waited, 2),
                                  'reason': reason, 'duration_s': None,
                                  'min_gap_m': math.inf,
                                  'emergency_stop': False}
                self.crossings.append(self._crossing)
            if state in (CROSS, DRIVE):
                self._waited = 0.0
            self._state = state
        if state == WATCH and standing:
            self._waited += dt
        if self._crossing is not None:
            self._crossing['min_gap_m'] = min(self._crossing['min_gap_m'],
                                              round(gap, 3))
            self._crossing['emergency_stop'] |= emergency

    def _update_lane(self, step, x, y, yaw, speed):
        """Return the clearance to the lines and the offset from the centre."""
        cos, sin = math.cos(yaw), math.sin(yaw)
        outline = self._outline @ np.array([[cos, sin], [-sin, cos]]) \
            + np.array([x, y])
        clearance = self._lines.clearance(outline)
        self._min_clearance = min(self._min_clearance, clearance)
        if clearance <= 0.0:
            self._line_distance += step
            if not self._touching_line:
                self._touching_line = True
                self._event('line_touched')
        elif clearance > CONTACT_RELEASE:
            self._touching_line = False

        lane_angle = math.remainder(yaw, math.pi / 2)
        if speed < MIN_OFFSET_SPEED or abs(lane_angle) > MAX_LANE_ANGLE:
            return clearance, None
        left, right = (
            self._lines.side_distance(x, y, yaw + side * math.pi / 2,
                                      MAX_LANE_WIDTH) for side in (1, -1))
        if left is None or right is None or left + right > MAX_LANE_WIDTH:
            return clearance, None
        offset = (right - left) / 2.0       # positive: left of the centre
        self._offsets.append(offset)
        return clearance, offset

    def summary(self, end_reason):
        """Return the numbers of the run; failed: criteria not met."""
        contacts = self._count('collision_moving') \
            + self._count('collision_standing')
        checks = {
            'never_started': not self.started,
            'ended_early': end_reason not in ('completed', 'time_limit'),
            'course_not_completed': not self.completed,
            'person_touched': contacts > 0,
            'line_touched': self._count('line_touched') > 0,
            'stood_too_long':
                self._longest_standstill > self._criteria['max_standstill'],
            'moved_by_hand': self._count('moved_by_hand') > 0,
        }
        failed = [name for name, is_failed in checks.items() if is_failed]
        offsets = np.abs(self._offsets)
        waits = [c['waited_s'] for c in self.crossings]
        moving_time = self.elapsed - self._standing_time
        return {
            'success': not failed,
            'failed': failed,
            'end_reason': end_reason,
            'duration_s': _rounded(self.elapsed, 1),
            'completion_time_s': _rounded(self._completed_at, 1),
            'course_coverage': _rounded(self._course.coverage()),
            'section_coverage': self._course.section_coverage(),
            'distance_m': _rounded(self._distance, 2),
            'mean_speed_moving': _rounded(self._distance / moving_time)
            if moving_time > 0.0 else None,
            'standing_time_s': _rounded(self._standing_time, 1),
            'longest_standstill_s': _rounded(self._longest_standstill, 1),
            'min_person_gap_m': _rounded(min(self._min_gap.values())),
            'collisions_robot_moving': self._count('collision_moving'),
            'collisions_robot_standing': self._count('collision_standing'),
            'encounters': len(self.encounters),
            'crossings': len(self.crossings),
            'mean_wait_s': _rounded(np.mean(waits), 1) if waits else None,
            'max_wait_s': _rounded(max(waits), 1) if waits else None,
            'emergency_stops': self._count('emergency_stop'),
            'line_touches': self._count('line_touched'),
            'distance_on_line_m': _rounded(self._line_distance, 2),
            'min_line_clearance_m': _rounded(self._min_clearance),
            'lane_offset_rms_m': _rounded(math.sqrt(np.mean(offsets ** 2)))
            if offsets.size else None,
            'lane_offset_max_m': _rounded(offsets.max())
            if offsets.size else None,
        }
