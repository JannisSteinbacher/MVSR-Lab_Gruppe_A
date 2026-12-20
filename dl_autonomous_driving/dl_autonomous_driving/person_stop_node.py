"""
ROS 2 node: plan the robot's speed so that it passes persons safely.

Sits between the lane follower and the robot. The lane follower's command
from ``cmd_in_topic`` gives the path to drive; this node sends its own,
planned command to ``cmd_out_topic`` (at 20 Hz).

Pipeline (see person_tracker.py, st_planner.py):
    detections (camera frame) --odometry at image stamp--> floor positions in
    the odom frame --Kalman tracker--> tracks with velocity, kept for a while
    after leaving the image --prediction over the horizon--> blocked cells
    in space and time along the path --speed planning--> command

Speed planning in space and time (st_planner.py) runs along the lane
follower's path (/lane/path; falls back to the arc of the current command if
the path is older than ``path_timeout``). The robot drives the fastest speed
profile that passes every predicted person (before or after it, with a time
buffer), slows down early instead of stopping hard, and ramps up with the
acceleration limit. The angular speed is scaled with the linear one, so the
path stays the same.

Hard stop, independent of the planner: a person predicted inside the short
corridor (section ``corridor``, corridor.py) along the path stops the robot
at once; it drives on after ``release_delay`` s without conflict.

With ``mod.enabled`` a map of dynamics (map_of_dynamics.py) learns where
persons walk; learned crossing points of the path that the camera cannot see
are blocked from the expected next pass on, the robot slows down before
them, and new tracks start with the typical velocity of their cell. The map
also learns how long persons stay away from a crossing (return time per
direction) and where and how long they pause; the crossing is blocked from
the person's expected return on, so the robot crosses while the person is
away. A person out of view who walks away from such a crossing gets no
turn-around hypothesis (planner and hard stop): the map says when it is back.
It is predicted with the walker's learned speed, not with the tracker's
estimate from the few images in which it crossed the view.

Learned crossings close ahead are fixed in place (CrossingMemory), so the
hold point does not move with the map's cells. The robot starts across a
learned crossing only if it is across ``mod.free_margin`` s (plus the
planner's time buffer) before the person's expected return; once it has
started, it keeps going (the decision is "committed") unless it is held for
COMMIT_HOLD s, e.g. by a person the camera sees.

Special case at the stairs (stairs_crossing.py): hold in front of the point
where the walker crosses the lane until the person_at_stairs node reports
that the person is at the stairs. Without that node the robot behaves as
without the special case.

Subscribes:
    /person_detector/detections   (vision_msgs/Detection2DArray)
    /camera/camera_info           (sensor_msgs/CameraInfo)  field of view
    odom_topic                    (nav_msgs/Odometry)               [/odom]
    cmd_in_topic                  (geometry_msgs/TwistStamped)  [/cmd_vel_lane]
    /person_detector/debug_image  (sensor_msgs/Image)
    /person_at_stairs/at_stairs        (std_msgs/Bool)
    /person_at_stairs/stairs_visible   (std_msgs/Bool)
    path_topic                    (nav_msgs/Path)        [/lane/path]

Publishes:
    cmd_out_topic      (geometry_msgs/TwistStamped)  [/cmd_vel]
    ~/stop             (std_msgs/Bool)               true = robot is stopped
    ~/status_image     (sensor_msgs/Image)
        Detector debug image with a red STOP or green DRIVE label and a
        bird's-eye view of corridor and tracks.
    ~/st_graph         (sensor_msgs/Image)       space-time diagram
    ~/map_of_dynamics  (nav_msgs/OccupancyGrid)  learned passes per cell
    ~/map_of_dynamics_arrows (visualization_msgs/MarkerArray)
        dominant walking direction per cell (namespace "walking direction"),
        learned pause spots with their durations (namespace "pauses")
"""

import dataclasses
import math
import os
import time
from typing import Dict, List, Optional, Set, Tuple

from cv_bridge import CvBridge
from dl_autonomous_driving.camera_model import CameraModel
from dl_autonomous_driving.corridor import (centre_line, check_tracks,
                                            CorridorConfig, TrackView,
                                            walk_away_state)
from dl_autonomous_driving.map_of_dynamics import (Crossing,
                                                   CrossingMemory,
                                                   leaving_crossing,
                                                   MapOfDynamics, MAX_REACH,
                                                   MIN_WALK_SPEED, MoDConfig,
                                                   TURN_SHARE)
from dl_autonomous_driving.odometry import (OdometryBuffer, Pose2D,
                                            yaw_from_quaternion)
from dl_autonomous_driving.person_tracker import (approach_positions,
                                                  PersonTracker,
                                                  TrackerConfig)
from dl_autonomous_driving.st_planner import (APPROACH, blocked_cells, CV,
                                              LEARNED, Occupancy, Plan,
                                              PlannerConfig, resample_path,
                                              SpeedPlanner, TURN)
from dl_autonomous_driving.stairs_crossing import (OFF, StairsConfig,
                                                   StairsCrossing)
from dl_autonomous_driving.stop_logic import PersonStopLogic
from dl_autonomous_driving.visualization import (draw_birdseye,
                                                 draw_st_graph, draw_status)
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool
from vision_msgs.msg import Detection2DArray
from visualization_msgs.msg import Marker, MarkerArray

CONTROL_PERIOD_S = 0.05
# Gaps between detection messages longer than this are logged.
GAP_WARN_S = 0.5
# Odometry history for looking up the pose at (delayed) image time stamps.
ODOM_BUFFER_S = 2.0
# Lane commands older than this no longer describe the intended path.
CMD_TIMEOUT_S = 0.5
# Below this lane speed (m/s) the robot turns on the spot: no scaling of the
# angular speed with the planned linear speed.
MIN_LANE_SPEED = 0.02
# Debug images / map display: at most this often (s).
ST_GRAPH_PERIOD_S = 0.2
MOD_DISPLAY_PERIOD_S = 2.0
# Learned crossings: no slow-down within this distance (m) of the crossing
# zone.
APPROACH_ZONE = 0.3
# Learned crossings: the robot counts as on the crossing (block dropped, it
# drives off) only this far (m) inside the crossing zone. The crossing point
# comes from the 0.25 m cells of the map and moves by up to ~0.1 m from cycle
# to cycle; the robot waits stop_gap (0.05 m) before the zone, so without
# this a small move made it drop the block and drive towards the returning
# person.
ON_CROSSING = 0.15
# A person out of view counts as walking away from a learned crossing whose
# return time is known if it is at most this far (m) beside the walker's line
# through the crossing: half width 0.45 m + largest margin 0.3 m, as for the
# blocked cells.
LINE_TOLERANCE = 0.75
# Learned crossings: a decision to drive across is dropped once the robot
# has been held this long (s), e.g. by a person the camera sees.
COMMIT_HOLD = 0.5


def stamp_to_seconds(stamp) -> float:
    """Convert a builtin_interfaces/Time message to seconds."""
    return Time.from_msg(stamp).nanoseconds * 1e-9


class PersonStopNode(Node):
    """Gates the lane follower's velocity commands on predicted conflicts."""

    def __init__(self) -> None:
        """Declare parameters and set up ROS interfaces."""
        super().__init__('person_stop')
        self.declare_parameter('release_delay', 0.5)
        self.declare_parameter('detection_timeout', 3.0)
        self.declare_parameter('cmd_in_topic', '/cmd_vel_lane')
        self.declare_parameter('cmd_out_topic', '/cmd_vel')
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('path_topic', '/lane/path')
        self.declare_parameter('path_timeout', 0.5)
        self.declare_parameter('mod.enabled', True)
        self.declare_parameter('mod.file',
                               '~/.ros/dl_autonomous_driving/'
                               'map_of_dynamics.json')
        self.declare_parameter('mod.save_period', 60.0)
        self.declare_parameter('mod.load_on_start', False)
        param = lambda name: self.get_parameter(name).value  # noqa: E731

        self._tracker = PersonTracker(self._declare_config(TrackerConfig,
                                                           'tracker'))
        self._corridor = self._declare_config(CorridorConfig, 'corridor')
        self._planner = SpeedPlanner(self._declare_config(PlannerConfig,
                                                          'st'))
        self._path_timeout = param('path_timeout')
        self._mod: Optional[MapOfDynamics] = None
        self._memory: Optional[CrossingMemory] = None
        if param('mod.enabled'):
            self._mod = MapOfDynamics(self._declare_config(MoDConfig, 'mod'))
            self._memory = CrossingMemory(self._mod.config.slow_distance)
        self._mod_file = os.path.expanduser(param('mod.file'))
        self._mod_save_period = param('mod.save_period')
        self._mod_load = param('mod.load_on_start')
        self._mod_loaded = False
        self._mod_saved = math.nan
        self._mod_shown = -math.inf
        self._lane_path: Optional[np.ndarray] = None
        self._lane_path_time = -math.inf
        self._plan: Optional[Plan] = None
        self._learned_cells: Optional[np.ndarray] = None
        self._crossings: List[Crossing] = []
        # Learned crossings whose return the map predicts: (point, direction
        # of the last pass, walker's speed), odom frame; and the tracks out of
        # view walking away from them, with the velocity to predict them with
        # (no turn-around hypothesis for these).
        self._covered: List[Tuple[np.ndarray, np.ndarray, float]] = []
        self._leaving: Dict[int, np.ndarray] = {}
        self._no_turn: Set[int] = set()
        # Since when the robot is held (None: driving), for COMMIT_HOLD.
        self._held_since: Optional[float] = None
        self._pause_note = ''
        # Diagnosis: what each learned crossing ahead does this cycle, as
        # (state, source, text); logged when states or sources change. And
        # what keeps the planner from stopping, logged when it changes.
        self._decisions: List[Tuple[str, str, str]] = []
        self._decision_key: Tuple[Tuple[str, str], ...] = ()
        self._blocker_key: Tuple[str, ...] = ()
        self._v_out = 0.0
        self._graph_shown = -math.inf
        self.last_tick = math.nan
        self._camera: Optional[CameraModel] = None
        # The field of view comes from camera_info, not from a parameter.
        self._camera_defaults = self._declare_config(
            CameraModel, 'camera', exclude=('tan_half_fov',))
        self._logic = PersonStopLogic(param('release_delay'),
                                      param('detection_timeout'))
        self._stairs = StairsCrossing(self._declare_config(StairsConfig,
                                                           'stairs'))
        self._odometry = OdometryBuffer(ODOM_BUFFER_S)
        self._lane_cmd: Optional[TwistStamped] = None
        self._lane_cmd_time = -math.inf
        self._views: List[TrackView] = []
        self._path = centre_line(0.0, 0.0, self._corridor.length)

        self._stopped = True
        self._reason = 'starting'
        self._bridge = CvBridge()
        self._last_wall = math.nan
        self._last_sim = math.nan

        self._cmd_pub = self.create_publisher(
            TwistStamped, param('cmd_out_topic'), 10)
        self._stop_pub = self.create_publisher(Bool, '~/stop', 10)
        self._status_pub = self.create_publisher(Image, '~/status_image', 1)
        self._graph_pub = self.create_publisher(Image, '~/st_graph', 1)
        self._mod_pub = self.create_publisher(OccupancyGrid,
                                              '~/map_of_dynamics', 1)
        self._arrow_pub = self.create_publisher(
            MarkerArray, '~/map_of_dynamics_arrows', 1)

        sensor_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                                history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(Detection2DArray,
                                 '/person_detector/detections',
                                 self._on_detections, 10)
        self.create_subscription(CameraInfo, '/camera/camera_info',
                                 self._on_camera_info, sensor_qos)
        self.create_subscription(Odometry, param('odom_topic'),
                                 self._on_odom, 50)
        self.create_subscription(TwistStamped, param('cmd_in_topic'),
                                 self._on_cmd, 10)
        self.create_subscription(Image, '/person_detector/debug_image',
                                 self._on_debug_image, 1)
        self.create_subscription(
            Bool, '/person_at_stairs/at_stairs',
            lambda msg: self._stairs.person_at_stairs(msg.data),
            10)
        self.create_subscription(Bool, '/person_at_stairs/stairs_visible',
                                 self._on_stairs_visible, 10)
        self.create_subscription(Path, param('path_topic'),
                                 self._on_lane_path, 10)
        self.create_timer(CONTROL_PERIOD_S, self._on_timer)
        self.get_logger().info(
            f'map of dynamics '
            f'{"on" if self._mod is not None else "off"}')

    def _declare_config(self, config_class, prefix: str, exclude=()):
        """Declare one parameter per dataclass field, e.g. tracker.gate."""
        values = {}
        for field in dataclasses.fields(config_class):
            if field.name in exclude:
                continue
            name = f'{prefix}.{field.name}'
            self.declare_parameter(name, field.default)
            values[field.name] = self.get_parameter(name).value
        return config_class(**values)

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    # --- Inputs ---------------------------------------------------------

    def _on_camera_info(self, msg: CameraInfo) -> None:
        # The intrinsics are constant, so the first message is sufficient.
        if self._camera is not None:
            return
        fx, cx = msg.k[0], msg.k[2]
        self._camera = dataclasses.replace(self._camera_defaults,
                                           tan_half_fov=cx / fx)

    def _on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        self._odometry.add(stamp_to_seconds(msg.header.stamp), Pose2D(
            msg.pose.pose.position.x, msg.pose.pose.position.y,
            yaw_from_quaternion(q.x, q.y, q.z, q.w)))

    def _on_cmd(self, msg: TwistStamped) -> None:
        self._lane_cmd = msg
        # The planned command is sent in the timer.
        self._lane_cmd_time = self._now()

    def _on_lane_path(self, msg: Path) -> None:
        self._lane_path = np.array([[p.pose.position.x, p.pose.position.y]
                                    for p in msg.poses]).reshape(-1, 2)
        self._lane_path_time = self._now()

    def _on_detections(self, msg: Detection2DArray) -> None:
        self._log_gap()
        self._logic.detections_received(self._now())
        stamp = stamp_to_seconds(msg.header.stamp)
        pose = self._odometry.at(stamp)
        if pose is None or self._camera is None:
            return
        camera = self._camera
        measurements = []
        for detection in msg.detections:
            if not detection.results:
                continue
            p = detection.results[0].pose.pose.position
            # NaN: feet not on the visible floor (far away) or no intrinsics.
            if math.isfinite(p.x) and math.isfinite(p.z):
                measurements.append(camera.measurement(p.x, p.z, pose))
        mod = self._mod
        if mod is not None:
            self._tracker.velocity_prior = \
                lambda position: mod.prior(position, stamp)
        self._tracker.update(stamp, measurements,
                             lambda position: camera.is_visible(position,
                                                                pose))
        if mod is not None:
            # Learn only from measured positions of trusted tracks.
            pauses = mod.observe(
                [(t.id, t.state[:2].copy(), t.state[2:].copy())
                 for t in self._tracker.tracks
                 if t.visible and t.last_seen == t.stamp
                 and self._tracker.is_confirmed(t)], stamp)
            for position, duration in pauses:
                self.get_logger().info(
                    f'map of dynamics: pause of {duration:.1f} s at '
                    f'({position[0]:.2f}, {position[1]:.2f}) (odom)')
        self._stairs.observe(
            [(t.id, t.state[:2]) for t in self._tracker.tracks
             if t.visible and self._tracker.is_confirmed(t)],
            pose, self._now())

    def _on_stairs_visible(self, msg: Bool) -> None:
        if msg.data:
            self._stairs.stairs_visible(self._now())

    def _log_gap(self) -> None:
        """Warn about long pauses in the detector output (wall + sim time)."""
        wall, sim = time.monotonic(), self._now()
        wall_gap, sim_gap = wall - self._last_wall, sim - self._last_sim
        if wall_gap > GAP_WARN_S or sim_gap > GAP_WARN_S:
            self.get_logger().warn(
                f'No detections for {wall_gap:.2f} s wall / {sim_gap:.2f} s '
                'sim time')
        self._last_wall, self._last_sim = wall, sim

    # --- Decision -------------------------------------------------------

    def _on_timer(self) -> None:
        now = self._now()
        self.last_tick = now
        self._step_mod_storage(now)
        hold = self._step_stairs(now)
        path = self._planning_path(now)
        # Learned crossings first: they decide which persons out of view need
        # no turn-around hypothesis (hard stop and planner).
        pose = self._odometry.latest()
        learned, cap = [], math.inf
        self._crossings, self._learned_cells, self._covered = [], None, []
        self._pause_note = ''
        self._decisions = []
        if path is not None and pose is not None:
            learned, cap = self._learned(pose, now, path,
                                         self._lane_command(now)[0])
        self._log_decisions()
        self._leaving = {}
        for track in self._tracker.tracks:
            velocity = self._walk_away_velocity(track, now)
            if velocity is not None:
                self._leaving[track.id] = velocity
        self._no_turn = set(self._leaving)
        # Hard stop: the short corridor along the planned path.
        conflict = self._find_conflict(
            now, None if path is None else
            path[:int(self._corridor.length / self._planner.config.path_step)
                 + 1])
        stopped, self._reason = self._logic.state(conflict, now)
        if hold is not None and not stopped:
            # No release delay after this hold: the time window until the
            # person leaves the stairs again is short.
            stopped, self._reason = True, hold
        stopped = self._drive_st(now, path, stopped, learned, cap)
        if not stopped:
            self._held_since = None
        elif self._held_since is None:
            self._held_since = now
        if stopped != self._stopped:
            self.get_logger().info(
                f'{"STOP" if stopped else "DRIVE"}: {self._reason}')
            self._stopped = stopped
        self._stop_pub.publish(Bool(data=self._stopped))

    # --- Speed planning -------------------------------------------------

    def _lane_command(self, now: float) -> Tuple[float, float]:
        """Linear and angular speed the lane follower wants (0 if stale)."""
        if (self._lane_cmd is not None
                and now - self._lane_cmd_time < CMD_TIMEOUT_S):
            return (self._lane_cmd.twist.linear.x,
                    self._lane_cmd.twist.angular.z)
        return 0.0, 0.0

    def _planning_path(self, now: float) -> Optional[np.ndarray]:
        """Path ahead (robot frame) from /lane/path, else the command arc."""
        config = self._planner.config
        pose = self._odometry.latest()
        if pose is None:
            return None
        path = None
        if (self._lane_path is not None and len(self._lane_path) >= 2
                and now - self._lane_path_time < self._path_timeout):
            local = np.array([pose.to_local(x, y)
                              for x, y in self._lane_path])
            path = resample_path(local, config.path_step, config.length)
        if path is None:
            linear, angular = self._lane_command(now)
            path = resample_path(centre_line(linear, angular, config.length),
                                 config.path_step, config.length)
        return path

    def _occupancies(self, pose: Pose2D, now: float,
                     path: np.ndarray) -> List[Occupancy]:
        """Blocked path cells of every track and hypothesis."""
        config = self._planner.config
        times = self._planner.times
        rotation = pose.rotation()
        origin = np.array([pose.x, pose.y])
        out = []
        for track in self._tracker.tracks:
            means, sigmas = [], []
            for t in times:
                state, covariance = self._tracker.predict(track, now + t)
                means.append(state[:2])
                sigmas.append(math.sqrt(float(
                    np.linalg.eigvalsh(covariance[:2, :2])[-1])))
            if track.id in self._leaving:
                # Walks away from a learned crossing at the walker's speed.
                now_state, _ = self._tracker.predict(track, now)
                now_state = walk_away_state(now_state,
                                            self._leaving[track.id],
                                            now - track.last_seen)
                means = list(now_state[:2]
                             + np.outer(times, now_state[2:]))
            hypotheses = [(CV, np.array(means))]
            if (self._stairs.turn_around and not track.visible
                    and track.id not in self._no_turn):
                # Out of view: the person may have turned around just now.
                now_state, _ = self._tracker.predict(track, now)
                hypotheses.append(
                    (TURN, now_state[:2] - np.outer(times, now_state[2:])))
            if self._tracker.velocity_unknown(track):
                # New track: may be walking straight towards the path.
                now_state, _ = self._tracker.predict(track, now)
                world_path = path @ rotation.T + origin
                hypotheses.append((APPROACH, approach_positions(
                    now_state[:2], world_path, times,
                    self._tracker.config.approach_speed)))
            suffix = {TURN: ' (turned)', APPROACH: ' (approaching)'}
            for kind, positions in hypotheses:
                local = (positions - origin) @ rotation
                out.append(Occupancy(
                    f'track {track.id}' + suffix.get(kind, ''),
                    kind, track.id,
                    blocked_cells(local, sigmas, path, config)))
        return out

    def _learned(self, pose: Pose2D, now: float, path: np.ndarray,
                 linear: float) -> Tuple[List[Occupancy], float]:
        """Occupancy of learned crossings the camera cannot see; speed cap."""
        mod = self._mod
        if mod is None:
            return [], math.inf
        config = self._planner.config
        world = np.array([pose.to_world(x, y) for x, y in path])

        def hold_start(crossing: Crossing) -> float:
            # Blocked from where the robot front keeps hold_clearance to the
            # body edge of a person on the nearest part of the walker's line
            # (the planner stops stop_gap before the first blocked cell).
            return crossing.hold_start(mod.config.person_radius,
                                       mod.config.hold_clearance,
                                       config.stop_gap)

        # Crossings close ahead keep their place (see CrossingMemory).
        found = self._memory.stabilize(
            mod.crossings(world, config.path_step, now), world,
            config.path_step, now, hold_start)
        self._crossings = [crossing for crossing, _ in found]
        s = np.arange(len(path)) * config.path_step
        cap = math.inf
        out = []
        tangent = np.gradient(world, axis=0)
        held_long = (self._held_since is not None
                     and now - self._held_since >= COMMIT_HOLD)
        for crossing, held in found:
            if (held is not None and held_long
                    and not math.isnan(held.committed)):
                # Held while crossing (e.g. a person in view): decide anew.
                held.committed = math.nan
            edge = hold_start(crossing)
            # Approach slowly (more time to watch the crossing), but not on
            # the last metres: a free gap is crossed at full speed.
            if APPROACH_ZONE < edge <= mod.config.slow_distance:
                cap = min(cap, mod.config.slow_speed)
            where = f's={crossing.s:.2f} m'
            if edge <= config.robot_front - ON_CROSSING:
                # Already on the crossing: getting off it is the best the
                # robot can do; real persons are covered by the tracker and
                # the hard stop.
                self._decide('on it', '', f'{where}: robot on it, drives off')
                continue
            direction = tangent[crossing.index]
            # Rhythm: when somebody may pass next (None: nobody walked there
            # recently). How long persons stay away says it better (person
            # seen pausing, learned return time, pause spot ahead).
            start = mod.expected_pass(crossing, now)
            back = mod.expected_return(crossing, direction, now,
                                       config.half_width)
            if back is not None and (back.seen or start is not None):
                start, kind, source = back.time, back.reason, back.reason
                if crossing.direction is not None:
                    # The map knows when the person is back: no turn-around
                    # hypothesis needed for a person walking away from here.
                    self._covered.append((crossing.position,
                                          crossing.direction,
                                          crossing.speed))
            elif start is None:
                self._decide('idle', '', f'{where}: no walker recently')
                continue
            elif math.isnan(crossing.interval):
                kind = 'default rhythm'
                source = f'default rhythm {mod.config.default_interval:.1f} s'
            else:
                kind, source = 'rhythm', f'rhythm {crossing.interval:.1f} s'
            if back is None or not back.seen:
                # The person of the last pass, seen walking away, cannot be
                # back before it has walked the distance back: keeps the
                # crossing free after a pass even if the rhythm says soon.
                left = mod.leaver_return(crossing, now, config.half_width)
                if left is not None and left.time > start:
                    start, kind, source = left.time, 'leaver', left.reason
            # A person seen standing is blocked from the end of the pause on
            # even if the camera sees the line: the tracker cannot predict
            # when the person starts walking. Otherwise: could a walker reach
            # the crossing unseen before the robot is across? Check the
            # walker's line on both sides as far as it walks in that time.
            t_clear = ((crossing.s + config.half_width + config.robot_rear)
                       / config.v_max)
            reach = min(max(crossing.speed, MIN_WALK_SPEED) * t_clear,
                        MAX_REACH)
            normal = np.array([-direction[1], direction[0]]) / max(
                float(np.hypot(*direction)), 1e-9)
            camera = self._camera
            if (back is None or not back.seen) and camera is not None and all(
                    camera.is_visible(point, pose) for point in
                    mod.approach_points(crossing, normal, reach)):
                # The tracker will see anybody coming.
                self._decide('in view', kind,
                             f'{where}: approach in view ({source}, '
                             f'next in {start:.1f} s)')
                continue
            if 'rhythm' not in kind and not self._pause_note:
                self._pause_note = f'{source}, back in {start:.1f} s'

            if held is not None and not math.isnan(held.committed):
                # Decided to drive across: no change of mind half-way (the
                # robot would stop on the walker's line). Persons the camera
                # sees are covered by the tracker and the hard stop.
                self._decide('committed', kind,
                             f'{where}: driving across, decided '
                             f'{now - held.committed:.1f} s ago ({source}, '
                             f'in {start:.1f} s)')
                continue
            # Also blocks beyond the horizon: can the robot be across at full
            # speed, with free_margin to spare, before them?
            first = self._planner.block_start_step(
                start, self._planner.time_to_reach(
                    crossing.s + config.half_width + config.robot_rear,
                    self._v_out, linear) + mod.config.free_margin)
            if first is None:
                if held is not None and not self._stopped:
                    # The robot drives: it is on its way across.
                    held.committed = now
                self._decide('free', kind,
                             f'{where}: free, across before the next pass '
                             f'({source}, in {start:.1f} s)')
                continue
            self._decide('blocked', kind,
                         f'{where}: blocked from '
                         f'{first * config.time_step:.1f} s ({source}, '
                         f'in {start:.1f} s)')
            cells = np.zeros((self._planner.steps + 1, len(path)), bool)
            cells[first:, (s >= edge - 1e-9)
                  & (s <= crossing.s + config.half_width)] = True
            out.append(Occupancy(f'learned crossing at {where} ({source})',
                                 LEARNED, None, cells))
        if out:
            self._learned_cells = np.logical_or.reduce(
                [o.blocked for o in out])
        return out, cap

    def _decide(self, state: str, kind: str, text: str) -> None:
        """Note what a learned crossing does this cycle (diagnosis)."""
        self._decisions.append((state, kind, text))

    def _log_decisions(self) -> None:
        """Log the learned crossings ahead when a state or source changes."""
        key = tuple((state, kind) for state, kind, _ in self._decisions)
        if key == self._decision_key:
            return
        self._decision_key = key
        self.get_logger().info(
            'learned crossings: ' + ('; '.join(
                text for _, _, text in self._decisions) or 'none ahead'))

    def _walk_away_velocity(self, track, now: float) -> Optional[np.ndarray]:
        """
        Velocity of a track out of view walking away from a covered crossing.

        Along the walker's line, away from the crossing, at the walker's
        learned speed (or faster if the tracker says so). None if the track
        is visible or not walking away from a crossing whose return is known.
        """
        if track.visible or not self._covered:
            return None
        state, _ = self._tracker.predict(track, now)
        for point, direction, speed in self._covered:
            if leaving_crossing(state[:2], state[2:], point, direction,
                                LINE_TOLERANCE):
                away = direction if float(np.dot(state[:2] - point,
                                                 direction)) >= 0.0 \
                    else -direction
                return away * max(float(np.hypot(*state[2:])), speed)
        return None

    def _drive_st(self, now: float, path: Optional[np.ndarray],
                  stopped: bool, learned: List[Occupancy],
                  cap: float) -> bool:
        """Plan and send the command; returns whether the robot is held."""
        linear, angular = self._lane_command(now)
        pose = self._odometry.latest()
        if path is None or pose is None:
            self._plan = None
            self._send(0.0, 0.0)
            return True
        occupancies = self._occupancies(pose, now, path)
        self._plan = self._planner.plan(path, occupancies + learned,
                                        self._v_out, min(linear, cap))
        self._path = path
        # Only while the planner is in control (not hard-stopped/turning).
        blockers: Tuple[str, ...] = ()
        if stopped:
            self._send(0.0, 0.0)
            held = True
        elif linear < MIN_LANE_SPEED:
            # Turning on the spot (junction, dead end): nothing to plan.
            self._send(linear, angular)
            held = False
        else:
            # The plan's first step is time_step ahead; the command holds for
            # one control period, so interpolate (keeps the acceleration).
            step = min(1.0, CONTROL_PERIOD_S
                       / self._planner.config.time_step)
            speed = min(linear, self._v_out
                        + step * (self._plan.speed - self._v_out))
            self._send(speed, angular * speed / linear)
            self._reason = f'{speed:.2f} m/s: {self._plan.reason}'
            if cap < linear:
                self._reason += ' | learned crossing ahead'
            if self._pause_note:
                self._reason += ' | ' + self._pause_note
            if self._no_turn:
                self._reason += ' | no turn-around: ' + ', '.join(
                    str(i) for i in sorted(self._no_turn))
            # "Stopped" for ~/stop and the status label: the lane follower
            # wants to drive, the planner holds the robot.
            held = speed < 0.01
            blockers = tuple(label for label, _ in self._plan.blockers)
        if blockers != self._blocker_key:
            if blockers:
                self.get_logger().info(
                    'planner: no free profile, even standing still hits '
                    + ', '.join(f'{label} at {t:.1f} s'
                                for label, t in self._plan.blockers))
            self._blocker_key = blockers
        self._publish_st_graph(now)
        return held

    def _send(self, linear: float, angular: float) -> None:
        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = 'base_link'
        cmd.twist.linear.x = float(linear)
        cmd.twist.angular.z = float(angular)
        self._cmd_pub.publish(cmd)
        self._v_out = max(float(linear), 0.0)

    # --- Map of dynamics: storage and display ----------------------------

    def _step_mod_storage(self, now: float) -> None:
        """Load the map once the clock runs (if wanted); save it regularly."""
        if self._mod is None or now <= 0.0:
            return
        if not self._mod_loaded:
            self._mod_loaded = True
            self._mod_saved = now
            if not self._mod_load:
                self.get_logger().info(
                    'map of dynamics: starting empty (mod.load_on_start '
                    'false)')
            elif os.path.exists(self._mod_file):
                try:
                    cells = self._mod.load(self._mod_file, now)
                    self.get_logger().info(
                        f'map of dynamics: {cells} cells loaded from '
                        f'{self._mod_file}')
                except (OSError, ValueError, KeyError) as error:
                    self.get_logger().warn(
                        f'map of dynamics not loaded: {error}')
        elif now - self._mod_saved >= self._mod_save_period:
            self.save_mod(now)
        if now - self._mod_shown >= MOD_DISPLAY_PERIOD_S:
            self._mod_shown = now
            self._publish_mod(now)

    def save_mod(self, now: float) -> None:
        """Write the map of dynamics to its file (``now``: sim time)."""
        if self._mod is None or not self._mod_loaded or math.isnan(now):
            return
        self._mod_saved = now
        try:
            self._mod.save(self._mod_file, now)
        except OSError as error:
            self.get_logger().warn(f'map of dynamics not saved: {error}')

    def _publish_mod(self, now: float) -> None:
        if (self._mod_pub.get_subscription_count() == 0
                and self._arrow_pub.get_subscription_count() == 0):
            return
        cells = self._mod.summary(now)
        if not cells:
            return
        size = self._mod.config.cell_size
        centres = np.array([c[0] for c in cells])
        low = np.floor(centres.min(axis=0) / size).astype(int)
        high = np.floor(centres.max(axis=0) / size).astype(int)
        width, height = (high - low + 1).tolist()
        grid = OccupancyGrid()
        grid.header.stamp = self.get_clock().now().to_msg()
        grid.header.frame_id = 'odom'
        grid.info.resolution = size
        grid.info.width, grid.info.height = width, height
        grid.info.origin.position.x = float(low[0] * size)
        grid.info.origin.position.y = float(low[1] * size)
        grid.info.origin.orientation.w = 1.0
        data = np.zeros((height, width), np.int8)
        top = max(c[1] for c in cells)
        arrows = MarkerArray(markers=[Marker(action=Marker.DELETEALL)])
        for i, (centre, passes, angle, share) in enumerate(cells):
            ix, iy = (np.floor(centre / size).astype(int) - low).tolist()
            data[iy, ix] = int(round(100.0 * passes / top))
            if share < 0.5 or passes < self._mod.config.hotspot_passes / 2:
                continue
            arrow = Marker(type=Marker.ARROW, action=Marker.ADD, id=i)
            arrow.header = grid.header
            arrow.ns = 'walking direction'
            arrow.pose.position.x = float(centre[0])
            arrow.pose.position.y = float(centre[1])
            arrow.pose.orientation.z = math.sin(angle / 2.0)
            arrow.pose.orientation.w = math.cos(angle / 2.0)
            arrow.scale.x, arrow.scale.y, arrow.scale.z = size, 0.04, 0.04
            arrow.color.r, arrow.color.g, arrow.color.b = 1.0, 0.5, 0.0
            arrow.color.a = float(min(1.0, 0.3 + 0.7 * share))
            arrows.markers.append(arrow)
        # Learned pause spots: a disc and the range of pause durations.
        radius = self._mod.config.pause_radius
        for j, spot in enumerate(self._mod.pause_spots(now)):
            disc = Marker(type=Marker.CYLINDER, action=Marker.ADD,
                          id=len(cells) + 2 * j)
            label = Marker(type=Marker.TEXT_VIEW_FACING, action=Marker.ADD,
                           id=len(cells) + 2 * j + 1)
            for marker in (disc, label):
                marker.header = grid.header
                marker.ns = 'pauses'
                marker.pose.position.x = float(spot.position[0])
                marker.pose.position.y = float(spot.position[1])
                marker.pose.orientation.w = 1.0
                marker.color.r, marker.color.g, marker.color.b = 0.0, 0.8, 1.0
            disc.scale.x = disc.scale.y = 2.0 * radius
            disc.scale.z = 0.02
            disc.color.a = 0.35
            label.pose.position.z = 0.3
            label.scale.z = 0.2
            label.color.a = 1.0
            label.text = (f'pause {spot.shortest:.1f} s' if spot.longest
                          - spot.shortest < 0.1 else
                          f'pause {spot.shortest:.1f}-{spot.longest:.1f} s')
            if spot.turn_share >= TURN_SHARE:
                label.text += ', turns back'
            arrows.markers.extend([disc, label])
        grid.data = data.ravel().tolist()
        self._mod_pub.publish(grid)
        self._arrow_pub.publish(arrows)

    def _publish_st_graph(self, now: float) -> None:
        plan = self._plan
        if (plan is None or now - self._graph_shown < ST_GRAPH_PERIOD_S
                or self._graph_pub.get_subscription_count() == 0):
            return
        self._graph_shown = now
        config = self._planner.config
        learned = self._learned_cells
        image = draw_st_graph(plan.blocked, plan.widened, learned,
                              plan.candidates, plan.chosen,
                              config.time_step, config.path_step,
                              self._reason)
        out = self._bridge.cv2_to_imgmsg(image, encoding='bgr8')
        out.header.stamp = self.get_clock().now().to_msg()
        self._graph_pub.publish(out)

    def _step_stairs(self, now: float) -> Optional[str]:
        """Advance the stairs special case; returns its hold reason."""
        pose = self._odometry.latest()
        if pose is None:
            return None
        state = self._stairs.state
        hold = self._stairs.step(pose, now)
        if self._stairs.state != state:
            self.get_logger().info(self._stairs.message)
        return hold

    def _find_conflict(self, now: float,
                       path: Optional[np.ndarray] = None) -> Optional[str]:
        """Most urgent conflict in the short hard-stop corridor, None if free."""
        pose = self._odometry.latest()
        if pose is None:
            return 'no odometry'
        corridor = self._corridor
        if path is None or len(path) < 2:
            # Along the arc of the lane follower's command. It keeps sending
            # commands while the robot is held, so this also works for
            # deciding when to drive on.
            linear, angular = self._lane_command(now)
            path = centre_line(linear, angular, corridor.length)
        self._path = path
        self._views = check_tracks(self._tracker, pose, now, path, corridor,
                                   self._stairs.turn_around, self._no_turn,
                                   self._leaving)
        conflicts = [v for v in self._views if v.conflict_time is not None]
        if not conflicts:
            return None
        first = min(conflicts, key=lambda v: v.conflict_time)
        where = '' if first.visible else ' (out of view)'
        if first.conflict_time == 0.0:
            return f'person in path{where}'
        return f'person crossing in {first.conflict_time:.1f} s{where}'

    def _publish_zero(self) -> None:
        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = 'base_link'
        self._cmd_pub.publish(cmd)

    # --- Display --------------------------------------------------------

    def _on_debug_image(self, msg: Image) -> None:
        if self._status_pub.get_subscription_count() == 0:
            return
        image = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        reason = self._reason
        if self._stairs.state != OFF:
            reason += f' | stairs: {self._stairs.state}'
        image = draw_status(image, self._stopped, reason)
        tan_half_fov = (self._camera or self._camera_defaults).tan_half_fov
        pose = self._odometry.latest()
        crossing = None
        if self._stairs.crossing is not None and pose is not None:
            crossing = np.array(pose.to_local(*self._stairs.crossing))
        image = draw_birdseye(image, self._path, self._corridor.half_width,
                              self._views, self._corridor.horizon,
                              tan_half_fov, crossing)
        out = self._bridge.cv2_to_imgmsg(image, encoding='bgr8')
        out.header = msg.header
        self._status_pub.publish(out)


def main(args=None) -> None:
    """Run the person stop node until shutdown."""
    rclpy.init(args=args)
    node = PersonStopNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Leave the robot standing when this node goes away.
        if rclpy.ok():
            node._publish_zero()
        # Keep what was learned for the next run (sim time of the last tick).
        node.save_mod(node.last_tick)
        node.destroy_node()
        rclpy.try_shutdown()
