"""
ROS 2 node: when the robot drives, waits at crossings, and drives across.

Sits between the lane follower and the robot: the lane follower's command
(``cmd_in_topic``) says where to drive, this node limits how fast and sends
the result to ``cmd_out_topic`` (20 Hz). The angular speed is scaled with
the linear one, so the lane follower's curve stays the same.

Pipeline:
    detections --person_world.py--> tracks (odom) + map of dynamics
               --crossing_watch.py--> crossings of the path, passes, gaps
               --gap_check.py--> mode and "may I go" per crossing
               --crossing_fsm.py--> FAHREN / ANFAHREN / BEOBACHTEN /
                                    ÜBERQUEREN, emergency stop -> speed cap

Only the camera (person detector) and wheel odometry are used.

Subscribes:
    /person_detector/detections   (vision_msgs/Detection2DArray)
    /camera/camera_info           (sensor_msgs/CameraInfo)
    /person_detector/debug_image  (sensor_msgs/Image)   for ~/status_image
    odom_topic   (nav_msgs/Odometry)            [/odom]
    cmd_in_topic (geometry_msgs/TwistStamped)   [/cmd_vel_lane]
    path_topic   (nav_msgs/Path, odom frame)    [/lane/path]

Publishes:
    cmd_out_topic   (geometry_msgs/TwistStamped)  [/cmd_vel]
    ~/stop          (std_msgs/Bool)    true = robot held
    ~/turn_around   (std_msgs/Bool)    true once: no window on a shared
                    stretch ahead, the lane follower turns around
    ~/state         (std_msgs/String)  "STATE | mode | reason"
    ~/status_image  (sensor_msgs/Image) detector image + STOP/DRIVE + state
    ~/crossings     (visualization_msgs/MarkerArray) crossing zones (colour
                    = mode), stop point, learned gaps
    /map_of_dynamics/grid, /map_of_dynamics/arrows  (see mod_ros.py)
"""

from collections import deque
import dataclasses
import math
from typing import List, Optional, Tuple

from cv_bridge import CvBridge
from dl_autonomous_driving.crossing_fsm import CrossingFSM, StopConfig
from dl_autonomous_driving.crossing_watch import (arc_path, resample_path,
                                                  to_local, WatchConfig)
from dl_autonomous_driving.gap_check import (DIRECTION_NAMES, GapConfig, KEIN,
                                             LERNEN, TrackView, UNGENUTZT,
                                             VIEL, WENIG)
from dl_autonomous_driving.camera_model import CameraModel
from dl_autonomous_driving.map_of_dynamics import MoDConfig
from dl_autonomous_driving.mod_ros import (declare_storage_parameters,
                                           ModDisplay, ModStorage)
from dl_autonomous_driving.odometry import Pose2D, yaw_from_quaternion
from dl_autonomous_driving.person_tracker import TrackerConfig
from dl_autonomous_driving.person_world import PersonWorld
from dl_autonomous_driving.shared_stretch import StretchConfig
from dl_autonomous_driving.visualization import draw_status
from geometry_msgs.msg import Point, TwistStamped
from nav_msgs.msg import Odometry, Path
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, String
from vision_msgs.msg import Detection2DArray
from visualization_msgs.msg import Marker, MarkerArray

CONTROL_PERIOD_S = 0.05
MARKER_PERIOD_S = 0.2
# Lane commands older than this no longer describe the intended path.
CMD_TIMEOUT_S = 0.5
# Below this lane speed (m/s) the robot turns on the spot: no scaling.
MIN_LANE_SPEED = 0.02
# ... if it turns at least this fast (rad/s); the lane follower's slowest
# turn is 0.15 rad/s.
MIN_TURN_RATE = 0.1
# Path used for the decisions (m) and its sampling (m).
PATH_LENGTH = 4.5
PATH_STEP = 0.05
# Less path than this left (m): the robot is at the end of it.
PATH_END = 0.15
# After asking to turn around, turning on the spot passes for this long (s).
TURN_PASS_S = 10.0
# Recent image-to-decision delays kept for the latency estimate.
LATENCY_MEMORY = 30
MODE_COLORS = {LERNEN: (1.0, 0.8, 0.0), VIEL: (0.0, 0.8, 0.0),
               WENIG: (1.0, 0.5, 0.0), KEIN: (0.9, 0.0, 0.0),
               UNGENUTZT: (0.5, 0.5, 0.5), '': (0.6, 0.6, 0.6)}


def stamp_to_seconds(stamp) -> float:
    """Convert a builtin_interfaces/Time message to seconds."""
    return Time.from_msg(stamp).nanoseconds * 1e-9


def declare_config(node: Node, config_class, prefix: str, exclude=()):
    """Declare one parameter per dataclass field, e.g. tracker.gate."""
    values = {}
    for field in dataclasses.fields(config_class):
        if field.name in exclude:
            continue
        name = f'{prefix}.{field.name}'
        node.declare_parameter(name, field.default)
        values[field.name] = node.get_parameter(name).value
    return config_class(**values)


def detection_points(msg: Detection2DArray):
    """Yield the floor point (x right, z forward) of every detection."""
    for detection in msg.detections:
        if detection.results:
            p = detection.results[0].pose.pose.position
            yield p.x, p.z


def make_world(node: Node) -> PersonWorld:
    """Create the person world from the camera, tracker and mod parameters."""
    return PersonWorld(
        declare_config(node, CameraModel, 'camera',
                       exclude=('tan_half_fov',)),
        declare_config(node, TrackerConfig, 'tracker'),
        declare_config(node, MoDConfig, 'mod'))


class PersonStopNode(Node):
    """Limits the lane follower's speed at crossings (see module doc)."""

    def __init__(self) -> None:
        """Declare parameters and set up ROS interfaces."""
        super().__init__('person_stop')
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('path_topic', '/lane/path')
        self.declare_parameter('path_timeout', 1.0)
        self.declare_parameter('cmd_in_topic', '/cmd_vel_lane')
        self.declare_parameter('cmd_out_topic', '/cmd_vel')
        declare_storage_parameters(self)
        param = lambda name: self.get_parameter(name).value  # noqa: E731

        self.world = make_world(self)
        self.storage = ModStorage(self, self.world.mod)
        self.display = ModDisplay(self, self.world.mod)
        self.fsm = CrossingFSM(declare_config(self, StopConfig, 'stop'),
                               declare_config(self, GapConfig, 'gap'),
                               declare_config(self, WatchConfig, 'watch'),
                               declare_config(self, StretchConfig,
                                              'stretch'))
        self._path_timeout = param('path_timeout')
        self._lane_cmd: Optional[TwistStamped] = None
        self._lane_cmd_time = -math.inf
        self._lane_path: Optional[np.ndarray] = None
        self._lane_path_time = -math.inf
        self._v_now = 0.0
        self._turning_until = -math.inf
        self._last_detection = -math.inf
        self._last_stamp = math.nan
        self._latencies = deque(maxlen=LATENCY_MEMORY)
        self._out = None
        self._log_key: Tuple[str, ...] = ()
        self._markers_shown = -math.inf
        self.last_tick = math.nan
        self._bridge = CvBridge()

        self._cmd_pub = self.create_publisher(TwistStamped,
                                              param('cmd_out_topic'), 10)
        self._stop_pub = self.create_publisher(Bool, '~/stop', 10)
        self._turn_pub = self.create_publisher(Bool, '~/turn_around', 10)
        self._state_pub = self.create_publisher(String, '~/state', 10)
        self._status_pub = self.create_publisher(Image, '~/status_image', 1)
        self._marker_pub = self.create_publisher(MarkerArray, '~/crossings',
                                                 1)

        sensor_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                                history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(Detection2DArray,
                                 '/person_detector/detections',
                                 self._on_detections, 10)
        self.create_subscription(
            CameraInfo, '/camera/camera_info',
            lambda msg: self.world.set_intrinsics(msg.k[0], msg.k[2]),
            sensor_qos)
        self.create_subscription(Odometry, param('odom_topic'),
                                 self._on_odom, 50)
        self.create_subscription(TwistStamped, param('cmd_in_topic'),
                                 self._on_cmd, 10)
        self.create_subscription(Path, param('path_topic'),
                                 self._on_path, 10)
        self.create_subscription(Image, '/person_detector/debug_image',
                                 self._on_debug_image, 1)
        self.create_timer(CONTROL_PERIOD_S, self._on_timer)
        self.get_logger().info('person_stop ready (waiting for detections)')

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    # --- Inputs ---------------------------------------------------------

    def _on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        self.world.add_odometry(stamp_to_seconds(msg.header.stamp), Pose2D(
            msg.pose.pose.position.x, msg.pose.pose.position.y,
            yaw_from_quaternion(q.x, q.y, q.z, q.w)))
        self._v_now = msg.twist.twist.linear.x

    def _on_cmd(self, msg: TwistStamped) -> None:
        self._lane_cmd = msg
        self._lane_cmd_time = self._now()

    def _on_path(self, msg: Path) -> None:
        self._lane_path = np.array([[p.pose.position.x, p.pose.position.y]
                                    for p in msg.poses]).reshape(-1, 2)
        self._lane_path_time = self._now()

    def _on_detections(self, msg: Detection2DArray) -> None:
        now = self._now()
        stamp = stamp_to_seconds(msg.header.stamp)
        self._last_detection = now
        self._latencies.append(max(now - stamp, 0.0))
        pause = stamp - self._last_stamp
        if pause > self.fsm.watch.max_frame_gap:
            # Gazebo sometimes stalls the camera; no gap is learned across.
            self.get_logger().warn(
                f'{pause:.1f} s ohne Detektionen: Lückenmessung unterbrochen')
        self._last_stamp = stamp
        world = self.world
        for position, duration in world.update(stamp,
                                               detection_points(msg)):
            self.get_logger().info(
                f'Pause gelernt: {duration:.1f} s bei ({position[0]:.2f}, '
                f'{position[1]:.2f})')
        if world.pose is None or world.stamp != stamp:
            return
        passes = self.fsm.watcher.observe(
            stamp, world.pose,
            [(t.id, t.state[:2].copy(), t.state[2:].copy(), t.hits)
             for t in world.measured_tracks()],
            world.is_visible, world.mod)
        for crossing, done in passes:
            gaps = {d: crossing.gaps(d, world.mod,
                                     self.fsm.watch.gap_radius, stamp)
                    for d in (1, -1)}
            self.get_logger().info(
                f'Kreuzung {crossing.id}: Durchgang '
                f'{DIRECTION_NAMES[done.direction]} (Person {done.track_id},'
                f' {done.speed:.2f} m/s); Lücken '
                + ', '.join(f'{DIRECTION_NAMES[d]} '
                            + (f'{min(g):.1f} s ({len(g)})' if g else '-')
                            for d, g in gaps.items()))

    # --- Control --------------------------------------------------------

    def _lane_command(self, now: float) -> Tuple[float, float]:
        if (self._lane_cmd is not None
                and now - self._lane_cmd_time < CMD_TIMEOUT_S):
            return (self._lane_cmd.twist.linear.x,
                    self._lane_cmd.twist.angular.z)
        return 0.0, 0.0

    def _path(self, now: float, pose: Optional[Pose2D]
              ) -> Optional[np.ndarray]:
        """Path ahead (robot frame) from /lane/path, else the command arc."""
        if pose is None:
            return None
        path = None
        if (self._lane_path is not None and len(self._lane_path) >= 2
                and now - self._lane_path_time < self._path_timeout):
            path = resample_path(to_local(pose, self._lane_path), PATH_STEP,
                                 PATH_LENGTH)
        if path is None:
            linear, angular = self._lane_command(now)
            path = arc_path(max(linear, 0.05), angular, 3.0, PATH_STEP)
        return path

    def _at_path_end(self, now: float, pose: Optional[Pose2D]) -> bool:
        """
        Tell whether the lane follower is about to finish its path.

        Such a rest is too short for resample_path(); the command arc used
        instead goes 3 m on, over walkways the robot does not drive to.
        """
        if pose is None or self._lane_path is None \
                or len(self._lane_path) < 2 \
                or now - self._lane_path_time >= self._path_timeout:
            return False
        points = to_local(pose, self._lane_path)
        points = points[int(np.argmin(np.hypot(*points.T))):]
        rest = float(np.hypot(*points[0])) \
            + float(np.hypot(*np.diff(points, axis=0).T).sum())
        return rest < PATH_END

    def _tracks(self, now: float) -> List[TrackView]:
        tracker = self.world.tracker
        out = []
        for track in tracker.tracks:
            state, _ = tracker.predict(track, now)
            out.append(TrackView(track.id, state[:2], state[2:],
                                 tracker.is_confirmed(track),
                                 tracker.velocity_unknown(track),
                                 track.hits, track.last_seen))
        return out

    def _on_timer(self) -> None:
        now = self._now()
        if now <= 0.0:
            return
        self.last_tick = now
        self.storage.step(now)
        self.display.step(now)
        pose = self.world.odometry.latest()
        latency = max(self._latencies) if self._latencies else 0.3
        alive = now - self._last_detection \
            <= self.fsm.config.detection_timeout
        linear, angular = self._lane_command(now)
        on_spot = abs(linear) <= MIN_LANE_SPEED
        out = self.fsm.step(now, pose, self._path(now, pose), PATH_STEP,
                            self._tracks(now), self.world.mod, self._v_now,
                            latency, alive,
                            (on_spot and abs(angular) >= MIN_TURN_RATE)
                            or self._at_path_end(now, pose))
        self._out = out
        if out.turn_around:
            self._turn_pub.publish(Bool(data=True))
            self._turning_until = now + TURN_PASS_S
            self.get_logger().info(f'Bitte umdrehen: {out.reason}')
        turning = on_spot and (
            not out.stopped_by or (now < self._turning_until
                                   and out.stopped_by != 'Detektor'))
        if out.v_cap <= 0.0 and turning:
            # The lane follower turns on the spot. That is no driving, also
            # allowed while waiting (not in an emergency stop): blocked, it
            # never finishes its turn and the robot stands there for good.
            linear = 0.0
        elif out.v_cap <= 0.0:
            linear = angular = 0.0
        elif linear > out.v_cap and linear > MIN_LANE_SPEED:
            angular *= out.v_cap / linear
            linear = out.v_cap
        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = 'base_link'
        cmd.twist.linear.x = float(linear)
        cmd.twist.angular.z = float(angular)
        self._cmd_pub.publish(cmd)
        mode = out.decision.mode if out.decision else ''
        self._stop_pub.publish(Bool(data=out.v_cap <= 0.0))
        self._state_pub.publish(String(data=f'{out.state} | {mode} | '
                                            f'{out.reason}'))
        key = (out.state, mode, out.stopped_by)
        if key != self._log_key:
            self._log_key = key
            self.get_logger().info(
                f'{out.state}' + (f' [{mode}]' if mode else '')
                + (f' ({out.stopped_by})' if out.stopped_by else '')
                + f': {out.reason}')
        if self.fsm.last_timing_sample == self.fsm.last_timing_sample:
            self.get_logger().info(
                f'Überquerung gemessen: Zusatzzeit '
                f'{self.fsm.last_timing_sample:+.2f} s, gelernt '
                f'{self.fsm.timing.extra:.2f} s')
            self.fsm.last_timing_sample = math.nan
        if now - self._markers_shown >= MARKER_PERIOD_S:
            self._markers_shown = now
            self._publish_markers(now, pose)

    def publish_zero(self) -> None:
        """Leave the robot standing."""
        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = 'base_link'
        self._cmd_pub.publish(cmd)

    # --- Display --------------------------------------------------------

    def _publish_markers(self, now: float, pose: Optional[Pose2D]) -> None:
        if self._marker_pub.get_subscription_count() == 0:
            return
        hw = self.fsm.watch.half_width
        stamp = self.get_clock().now().to_msg()
        markers = MarkerArray(markers=[Marker(action=Marker.DELETEALL)])
        target = self.fsm.target
        for crossing in self.fsm.watcher.crossings:
            color = MODE_COLORS.get(crossing.mode, MODE_COLORS[''])
            zone = Marker(type=Marker.LINE_STRIP, action=Marker.ADD,
                          id=3 * crossing.id, ns='zone')
            corners = [crossing.centre + sa * hw * crossing.tangent
                       + sb * hw * crossing.normal
                       for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1),
                                      (-1, -1))]
            zone.points = [Point(x=float(p[0]), y=float(p[1]), z=0.02)
                           for p in corners]
            zone.scale.x = 0.06 if crossing is target else 0.03
            label = Marker(type=Marker.TEXT_VIEW_FACING, action=Marker.ADD,
                           id=3 * crossing.id + 1, ns='label')
            label.pose.position.x = float(crossing.centre[0])
            label.pose.position.y = float(crossing.centre[1])
            label.pose.position.z = 0.5
            label.pose.orientation.w = 1.0
            label.scale.z = 0.15
            gaps = []
            for d in (1, -1):
                g = crossing.gaps(d, self.world.mod,
                                  self.fsm.watch.gap_radius, now)
                gaps.append(f'{DIRECTION_NAMES[d]}: '
                            + (f'{min(g):.1f} s ({len(g)})' if g else '-'))
            label.text = f'{crossing.id} {crossing.mode}\n' + '\n'.join(gaps)
            for marker in (zone, label):
                marker.header.stamp = stamp
                marker.header.frame_id = 'odom'
                marker.color.r, marker.color.g, marker.color.b = color
                marker.color.a = 1.0
            markers.markers.extend([zone, label])
        out = self._out
        if out is not None and out.stretch is not None:
            line = Marker(type=Marker.LINE_STRIP, action=Marker.ADD, id=1,
                          ns='shared stretch')
            line.points = [Point(x=float(p[0]), y=float(p[1]), z=0.03)
                           for p in (out.stretch.start, out.stretch.end)]
            line.scale.x = 0.9 * hw
            line.header.stamp = stamp
            line.header.frame_id = 'odom'
            line.color.r, line.color.b, line.color.a = 0.6, 0.9, 0.5
            markers.markers.append(line)
        if (out is not None and pose is not None
                and math.isfinite(out.stop_s)):
            stop = Marker(type=Marker.SPHERE, action=Marker.ADD, id=0,
                          ns='stop point')
            heading = np.array([math.cos(pose.yaw), math.sin(pose.yaw)])
            point = np.array([pose.x, pose.y]) + heading * (
                out.stop_s - self.fsm.config.robot_front)
            stop.header.stamp = stamp
            stop.header.frame_id = 'odom'
            stop.pose.position.x = float(point[0])
            stop.pose.position.y = float(point[1])
            stop.pose.orientation.w = 1.0
            stop.scale.x = stop.scale.y = stop.scale.z = 0.1
            stop.color.r, stop.color.a = 1.0, 1.0
            markers.markers.append(stop)
        self._marker_pub.publish(markers)

    def _on_debug_image(self, msg: Image) -> None:
        out = self._out
        if out is None or self._status_pub.get_subscription_count() == 0:
            return
        image = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        mode = out.decision.mode if out.decision else ''
        lines = [f'{out.state}' + (f'  [{mode}]' if mode else ''),
                 out.reason,
                 f'Zusatzzeit {self.fsm.timing.typical_extra:.2f} s, Latenz '
                 f'{max(self._latencies) if self._latencies else 0:.2f} s']
        image = draw_status(image, out.v_cap <= 0.0, lines)
        status = self._bridge.cv2_to_imgmsg(image, encoding='bgr8')
        status.header = msg.header
        self._status_pub.publish(status)


def main(args=None) -> None:
    """Run the person stop node until shutdown."""
    rclpy.init(args=args)
    node = PersonStopNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.publish_zero()
        node.storage.save(node.last_tick)
        node.destroy_node()
        rclpy.try_shutdown()
