"""
ROS 2 node: stop the robot before a person enters its driving corridor.

Sits between the lane follower and the robot. Velocity commands from
``cmd_in_topic`` are forwarded to ``cmd_out_topic`` while the way is clear;
while a person's predicted path crosses the corridor, zero velocity is sent
instead (at 20 Hz).

Pipeline (see person_tracker.py, corridor.py):
    detections (camera frame) --odometry at image stamp--> floor positions in
    the odom frame --Kalman tracker--> tracks with velocity, kept for a while
    after leaving the image --prediction over the horizon--> corridor
    conflict --hysteresis--> STOP / DRIVE

Special case at the stairs (stairs_crossing.py): hold in front of the point
where the walker crosses the lane until the person_at_stairs node reports
that the person is at the stairs. Without that node the robot
behaves as before.

Subscribes:
    /person_detector/detections   (vision_msgs/Detection2DArray)
    /camera/camera_info           (sensor_msgs/CameraInfo)  field of view
    odom_topic                    (nav_msgs/Odometry)               [/odom]
    cmd_in_topic                  (geometry_msgs/TwistStamped)  [/cmd_vel_lane]
    /person_detector/debug_image  (sensor_msgs/Image)
    /person_at_stairs/at_stairs        (std_msgs/Bool)
    /person_at_stairs/stairs_visible   (std_msgs/Bool)

Publishes:
    cmd_out_topic      (geometry_msgs/TwistStamped)  [/cmd_vel]
    ~/stop             (std_msgs/Bool)               true = robot is stopped
    ~/status_image     (sensor_msgs/Image)
        Detector debug image with a red STOP or green DRIVE label and a
        bird's-eye view of corridor and tracks.
"""

import dataclasses
import math
import time
from typing import List, Optional

from cv_bridge import CvBridge
from dl_autonomous_driving.camera_model import CameraModel
from dl_autonomous_driving.corridor import (centre_line, check_tracks,
                                            CorridorConfig, TrackView)
from dl_autonomous_driving.odometry import (OdometryBuffer, Pose2D,
                                            yaw_from_quaternion)
from dl_autonomous_driving.person_tracker import PersonTracker, TrackerConfig
from dl_autonomous_driving.stairs_crossing import (OFF, StairsConfig,
                                                   StairsCrossing)
from dl_autonomous_driving.stop_logic import PersonStopLogic
from dl_autonomous_driving.visualization import draw_birdseye, draw_status
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool
from vision_msgs.msg import Detection2DArray

CONTROL_PERIOD_S = 0.05
# Gaps between detection messages longer than this are logged.
GAP_WARN_S = 0.5
# Odometry history for looking up the pose at (delayed) image time stamps.
ODOM_BUFFER_S = 2.0
# Lane commands older than this no longer describe the intended path.
CMD_TIMEOUT_S = 0.5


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
        param = lambda name: self.get_parameter(name).value  # noqa: E731

        self._tracker = PersonTracker(self._declare_config(TrackerConfig,
                                                           'tracker'))
        self._corridor = self._declare_config(CorridorConfig, 'corridor')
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
        self.create_timer(CONTROL_PERIOD_S, self._on_timer)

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
        self._lane_cmd_time = self._now()
        if not self._stopped:
            self._cmd_pub.publish(msg)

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
        self._tracker.update(stamp, measurements,
                             lambda position: camera.is_visible(position,
                                                                pose))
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
        hold = self._step_stairs(now)
        stopped, self._reason = self._logic.state(self._find_conflict(now),
                                                  now)
        if hold is not None and not stopped:
            # No release delay after this hold: the time window until the
            # person leaves the stairs again is short.
            stopped, self._reason = True, hold
        if stopped != self._stopped:
            self.get_logger().info(
                f'{"STOP" if stopped else "DRIVE"}: {self._reason}')
            self._stopped = stopped
        if self._stopped:
            self._publish_zero()
        self._stop_pub.publish(Bool(data=self._stopped))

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

    def _find_conflict(self, now: float) -> Optional[str]:
        """Describe the most urgent corridor conflict, None if free."""
        pose = self._odometry.latest()
        if pose is None:
            return 'no odometry'
        # The corridor follows the path the lane follower wants to drive. It
        # keeps sending commands while the robot is held, so this also works
        # for deciding when to drive on.
        linear = angular = 0.0
        if (self._lane_cmd is not None
                and now - self._lane_cmd_time < CMD_TIMEOUT_S):
            linear = self._lane_cmd.twist.linear.x
            angular = self._lane_cmd.twist.angular.z
        self._path = centre_line(linear, angular, self._corridor.length)
        self._views = check_tracks(self._tracker, pose, now, self._path,
                                   self._corridor, self._stairs.turn_around)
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
    except KeyboardInterrupt:
        pass
    finally:
        # Leave the robot standing when this node goes away.
        if rclpy.ok():
            node._publish_zero()
        node.destroy_node()
        rclpy.try_shutdown()
