#!/usr/bin/env python3

import math
import time
from typing import Optional, Tuple

import rclpy
from rclpy.node import Node
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import SetEntityPose


def quaternion_from_euler(
    roll: float,
    pitch: float,
    yaw: float,
) -> Tuple[float, float, float, float]:
    """Convert roll, pitch and yaw to an x/y/z/w quaternion."""
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)

    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy
    return qx, qy, qz, qw


class LinearMarkerMover(Node):
    """Move one Gazebo model linearly by calling SetEntityPose."""

    def __init__(self) -> None:
        super().__init__('linear_marker_mover')

        self.declare_parameter('world_name', 'warehouse')
        self.declare_parameter('entity_name', 'aruco_8_moving')

        self.declare_parameter('start_x', -0.5)
        self.declare_parameter('start_y', -7.0)
        self.declare_parameter('start_z', 1.0)

        self.declare_parameter('end_x', 1.5)
        self.declare_parameter('end_y', -7.0)
        self.declare_parameter('end_z', 1.0)

        self.declare_parameter('roll', 0.0)
        self.declare_parameter('pitch', 0.0)
        self.declare_parameter('yaw', -1.57)

        self.declare_parameter('speed', 0.5)
        self.declare_parameter('ping_pong', True)
        self.declare_parameter('update_rate', 20.0)

        self.world_name = str(
            self.get_parameter('world_name').value
        )
        self.entity_name = str(
            self.get_parameter('entity_name').value
        )

        self.start = (
            float(self.get_parameter('start_x').value),
            float(self.get_parameter('start_y').value),
            float(self.get_parameter('start_z').value),
        )
        self.end = (
            float(self.get_parameter('end_x').value),
            float(self.get_parameter('end_y').value),
            float(self.get_parameter('end_z').value),
        )

        roll = float(self.get_parameter('roll').value)
        pitch = float(self.get_parameter('pitch').value)
        yaw = float(self.get_parameter('yaw').value)

        self.speed = float(self.get_parameter('speed').value)
        self.ping_pong = bool(
            self.get_parameter('ping_pong').value
        )
        self.update_rate = float(
            self.get_parameter('update_rate').value
        )

        if self.speed <= 0.0:
            raise ValueError('speed must be greater than 0')

        if self.update_rate <= 0.0:
            raise ValueError('update_rate must be greater than 0')

        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        dz = self.end[2] - self.start[2]

        self.distance = math.sqrt(dx * dx + dy * dy + dz * dz)
        if self.distance <= 1e-9:
            raise ValueError('start and end position must differ')

        self.direction = (
            dx / self.distance,
            dy / self.distance,
            dz / self.distance,
        )
        self.orientation = quaternion_from_euler(
            roll,
            pitch,
            yaw,
        )

        self.service_name = (
            f'/world/{self.world_name}/set_pose'
        )
        self.client = self.create_client(
            SetEntityPose,
            self.service_name,
        )

        self.start_sim_time_ns: Optional[int] = None
        self.pending_future = None
        self.last_warning_time = 0.0

        self.timer = self.create_timer(
            1.0 / self.update_rate,
            self.update_marker_pose,
        )

        self.get_logger().info(
            f'Moving "{self.entity_name}" from {self.start} '
            f'to {self.end} at {self.speed:.3f} m/s'
        )
        self.get_logger().info(
            f'ROS service: {self.service_name}'
        )

    def distance_on_path(self, elapsed_seconds: float) -> float:
        traveled = self.speed * elapsed_seconds

        if self.ping_pong:
            cycle_length = 2.0 * self.distance
            cycle_position = traveled % cycle_length

            if cycle_position > self.distance:
                return cycle_length - cycle_position

            return cycle_position

        return min(traveled, self.distance)

    def warn_throttled(self, message: str) -> None:
        now_wall = time.monotonic()
        if now_wall - self.last_warning_time >= 2.0:
            self.last_warning_time = now_wall
            self.get_logger().warning(message)

    def process_previous_request(self) -> bool:
        if self.pending_future is None:
            return True

        if not self.pending_future.done():
            return False

        try:
            response = self.pending_future.result()
            if response is None or not response.success:
                self.warn_throttled(
                    'Gazebo rejected the pose request. Check entity_name.'
                )
        except Exception as error:
            self.warn_throttled(
                f'SetEntityPose call failed: {error}'
            )

        self.pending_future = None
        return True

    def update_marker_pose(self) -> None:
        if not self.process_previous_request():
            return

        if not self.client.service_is_ready():
            self.warn_throttled(
                f'Waiting for ROS service {self.service_name}. '
                'Check ros_gz_bridge and the UserCommands world plugin.'
            )
            return

        now_ns = self.get_clock().now().nanoseconds

        if now_ns <= 0:
            return

        if self.start_sim_time_ns is None:
            self.start_sim_time_ns = now_ns

        elapsed_seconds = (
            now_ns - self.start_sim_time_ns
        ) / 1_000_000_000.0

        traveled = self.distance_on_path(elapsed_seconds)

        request = SetEntityPose.Request()
        request.entity.id = 0
        request.entity.name = self.entity_name
        request.entity.type = Entity.MODEL

        request.pose.position.x = (
            self.start[0] + self.direction[0] * traveled
        )
        request.pose.position.y = (
            self.start[1] + self.direction[1] * traveled
        )
        request.pose.position.z = (
            self.start[2] + self.direction[2] * traveled
        )

        request.pose.orientation.x = self.orientation[0]
        request.pose.orientation.y = self.orientation[1]
        request.pose.orientation.z = self.orientation[2]
        request.pose.orientation.w = self.orientation[3]

        self.pending_future = self.client.call_async(request)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None

    try:
        node = LinearMarkerMover()
        rclpy.spin(node)
    except ValueError as error:
        print(f'linear_marker_mover: {error}')
        raise
    finally:
        if node is not None:
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
