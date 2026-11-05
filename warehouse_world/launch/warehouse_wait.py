#!/usr/bin/env python3
"""Readiness checks for Gazebo Harmonic + ROS 2 Jazzy (no fixed startup sleeps).

Crucial: query /world/<world>/scene/info for models. The `gz model -w ...
--list` variant used previously could fail on this installation even while the
marker was present, deadlocking the warehouse -> marker mover -> TurtleBot
sequence. Scene/info is also the actual API that the user verified working.
"""

import argparse
import re
import subprocess
import sys
import time


def command_output(args, timeout=6.0):
    """Return command stdout when successful; otherwise an empty string."""
    try:
        proc = subprocess.run(args, capture_output=True, text=True,
                              timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return ''
    return proc.stdout if proc.returncode == 0 else ''


def gazebo_state(world):
    """Return (scene_responded, set_pose_available, model_names).

    Use Gazebo Transport itself, not ROS topic discovery or `gz model -w`.
    This is the same scene service that correctly reported marker 8 in Gazebo.
    """
    services = command_output(['gz', 'service', '-l'], timeout=5.0)
    scene_service = f'/world/{world}/scene/info'
    pose_service = f'/world/{world}/set_pose'
    available = {line.strip() for line in services.splitlines()}
    has_scene = scene_service in available
    has_set_pose = pose_service in available
    if not has_scene:
        return False, has_set_pose, set()

    scene = command_output([
        'gz', 'service', '-s', scene_service,
        '--reqtype', 'gz.msgs.Empty',
        '--reptype', 'gz.msgs.Scene',
        '--timeout', '3000',
        '--req', 'unused: true',
    ], timeout=5.0)
    if not scene:
        return False, has_set_pose, set()

    # Gazebo's text-format gz.msgs.Scene contains blocks such as:
    #   model {
    #     name: "aruco_marker_8_moving"
    #     id: 123
    #   }
    # Match *model* names only; do not match nested visuals or links.
    models = set(re.findall(r'\bmodel\s*\{\s*name:\s*"([^"]+)"', scene))
    return True, has_set_pose, models


def wait(stage, world, marker, robot, timeout):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan
    from nav_msgs.msg import Odometry

    rclpy.init()
    node = Node('warehouse_readiness_' + stage.replace('-', '_') + '_' + str(__import__('os').getpid()))
    seen = {'scan': False, 'odom': False}
    subscriptions = []
    if stage == 'robot':
        subscriptions.extend([
            node.create_subscription(
                LaserScan, '/scan', lambda _: seen.__setitem__('scan', True),
                qos_profile_sensor_data),
            node.create_subscription(
                Odometry, '/odom', lambda _: seen.__setitem__('odom', True),
                qos_profile_sensor_data),
        ])

    deadline = time.monotonic() + timeout
    last_transport = -float('inf')
    last_print = -float('inf')
    last_status = ''
    scene_ok, set_pose_ok, marker_ok, robot_ok = False, False, False, False
    try:
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.2)
            now = time.monotonic()
            if now - last_transport >= 2.0:
                scene_ok, set_pose_ok, models = gazebo_state(world)
                marker_ok = marker in models
                robot_ok = robot in models
                last_transport = time.monotonic()

            if stage == 'scene':
                ready = scene_ok and marker_ok and set_pose_ok
                status = (f'Gazebo-Szene: {scene_ok}; Marker {marker}: {marker_ok}; '
                          f'set_pose-Service: {set_pose_ok}')
            elif stage == 'warehouse':
                mover_ok = any(name == 'linear_marker_mover'
                               for name, _ in node.get_node_names_and_namespaces())
                ready = scene_ok and marker_ok and set_pose_ok and mover_ok
                status = (f'Warehouse-Marker: {marker_ok}; Bewegungsnode: {mover_ok}; '
                          f'Gazebo-Szene: {scene_ok}; set_pose: {set_pose_ok}')
            elif stage == 'robot-model':
                ready = scene_ok and robot_ok
                status = f'TurtleBot-Modell in Gazebo-Szene: {robot_ok}; Szene: {scene_ok}'
            else:
                ready = scene_ok and robot_ok and seen['scan'] and seen['odom']
                status = (f'TurtleBot-Modell: {robot_ok}; /scan: {seen["scan"]}; '
                          f'/odom: {seen["odom"]}; Szene: {scene_ok}')

            if ready:
                print(f'[warehouse_ready] OK ({stage}): {status}', flush=True)
                return 0
            if now - last_print >= 5.0 or status != last_status:
                print(f'[warehouse_ready] Warte ({stage}): {status}', flush=True)
                last_status, last_print = status, now
        print(f'[warehouse_ready] TIMEOUT nach {timeout:g}s ({stage}): {last_status}',
              file=sys.stderr, flush=True)
        return 1
    finally:
        subscriptions.clear()
        node.destroy_node()
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['scene', 'warehouse', 'robot-model', 'robot'])
    parser.add_argument('--world', default='warehouse')
    parser.add_argument('--marker', default='aruco_marker_8_moving')
    parser.add_argument('--robot', default='turtlebot3_burger')
    parser.add_argument('--timeout', type=float, default=120.0,
                        help='Maximale Fehlerwartezeit, keine Startverzoegerung')
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('--timeout muss > 0 sein')
    return wait(args.stage, args.world, args.marker, args.robot, args.timeout)


if __name__ == '__main__':
    sys.exit(main())
