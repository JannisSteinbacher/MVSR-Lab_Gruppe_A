#!/usr/bin/env python3
"""Send one map-frame Nav2 goal: ros2 run warehouse_world nav2_go_to.py X Y [YAW_RAD]."""
import argparse
import math
import sys
import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult

def main():
    parser = argparse.ArgumentParser(description='Send a single Nav2 goal in the map frame.')
    parser.add_argument('x', type=float)
    parser.add_argument('y', type=float)
    parser.add_argument('yaw', type=float, nargs='?', default=0.0, help='radians')
    args = parser.parse_args()
    rclpy.init()
    navigator = BasicNavigator()
    try:
        print('Waiting for Nav2 + AMCL (requires a valid map and initial pose)...', flush=True)
        navigator.waitUntilNav2Active(localizer='amcl')
        goal = PoseStamped()
        goal.header.frame_id = 'map'
        goal.header.stamp = navigator.get_clock().now().to_msg()
        goal.pose.position.x = args.x
        goal.pose.position.y = args.y
        goal.pose.orientation.z = math.sin(args.yaw / 2.0)
        goal.pose.orientation.w = math.cos(args.yaw / 2.0)
        navigator.goToPose(goal)
        while not navigator.isTaskComplete():
            pass
        result = navigator.getResult()
        if result == TaskResult.SUCCEEDED:
            print('Ziel erreicht.')
            return 0
        print('Navigation beendet mit Status:', result, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        navigator.cancelTask()
        return 130
    finally:
        navigator.destroyNode()
        rclpy.shutdown()

if __name__ == '__main__':
    sys.exit(main())
