#!/usr/bin/env python3
"""Warehouse + camera Burger + SLAM Toolbox; a map file is NOT required."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, ExecuteProcess,
                            RegisterEventHandler, EmitEvent, LogInfo)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

def generate_launch_description():
    share = get_package_share_directory('warehouse_world')
    slam = get_package_share_directory('slam_toolbox')
    pose_args = ('robot_x', 'robot_y', 'robot_z', 'robot_yaw')
    robot = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'warehouse_with_turtlebot.launch.py')),
        launch_arguments={**{key: LaunchConfiguration(key) for key in pose_args},
                          'startup_timeout': LaunchConfiguration('startup_timeout')}.items(),
    )
    mapper = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(slam, 'launch', 'online_async_launch.py')),
        launch_arguments={
            'use_sim_time': 'true',
            'slam_params_file': os.path.join(share, 'config', 'warehouse_slam.yaml'),
        }.items(),
    )
    wait_robot = ExecuteProcess(
        cmd=['python3', '-u', os.path.join(share, 'launch', 'warehouse_wait.py'),
             'robot', '--world', 'warehouse', '--robot', 'turtlebot3_burger',
             '--timeout', LaunchConfiguration('startup_timeout')],
        output='screen', name='wait_robot_sensors_before_slam',
    )

    def after_robot_ready(event, context):
        if event.returncode == 0:
            return [LogInfo(msg='TurtleBot, /scan und /odom bereit: starte SLAM Toolbox.'),
                    mapper]
        return [EmitEvent(event=Shutdown(reason='TurtleBot-Sensoren nicht bereit fuer SLAM.'))]

    return LaunchDescription([
        DeclareLaunchArgument('robot_x', default_value='0.0'),
        DeclareLaunchArgument('robot_y', default_value='-4.0'),
        DeclareLaunchArgument('robot_z', default_value='0.02'),
        DeclareLaunchArgument('robot_yaw', default_value='0.0'),
        DeclareLaunchArgument('startup_timeout', default_value='120.0',
                              description='Maximale Wartezeit, keine feste Verzoegerung.'),
        RegisterEventHandler(OnProcessExit(target_action=wait_robot,
                                           on_exit=after_robot_ready)),
        robot,
        wait_robot,
    ])
