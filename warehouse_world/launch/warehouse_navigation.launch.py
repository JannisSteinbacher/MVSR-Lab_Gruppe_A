#!/usr/bin/env python3
"""Warehouse + invisible RGB sensor + TurtleBot3 Burger + map server + AMCL + Nav2.

Uses the installed ROS 2 Jazzy Nav2 defaults, merged with our project overrides.
Refuses to start without a valid map, rather than starting broken Nav2 nodes.
"""
import atexit
import os
import tempfile
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            OpaqueFunction, ExecuteProcess, RegisterEventHandler,
                            EmitEvent, LogInfo)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

def deep_merge(dst, updates):
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            deep_merge(dst[key], value)
        else:
            dst[key] = value

def setup(context, *args, **kwargs):
    share = get_package_share_directory('warehouse_world')
    nav2_share = get_package_share_directory('nav2_bringup')
    map_path = os.path.abspath(os.path.expanduser(LaunchConfiguration('map').perform(context)))
    if not os.path.isfile(map_path):
        raise RuntimeError(
            'Warehouse-Karte fehlt: ' + map_path + '\n'
            'Zuerst warehouse_mapping.launch.py starten und die Karte mit\n'
            'ros2 run nav2_map_server map_saver_cli -f ~/ROS2/ros2_ws/src/warehouse_world/maps/warehouse_map speichern.'
        )
    with open(map_path, encoding='utf8') as handle:
        map_yaml = yaml.safe_load(handle)
    if not isinstance(map_yaml, dict) or not map_yaml.get('image'):
        raise RuntimeError('Ungueltige Karten-YAML: image-Eintrag fehlt in ' + map_path)
    image_file = os.path.expanduser(str(map_yaml['image']))
    if not os.path.isabs(image_file):
        image_file = os.path.join(os.path.dirname(map_path), image_file)
    if not os.path.isfile(image_file):
        raise RuntimeError('Kartenbild fehlt: ' + image_file)

    stock_path = os.path.join(nav2_share, 'params', 'nav2_params.yaml')
    ours_path = os.path.join(share, 'config', 'warehouse_nav_overrides.yaml')
    with open(stock_path, encoding='utf8') as handle:
        params = yaml.safe_load(handle)
    with open(ours_path, encoding='utf8') as handle:
        overrides = yaml.safe_load(handle)
    if not isinstance(params, dict) or not isinstance(overrides, dict):
        raise RuntimeError('Nav2 YAML Parameterdateien sind ungueltig.')
    deep_merge(params, overrides)
    amcl = params.setdefault('amcl', {}).setdefault('ros__parameters', {})
    # Defaults assume the map starts at the robot's original SLAM position.
    # Adjust via launch arguments or use RViz 2D Pose Estimate after startup.
    amcl['set_initial_pose'] = True
    amcl['initial_pose'] = {
        'x': float(LaunchConfiguration('initial_x').perform(context)),
        'y': float(LaunchConfiguration('initial_y').perform(context)),
        'z': 0.0,
        'yaw': float(LaunchConfiguration('initial_yaw').perform(context)),
    }
    fd, generated = tempfile.mkstemp(prefix='warehouse_nav2_', suffix='.yaml')
    with os.fdopen(fd, 'w', encoding='utf8') as handle:
        yaml.safe_dump(params, handle, sort_keys=False)
    atexit.register(lambda: os.path.isfile(generated) and os.unlink(generated))
    pose_args = ('robot_x', 'robot_y', 'robot_z', 'robot_yaw')
    robot = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'warehouse_with_turtlebot.launch.py')),
        launch_arguments={**{key: LaunchConfiguration(key) for key in pose_args},
                          'startup_timeout': LaunchConfiguration('startup_timeout')}.items(),
    )
    nav = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(nav2_share, 'launch', 'bringup_launch.py')),
        launch_arguments={
            'map': map_path,
            'params_file': generated,
            'use_sim_time': 'true',
            'autostart': 'true',
            'slam': 'False',
            'use_composition': 'False',
        }.items(),
    )
    wait_robot = ExecuteProcess(
        cmd=['python3', '-u', os.path.join(share, 'launch', 'warehouse_wait.py'),
             'robot', '--world', 'warehouse', '--robot', 'turtlebot3_burger',
             '--timeout', LaunchConfiguration('startup_timeout')],
        output='screen', name='wait_robot_sensors_before_nav2',
    )

    def after_robot_ready(event, context):
        if event.returncode == 0:
            return [LogInfo(msg='TurtleBot, /scan und /odom bereit: starte Nav2 + AMCL.'),
                    nav]
        return [EmitEvent(event=Shutdown(reason='TurtleBot-Sensoren nicht bereit fuer Nav2.'))]

    return [RegisterEventHandler(OnProcessExit(target_action=wait_robot,
                                              on_exit=after_robot_ready)),
            robot, wait_robot]


def generate_launch_description():
    share = get_package_share_directory('warehouse_world')
    return LaunchDescription([
        DeclareLaunchArgument('map', default_value=os.path.join(share, 'maps', 'warehouse_map.yaml')),
        DeclareLaunchArgument('robot_x', default_value='0.0'),
        DeclareLaunchArgument('robot_y', default_value='-4.0'),
        DeclareLaunchArgument('robot_z', default_value='0.02'),
        DeclareLaunchArgument('robot_yaw', default_value='0.0'),
        DeclareLaunchArgument('initial_x', default_value='0.0'),
        DeclareLaunchArgument('initial_y', default_value='0.0'),
        DeclareLaunchArgument('initial_yaw', default_value='0.0'),
        DeclareLaunchArgument('startup_timeout', default_value='120.0',
                              description='Maximale Wartezeit, keine feste Verzoegerung.'),
        OpaqueFunction(function=setup),
    ])
