"""
Start the warehouse simulation together with the person detector.

Launch arguments (default in brackets):
    start_sim   [true]   also start Gazebo + TurtleBot (warehouse_world)
    show_debug  [true]   open rqt_image_view on the annotated debug image
    params_file          parameter file of the person detector
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Build the launch description."""
    package_share = get_package_share_directory('dl_autonomous_driving')
    warehouse_share = get_package_share_directory('warehouse_world')

    simulation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            warehouse_share, 'launch', 'warehouse_with_turtlebot.launch.py')),
        condition=IfCondition(LaunchConfiguration('start_sim')),
    )

    person_detector = Node(
        package='dl_autonomous_driving',
        executable='person_detector',
        name='person_detector',
        output='screen',
        parameters=[LaunchConfiguration('params_file'),
                    {'use_sim_time': True}],
    )

    debug_viewer = Node(
        package='rqt_image_view',
        executable='rqt_image_view',
        name='person_detector_viewer',
        arguments=['/person_detector/debug_image'],
        condition=IfCondition(LaunchConfiguration('show_debug')),
    )

    return LaunchDescription([
        DeclareLaunchArgument('start_sim', default_value='true'),
        DeclareLaunchArgument('show_debug', default_value='true'),
        DeclareLaunchArgument(
            'params_file',
            default_value=os.path.join(package_share, 'config',
                                       'person_detector.yaml')),
        simulation,
        person_detector,
        debug_viewer,
    ])
