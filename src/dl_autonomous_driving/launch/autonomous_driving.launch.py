"""
Start simulation, person detection, lane following and person_stop.

    ros2 launch dl_autonomous_driving autonomous_driving.launch.py
    ros2 launch dl_autonomous_driving autonomous_driving.launch.py drive:=false
    ros2 launch dl_autonomous_driving autonomous_driving.launch.py --show-args

Includes, unchanged:
    dl_autonomous_driving/person_detection.launch.py  (sim, person_detector)
    yellow_line_unet/spur_folgen.launch.py            (detect, spur_folgen)

The lane follower's /cmd_vel is remapped to /cmd_vel_lane; person_stop
limits its speed at crossings and sends /cmd_vel (crossing_fsm.py). Its
parameters: config/map_of_dynamics.yaml (map, tracker, camera) and
config/person_stop.yaml (crossings).

rqt_image_view windows:
    show_status      camera with boxes, STOP/DRIVE and state
    show_lane_debug  lane follower: skeleton, path, junction exits

Every argument of the included files can be set here (e.g. v_max:=0.15,
seed:=42); launch arguments are passed through to includes.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, GroupAction,
                            IncludeLaunchDescription)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetRemap
from launch_ros.parameter_descriptions import ParameterValue

LANE_CMD_TOPIC = '/cmd_vel_lane'


def include(package, launch_file, **arguments):
    """Include a launch file from another package's share/launch directory."""
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory(package), 'launch', launch_file)),
        launch_arguments=arguments.items())


def generate_launch_description():
    """Build the launch description."""
    share = get_package_share_directory('dl_autonomous_driving')
    # The status viewer below replaces the detector's own debug viewer.
    person_detection = include('dl_autonomous_driving',
                               'person_detection.launch.py',
                               show_debug='false')

    # SetRemap only applies inside this group, i.e. to detect + spur_folgen.
    lane_following = GroupAction([
        SetRemap(src='/cmd_vel', dst=LANE_CMD_TOPIC),
        include('yellow_line_unet', 'spur_folgen.launch.py'),
    ])

    person_stop = Node(
        package='dl_autonomous_driving',
        executable='person_stop',
        name='person_stop',
        output='screen',
        parameters=[LaunchConfiguration('mod_params_file'),
                    LaunchConfiguration('stop_params_file'),
                    {'use_sim_time': True,
                     'cmd_in_topic': LANE_CMD_TOPIC,
                     'cmd_out_topic': '/cmd_vel',
                     'mod.load_on_start': ParameterValue(
                         LaunchConfiguration('load_map'), value_type=bool)}],
    )

    status_viewer = Node(
        package='rqt_image_view',
        executable='rqt_image_view',
        name='person_stop_viewer',
        arguments=['/person_stop/status_image'],
        condition=IfCondition(LaunchConfiguration('show_status')),
    )

    lane_viewer = Node(
        package='rqt_image_view',
        executable='rqt_image_view',
        name='lane_birdseye_viewer',
        arguments=['/lane/birdseye'],
        condition=IfCondition(LaunchConfiguration('show_lane_debug')),
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'mod_params_file',
            default_value=os.path.join(share, 'config',
                                       'map_of_dynamics.yaml'),
            description='Map of dynamics, tracker and camera parameters'),
        DeclareLaunchArgument(
            'stop_params_file',
            default_value=os.path.join(share, 'config', 'person_stop.yaml'),
            description='Parameters of person_stop (crossings)'),
        DeclareLaunchArgument(
            'load_map', default_value='false',
            description='Continue with the stored map of dynamics (only '
                        'valid from the same spawn pose)'),
        DeclareLaunchArgument('show_status', default_value='true',
                              description='Camera with STOP/DRIVE and state'),
        DeclareLaunchArgument(
            'show_lane_debug', default_value='true',
            description="Show the lane follower's bird's-eye view"),
        person_detection,
        lane_following,
        person_stop,
        status_viewer,
        lane_viewer,
    ])
