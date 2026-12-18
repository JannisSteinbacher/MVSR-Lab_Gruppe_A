"""
Start person detection (incl. simulation), lane following and person stop.

    ros2 launch dl_autonomous_driving autonomous_driving.launch.py
    ros2 launch dl_autonomous_driving autonomous_driving.launch.py drive:=false
    ros2 launch dl_autonomous_driving autonomous_driving.launch.py --show-args

Includes, unchanged:
    dl_autonomous_driving/person_detection.launch.py  (sim, person_detector)
    yellow_line_unet/spur_folgen.launch.py            (detect, spur_folgen)

The lane follower's /cmd_vel is remapped to /cmd_vel_lane. person_stop
(parameters: config/person_stop.yaml) plans the speed along the lane
follower's path /lane/path so that predicted persons are passed before or
after them; a short corridor ahead of the robot stops it at once.
At the stairs, person_stop also holds in front of the walker's line until
person_at_stairs reports the walker at the stairs (stairs:=false switches
this off).

Three rqt_image_view windows:
    show_status        camera with boxes, STOP/DRIVE label and a bird's-eye
                       view of corridor and tracks
    show_stairs_debug  person_at_stairs: zones, stairs box, state
    show_lane_debug    lane follower: skeleton, path, junction exits

Every argument of both included files can be set here (e.g. v_max:=0.15,
seed:=42); launch arguments are passed through to includes.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, GroupAction,
                            IncludeLaunchDescription)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node, SetRemap

LANE_CMD_TOPIC = '/cmd_vel_lane'


def include(package, launch_file, **arguments):
    """Include a launch file from another package's share/launch directory."""
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory(package), 'launch', launch_file)),
        launch_arguments=arguments.items())


def generate_launch_description():
    """Build the launch description."""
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
        parameters=[LaunchConfiguration('stop_params_file'),
                    {'use_sim_time': True,
                     'cmd_in_topic': LANE_CMD_TOPIC,
                     'cmd_out_topic': '/cmd_vel'}],
    )

    # Special case at the stairs: without this node person_stop never holds
    # for the stairs walker and behaves as before.
    person_at_stairs = Node(
        package='dl_autonomous_driving',
        executable='person_at_stairs',
        name='person_at_stairs',
        output='screen',
        parameters=[LaunchConfiguration('stairs_params_file'),
                    {'use_sim_time': True}],
        condition=IfCondition(LaunchConfiguration('stairs')),
    )

    status_viewer = Node(
        package='rqt_image_view',
        executable='rqt_image_view',
        name='person_stop_viewer',
        arguments=['/person_stop/status_image'],
        condition=IfCondition(LaunchConfiguration('show_status')),
    )

    # Debug view of person_at_stairs (zones, stairs box, state); only useful
    # while that node runs. The image is rendered only while subscribed.
    stairs_viewer = Node(
        package='rqt_image_view',
        executable='rqt_image_view',
        name='person_at_stairs_viewer',
        arguments=['/person_at_stairs/debug_image'],
        condition=IfCondition(PythonExpression([
            "'", LaunchConfiguration('stairs'), "'.lower() == 'true' and '",
            LaunchConfiguration('show_stairs_debug'), "'.lower() == 'true'"])),
    )

    # Bird's-eye view of the lane follower: skeleton, detected and stored
    # path, junction exits, dead end.
    lane_viewer = Node(
        package='rqt_image_view',
        executable='rqt_image_view',
        name='lane_birdseye_viewer',
        arguments=['/lane/birdseye'],
        condition=IfCondition(LaunchConfiguration('show_lane_debug')),
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'stop_params_file',
            default_value=os.path.join(
                get_package_share_directory('dl_autonomous_driving'),
                'config', 'person_stop.yaml'),
            description='Parameters of person_stop (corridor, tracker)'),
        DeclareLaunchArgument('show_status', default_value='true',
                              description='Show camera with STOP/DRIVE label'),
        DeclareLaunchArgument(
            'show_stairs_debug', default_value='true',
            description='Show the person_at_stairs debug image'),
        DeclareLaunchArgument(
            'show_lane_debug', default_value='true',
            description="Show the lane follower's bird's-eye view"),
        DeclareLaunchArgument(
            'stairs', default_value='true',
            description='Wait at the stairs until the walker is there'),
        DeclareLaunchArgument(
            'stairs_params_file',
            default_value=os.path.join(
                get_package_share_directory('dl_autonomous_driving'),
                'config', 'person_at_stairs.yaml'),
            description='Parameters of person_at_stairs (stairs model)'),
        person_detection,
        lane_following,
        person_stop,
        person_at_stairs,
        status_viewer,
        stairs_viewer,
        lane_viewer,
    ])
