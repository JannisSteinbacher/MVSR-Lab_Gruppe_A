"""
Start the full system, measure one run and stop everything afterwards.

    ros2 launch driving_evaluation evaluate.launch.py seed:=1

Every argument of autonomous_driving.launch.py can be set here too (e.g.
v_max:=0.15). The results are described in evaluator_node.py.
"""

import os
import time

from ament_index_python.packages import get_package_share_directory
from gz.transport13 import Node as GazeboNode
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent,
                            IncludeLaunchDescription, OpaqueFunction,
                            RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def refuse_second_gazebo(context):
    """Stop if a Gazebo server is already running: poses would get mixed."""
    if LaunchConfiguration('start_sim').perform(context) != 'true':
        return
    node = GazeboNode()
    time.sleep(1.5)     # discovery of running servers
    if any(topic.startswith('/world/') for topic in node.topic_list()):
        raise RuntimeError('Gazebo is already running. Close it first '
                           '(pkill -f "gz sim").')


def generate_launch_description():
    """Build the launch description."""
    system = IncludeLaunchDescription(PythonLaunchDescriptionSource(
        os.path.join(get_package_share_directory('dl_autonomous_driving'),
                     'launch', 'autonomous_driving.launch.py')))

    evaluator = Node(
        package='driving_evaluation',
        executable='evaluator',
        name='evaluator',
        output='screen',
        parameters=[{
            'seed': ParameterValue(LaunchConfiguration('seed'),
                                   value_type=int),
            'duration': ParameterValue(LaunchConfiguration('duration'),
                                       value_type=float),
            'output_dir': LaunchConfiguration('output_dir'),
            'config_file': LaunchConfiguration('evaluation_file'),
            'stop_simulation': ParameterValue(
                LaunchConfiguration('start_sim'), value_type=bool)}],
    )

    return LaunchDescription([
        DeclareLaunchArgument('seed', default_value='1',
                              description='Junction choices of the run'),
        DeclareLaunchArgument(
            'duration', default_value='600.0',
            description='Longest run (s of simulation time)'),
        DeclareLaunchArgument(
            'output_dir', default_value='evaluation_results',
            description='Results folder, relative to the current folder'),
        DeclareLaunchArgument(
            'evaluation_file',
            default_value=os.path.join(
                get_package_share_directory('driving_evaluation'), 'config',
                'evaluation.yaml'),
            description='Success criteria and course'),
        DeclareLaunchArgument('start_sim', default_value='true',
                              description='false: use a running simulation'),
        OpaqueFunction(function=refuse_second_gazebo),
        RegisterEventHandler(OnProcessExit(
            target_action=evaluator,
            on_exit=[EmitEvent(event=Shutdown(reason='run finished'))])),
        evaluator,
        system,
    ])
