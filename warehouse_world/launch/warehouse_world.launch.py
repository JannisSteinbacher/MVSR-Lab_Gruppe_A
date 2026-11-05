"""Gazebo warehouse: load marker 8 in the initial scene and then start its mover.

No TimerAction. The source warehouse.world is never edited. A temporary SDF
copy containing the marker is passed to Gazebo so the GUI sees it from the
first scene snapshot, even on slow computers.
"""

import atexit
import os
import tempfile
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
    LogInfo, OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable,
    EmitEvent,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def make_world_with_marker(world_file, world_name, marker_file, marker_name, pose):
    """Return temporary world SDF path; marker becomes an initial world entity."""
    if not os.path.isfile(world_file):
        raise RuntimeError(f'Warehouse-World nicht gefunden: {world_file}')
    if not os.path.isfile(marker_file):
        raise RuntimeError(f'Marker-SDF nicht gefunden: {marker_file}')
    root = ET.parse(world_file).getroot()
    world = next((w for w in root.findall('world') if w.get('name') == world_name), None)
    if world is None:
        raise RuntimeError(f'World-Name {world_name!r} fehlt in {world_file}')
    if any(m.get('name') == marker_name for m in world.findall('model')) or any(
        include.findtext('name') == marker_name for include in world.findall('include')
    ):
        raise RuntimeError(f'Marker {marker_name} steht bereits in der World; doppelter Name.')

    # SDF <include> is resolved before Gazebo sends the initial scene to the GUI.
    # It also allows Gazebo to read the marker's own SDF 1.9 unchanged, even
    # though the original warehouse.world uses SDF 1.6.
    marker_directory = os.path.dirname(os.path.abspath(marker_file))
    include = ET.SubElement(world, 'include')
    ET.SubElement(include, 'uri').text = 'model://' + os.path.basename(marker_directory)
    ET.SubElement(include, 'name').text = marker_name
    ET.SubElement(include, 'pose').text = ' '.join(str(p) for p in pose)

    fd, temp_world = tempfile.mkstemp(prefix='warehouse_initial_marker_', suffix='.sdf')
    with os.fdopen(fd, 'wb') as handle:
        ET.ElementTree(root).write(handle, encoding='utf-8', xml_declaration=True)
    atexit.register(lambda: os.path.isfile(temp_world) and os.unlink(temp_world))
    return temp_world


def configure(context):
    share = get_package_share_directory('warehouse_world')
    ros_gz = get_package_share_directory('ros_gz_sim')
    arg = lambda name: LaunchConfiguration(name).perform(context)
    world_name = arg('world_name')
    marker_name = arg('entity_name')
    pose = [arg(name) for name in (
        'start_x', 'start_y', 'start_z', 'roll', 'pitch', 'yaw'
    )]
    temporary_world = make_world_with_marker(
        arg('world'), world_name, arg('marker_sdf'), marker_name, pose
    )

    resource_path = os.pathsep.join(filter(None, [
        os.path.join(share, 'models'),
        os.path.dirname(os.path.dirname(os.path.abspath(arg('marker_sdf')))),
        os.path.dirname(os.path.abspath(arg('world'))),
        context.environment.get('GZ_SIM_RESOURCE_PATH', os.environ.get('GZ_SIM_RESOURCE_PATH', '')),
    ]))
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(ros_gz, 'launch', 'gz_sim.launch.py')),
        launch_arguments={
            'gz_args': f'-r -v {arg("verbosity")} {temporary_world}',
        }.items(),
    )
    bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge',
        name='warehouse_gz_bridge', output='screen',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            f'/world/{world_name}/set_pose@ros_gz_interfaces/srv/SetEntityPose',
        ],
    )
    mover = Node(
        package='warehouse_world', executable='linear_marker_mover.py',
        name='linear_marker_mover', output='screen',
        parameters=[{
            'use_sim_time': True,
            'world_name': world_name,
            'entity_name': marker_name,
            **{key: ParameterValue(LaunchConfiguration(key), value_type=float)
               for key in ('start_x', 'start_y', 'start_z', 'end_x', 'end_y', 'end_z',
                           'roll', 'pitch', 'yaw', 'speed', 'update_rate')},
            'ping_pong': ParameterValue(LaunchConfiguration('ping_pong'), value_type=bool),
        }],
    )
    wait_scene = ExecuteProcess(
        cmd=['python3', '-u', os.path.join(share, 'launch', 'warehouse_wait.py'),
             'scene', '--world', world_name, '--marker', marker_name,
             '--timeout', arg('startup_timeout')],
        output='screen', name='wait_warehouse_scene',
    )

    def after_scene(event, context):
        if event.returncode == 0:
            return [LogInfo(msg='Warehouse inklusive Marker 8 bereit: starte Bewegungsnode.'), mover]
        return [EmitEvent(event=Shutdown(reason='Warehouse-Szene/Marker nicht bereit.'))]

    return [
        SetEnvironmentVariable(name='GZ_SIM_RESOURCE_PATH', value=resource_path),
        RegisterEventHandler(OnProcessExit(target_action=wait_scene, on_exit=after_scene)),
        gazebo,
        bridge,
        wait_scene,
    ]


def generate_launch_description():
    share = get_package_share_directory('warehouse_world')
    args = [
        DeclareLaunchArgument('world', default_value=os.path.join(share, 'worlds', 'warehouse.world')),
        DeclareLaunchArgument('world_name', default_value='warehouse'),
        DeclareLaunchArgument('verbosity', default_value='4'),
        DeclareLaunchArgument('marker_sdf', default_value=os.path.join(
            share, 'models', 'aruco_marker_8_moving', 'model.sdf')),
        DeclareLaunchArgument('entity_name', default_value='aruco_marker_8_moving'),
        DeclareLaunchArgument('start_x', default_value='-0.5'),
        DeclareLaunchArgument('start_y', default_value='-8.0'),
        DeclareLaunchArgument('start_z', default_value='1.0'),
        DeclareLaunchArgument('end_x', default_value='1.5'),
        DeclareLaunchArgument('end_y', default_value='-8.0'),
        DeclareLaunchArgument('end_z', default_value='1.0'),
        DeclareLaunchArgument('roll', default_value='0.0'),
        DeclareLaunchArgument('pitch', default_value='0.0'),
        DeclareLaunchArgument('yaw', default_value='1.57'),
        DeclareLaunchArgument('speed', default_value='0.5'),
        DeclareLaunchArgument('ping_pong', default_value='true'),
        DeclareLaunchArgument('update_rate', default_value='20.0'),
        DeclareLaunchArgument('startup_timeout', default_value='120.0',
                              description='Max. Wartezeit auf Gazebo, keine Startverzögerung.'),
        OpaqueFunction(function=configure),
    ]
    return LaunchDescription(args)
