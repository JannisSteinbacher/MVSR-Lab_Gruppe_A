#!/usr/bin/env python3
"""Start the original warehouse simulation and spawn a camera-equipped TB3 Burger.

The standard ROBOTIS models in /opt/ros/... are only read, never modified.
This launcher augments the official SDF and URDF in memory for this run.
"""

import atexit
import os
import tempfile
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    SetEnvironmentVariable,
    ExecuteProcess, RegisterEventHandler, EmitEvent, LogInfo,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Values are relative to the official TurtleBot3 Burger base_link (in metres).
CAM_X, CAM_Y, CAM_Z = 0.08, 0.0, 0.20
CAMERA_NAME = 'rgb_camera'


def make_camera_sdf(robot_sdf_path):
    """Clone the stock Gazebo model and add an RGB camera to base_link."""
    root = ET.parse(robot_sdf_path)
    model = root.find('model')
    if model is None:
        raise RuntimeError('The installed TurtleBot3 SDF contains no <model>.')
    base = model.find("./link[@name='base_link']")
    if base is None:
        raise RuntimeError('The installed TurtleBot3 SDF contains no base_link.')

    if base.find("./sensor[@name='rgb_camera']") is not None:
        raise RuntimeError('This TurtleBot3 model already has rgb_camera; check your installed model.')

    # Camera remains a Gazebo sensor and publishes images, but has no
    # additional visible housing and no added collision geometry.
    sensor = ET.SubElement(base, 'sensor', {'name': CAMERA_NAME, 'type': 'camera'})
    ET.SubElement(sensor, 'pose').text = f'{CAM_X} {CAM_Y} {CAM_Z} 0 0 0'
    ET.SubElement(sensor, 'always_on').text = 'true'
    ET.SubElement(sensor, 'update_rate').text = '20'
    ET.SubElement(sensor, 'topic').text = '/camera/image_raw'
    ET.SubElement(sensor, 'gz_frame_id').text = 'camera_optical_frame'
    camera = ET.SubElement(sensor, 'camera')
    ET.SubElement(camera, 'horizontal_fov').text = '1.0472'
    img = ET.SubElement(camera, 'image')
    ET.SubElement(img, 'width').text = '640'
    ET.SubElement(img, 'height').text = '480'
    ET.SubElement(img, 'format').text = 'R8G8B8'
    clip = ET.SubElement(camera, 'clip')
    ET.SubElement(clip, 'near').text = '0.05'
    ET.SubElement(clip, 'far').text = '20.0'
    ET.SubElement(camera, 'camera_info_topic').text = '/camera/camera_info'

    fd, tmp_path = tempfile.mkstemp(prefix='warehouse_tb3_camera_', suffix='.sdf')
    os.close(fd)
    root.write(tmp_path, encoding='utf-8', xml_declaration=True)
    atexit.register(lambda: os.path.isfile(tmp_path) and os.unlink(tmp_path))
    return tmp_path


def make_camera_urdf(robot_urdf_path):
    """Augment stock ROS robot_description with camera and optical TF frames."""
    root = ET.parse(robot_urdf_path).getroot()
    existing = {link.get('name') for link in root.findall('link')}
    if 'base_link' not in existing:
        raise RuntimeError('The official Burger URDF contains no base_link.')
    if 'camera_link' in existing or 'camera_optical_frame' in existing:
        raise RuntimeError('The official Burger URDF already has camera frames.')

    ET.SubElement(root, 'link', {'name': 'camera_link'})
    mount = ET.SubElement(root, 'joint', {'name': 'camera_fixed_joint', 'type': 'fixed'})
    ET.SubElement(mount, 'parent', {'link': 'base_link'})
    ET.SubElement(mount, 'child', {'link': 'camera_link'})
    ET.SubElement(mount, 'origin', {
        'xyz': f'{CAM_X} {CAM_Y} {CAM_Z}', 'rpy': '0 0 0'
    })

    # REP 103: the optical frame uses +Z forward, +X right, +Y down.
    ET.SubElement(root, 'link', {'name': 'camera_optical_frame'})
    optical = ET.SubElement(root, 'joint', {'name': 'camera_optical_joint', 'type': 'fixed'})
    ET.SubElement(optical, 'parent', {'link': 'camera_link'})
    ET.SubElement(optical, 'child', {'link': 'camera_optical_frame'})
    ET.SubElement(optical, 'origin', {
        'xyz': '0 0 0', 'rpy': '-1.57079632679 0 -1.57079632679'
    })
    return ET.tostring(root, encoding='unicode')


def generate_launch_description():
    warehouse_share = get_package_share_directory('warehouse_world')
    tb3_share = get_package_share_directory('turtlebot3_gazebo')

    robot_sdf = os.path.join(tb3_share, 'models', 'turtlebot3_burger', 'model.sdf')
    robot_urdf = os.path.join(tb3_share, 'urdf', 'turtlebot3_burger.urdf')
    for path in (robot_sdf, robot_urdf):
        if not os.path.isfile(path):
            raise FileNotFoundError(f'TurtleBot3 model missing: {path}')

    camera_sdf = make_camera_sdf(robot_sdf)
    camera_urdf = make_camera_urdf(robot_urdf)

    # Existing launch remains responsible for Gazebo + moving ArUco marker.
    original_warehouse = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(warehouse_share, 'launch', 'warehouse_world.launch.py')
        ),
        launch_arguments={
            'world_name': LaunchConfiguration('world_name'),
            'startup_timeout': LaunchConfiguration('startup_timeout'),
        }.items(),
    )

    resources = os.pathsep.join(
        path for path in (
            os.path.join(warehouse_share, 'models'),
            os.path.join(tb3_share, 'models'),
            os.environ.get('GZ_SIM_RESOURCE_PATH', ''),
        ) if path
    )

    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        name='spawn_turtlebot3_burger',
        output='screen',
        arguments=[
            '--world', LaunchConfiguration('world_name'),
            '--file', camera_sdf,
            '--name', 'turtlebot3_burger',
            '-x', LaunchConfiguration('robot_x'),
            '-y', LaunchConfiguration('robot_y'),
            '-z', LaunchConfiguration('robot_z'),
            '-Y', LaunchConfiguration('robot_yaw'),
        ],
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='turtlebot3_robot_state_publisher',
        output='screen',
        parameters=[{'use_sim_time': True, 'robot_description': camera_urdf}],
    )

    # World launch already starts the marker mover and bridges /clock and set_pose.
    # This bridge handles only the robot topics so /clock is not duplicated.
    robot_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='turtlebot3_bridge',
        output='screen',
        arguments=[
            '--ros-args', '-p',
            'config_file:=' + os.path.join(
                warehouse_share, 'launch', 'turtlebot3_burger_bridge.yaml'
            ),
        ],
    )

    image_bridge = Node(
        package='ros_gz_image',
        executable='image_bridge',
        name='turtlebot3_camera_image_bridge',
        arguments=['/camera/image_raw'],
        output='screen',
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', LaunchConfiguration('rviz_config')],
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(LaunchConfiguration('rviz')),
        output='screen',
    )

    # Do not spawn on a fixed timer: wait until the entire original warehouse
    # (including marker 8 AND its motion node) is actually ready.
    readiness_script = os.path.join(warehouse_share, 'launch', 'warehouse_wait.py')
    wait_warehouse = ExecuteProcess(
        cmd=['python3', '-u', readiness_script, 'warehouse',
             '--world', LaunchConfiguration('world_name'),
             '--marker', 'aruco_marker_8_moving',
             '--timeout', LaunchConfiguration('startup_timeout')],
        output='screen', name='wait_warehouse_before_turtlebot',
    )
    wait_robot = ExecuteProcess(
        cmd=['python3', '-u', readiness_script, 'robot-model',
             '--world', LaunchConfiguration('world_name'),
             '--robot', 'turtlebot3_burger',
             '--timeout', LaunchConfiguration('startup_timeout')],
        output='screen', name='wait_turtlebot_model',
    )

    def after_warehouse(event, context):
        if event.returncode == 0:
            return [LogInfo(msg='Warehouse und Marker 8 bereit: starte TurtleBot-ROS-Nodes und Spawn.'),
                    robot_state_publisher, robot_bridge, image_bridge, spawn_robot, rviz]
        return [EmitEvent(event=Shutdown(reason='Warehouse nicht rechtzeitig bereit.'))]

    def after_spawn(event, context):
        if event.returncode == 0:
            return [wait_robot]
        return [EmitEvent(event=Shutdown(reason='TurtleBot-Spawn-Prozess fehlgeschlagen.'))]

    def after_robot(event, context):
        if event.returncode == 0:
            return [LogInfo(msg='TurtleBot im Gazebo-Server bestätigt. Simulation bereit.')]
        return [EmitEvent(event=Shutdown(reason='TurtleBot konnte nicht bestätigt werden.'))]

    return LaunchDescription([
        DeclareLaunchArgument('world_name', default_value='warehouse',
                              description='Must match the <world name> in warehouse.world.'),
        DeclareLaunchArgument('robot_x', default_value='8.5'),
        DeclareLaunchArgument('robot_y', default_value='4.0'),
        DeclareLaunchArgument('robot_z', default_value='0.02'),
        DeclareLaunchArgument('robot_yaw', default_value='3.14159'),
        DeclareLaunchArgument('startup_timeout', default_value='120.0',
                              description='Failure deadline in seconds, not a fixed delay.'),
        DeclareLaunchArgument('rviz', default_value='true',
                              description='Start RViz together with the robot.'),
        DeclareLaunchArgument('rviz_config',
                              default_value=os.path.join(warehouse_share, 'config',
                                                         'turtlebot_camera.rviz')),
        SetEnvironmentVariable(name='GZ_SIM_RESOURCE_PATH', value=resources),
        RegisterEventHandler(OnProcessExit(target_action=wait_warehouse,
                                           on_exit=after_warehouse)),
        RegisterEventHandler(OnProcessExit(target_action=spawn_robot,
                                           on_exit=after_spawn)),
        RegisterEventHandler(OnProcessExit(target_action=wait_robot,
                                           on_exit=after_robot)),
        original_warehouse,
        wait_warehouse,
    ])
