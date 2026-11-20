"""Start YOLO person detection and monocular distance estimation together.

ros2 launch yolo_detector yolo.launch.py
ros2 launch yolo_detector yolo.launch.py model_path:=yolo11s-pose.pt conf:=0.4
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

MODEL_PATH = os.path.join(get_package_share_directory('yolo_detector'), 'models', 'yolo11n.pt')

ARGS = {
    'image_topic': ('/camera/image_raw', 'Camera image topic'),
    'camera_info_topic': ('/camera/camera_info', 'Camera info topic'),
    'model_path': (MODEL_PATH, 'YOLO weights (.pt path or official model name)'),
    'classes': ('person', 'Comma-separated class names, empty = all'),
    'conf': ('0.25', 'Confidence threshold'),
    'person_height': ('1.70', 'Assumed person height [m]'),
    'camera_height': ('0.21', 'Camera height above ground [m]'),
}


def generate_launch_description():
    cfg = {k: LaunchConfiguration(k) for k in ARGS}
    return LaunchDescription([
        *[DeclareLaunchArgument(k, default_value=d, description=h) for k, (d, h) in ARGS.items()],
        Node(
            package='yolo_detector', executable='detect', name='yolo_detector', output='screen',
            parameters=[{
                'image_topic': cfg['image_topic'],
                'camera_info_topic': cfg['camera_info_topic'],
                'model_path': cfg['model_path'],
                'classes': ParameterValue(cfg['classes'], value_type=str),
                'conf': ParameterValue(cfg['conf'], value_type=float),
            }],
        ),
        Node(
            package='yolo_detector', executable='distance', name='person_distance', output='screen',
            parameters=[{
                'person_height': ParameterValue(cfg['person_height'], value_type=float),
                'camera_height': ParameterValue(cfg['camera_height'], value_type=float),
            }],
        ),
    ])
