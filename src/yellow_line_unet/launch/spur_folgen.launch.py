#!/usr/bin/env python3
"""Linienerkennung (detect) und Spurfolge (spur_folgen) zusammen starten.

  ros2 launch yellow_line_unet spur_folgen.launch.py
  ros2 launch yellow_line_unet spur_folgen.launch.py drive:=false         # nur anschauen
  ros2 launch yellow_line_unet spur_folgen.launch.py seed:=42 v_max:=0.15
  ros2 launch yellow_line_unet spur_folgen.launch.py --show-args          # alle Parameter

Die Standardwerte unten sind dieselben wie in spur_folgen.py bzw. detect_node.py.
Wird dort ein Standardwert geändert, hier mitändern, sonst gilt der Wert von hier.
Mit der conda-Umgebung "unet" starten (detect braucht PyTorch).
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# Name: (Standardwert, Typ, Beschreibung)
SPUR_FOLGEN = {
    # Kamera / Draufsicht
    'cam_height': (0.21, float, 'Kamerahöhe über dem Boden (m)'),
    'cam_pitch': (0.0, float, 'Neigung der Kamera nach unten (rad)'),
    'hfov': (1.0472, float, 'Horizontaler Öffnungswinkel (rad)'),
    'x_min': (0.5, float, 'Draufsicht: nächster Punkt vor der Kamera (m)'),
    'x_max': (3.0, float, 'Draufsicht: weitester Punkt vor der Kamera (m)'),
    'y_range': (1.5, float, 'Draufsicht: Breite je Seite (m)'),
    'px_per_m': (100, int, 'Draufsicht: Auflösung (Pixel pro m)'),
    'cam_x': (0.08, float, 'Kamera vor base_link (m)'),
    'min_radius': (0.39, float, 'Halbe Mindest-Spurbreite (m)'),
    # Fahren
    'drive': (True, bool, 'false: kein /cmd_vel, nur Debug-Bild'),
    'v_max': (0.22, float, 'Höchstgeschwindigkeit (m/s, Burger max. 0.22)'),
    'w_max': (1.5, float, 'Max. Drehrate (rad/s)'),
    'w_turn': (0.8, float, 'Drehrate beim Drehen auf der Stelle (rad/s)'),
    'lookahead': (0.8, float, 'Pure-Pursuit-Vorausschau ab base_link (m)'),
    'slowdown': (0.5, float, 'Je größer, desto langsamer in Kurven'),
    'smoothing': (0.6, float, 'Krümmungsfilter: 0 = aus, gegen 1 = stark'),
    'acc': (0.5, float, 'Max. Beschleunigung/Bremsung (m/s²)'),
    'smooth_path': (0.15, float, 'Weg über so viele m glätten'),
    'lost_timeout': (0.7, float, 'So viele s ohne Maske -> anhalten'),
    # Kreuzung
    'confirm': (4, int, 'Kreuzung in so vielen ...'),
    'confirm_window': (6, int, '... der letzten Bilder sehen, dann gilt sie als bestätigt'),
    'exit_drive': (0.5, float, 'So viele m hinter dem Mittelpunkt wieder FOLGEN'),
    'choose_dist': (0.5, float, 'So weit vor dem Mittelpunkt den Ausgang wählen (m)'),
    'turn_in_place': (100.0, float, 'Ausgang spitzer als so viele Grad: anhalten und drehen'),
    'seed': (-1, int, 'Zufallswahl an Kreuzungen; < 0: zufällig, sonst reproduzierbar'),
    # Wand (Sackgasse)
    'wall': (True, bool, 'false: keine Wand-Erkennung'),
    'wall_width': (1.3, float, 'Linien je so weit links/rechts der Mitte suchen (m)'),
    'wall_tol': (0.3, float, 'Linienenden höchstens so weit versetzt (m)'),
    'wall_look': (2.0, float, 'Hinter den Enden so weit keine Linie, > Spurbreite (m)'),
    'wall_time': (1.0, float, 'Mind. so lange (s) vermuten, dann gilt es als Wand'),
    'wall_stop': (0.3, float, 'So weit vor den Linienenden um 180° drehen (m)'),
    # Topics (Maske/Overlay kommen fest von detect)
    'odom_topic': ('/odom', str, 'Odometrie-Topic'),
}

DETECT = {
    'image_topic': ('/camera/image_raw', str, 'Kamerabild-Topic'),
    'camera_info_topic': ('/camera/camera_info', str, 'CameraInfo-Topic (wird weitergeleitet)'),
    'threshold': (0.5, float, 'Ab dieser Wahrscheinlichkeit zählt ein Pixel als Linie'),
    'pfeiler': (True, bool, 'Säulen, die eine Linie berühren, als Linie ausgeben'),
}


def declare(table):
    return [DeclareLaunchArgument(name, description=desc,
                                  default_value=str(d).lower() if t is bool else str(d))
            for name, (d, t, desc) in table.items()]


def params(table):
    # value_type: "v_max:=1" wird zu 1.0 (float), sonst lehnt der Node den Typ ab.
    return {name: ParameterValue(LaunchConfiguration(name), value_type=t)
            for name, (_, t, _) in table.items()}


def generate_launch_description():
    return LaunchDescription([
        *declare(DETECT),
        *declare(SPUR_FOLGEN),
        Node(package='yellow_line_unet', executable='detect', output='screen',
             parameters=[params(DETECT)]),
        Node(package='yellow_line_unet', executable='spur_folgen', output='screen',
             parameters=[params(SPUR_FOLGEN)]),
    ])
