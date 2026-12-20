# Warehouse World mit TurtleBot3

ROS-2-Paket `warehouse_world` für **Ubuntu 24.04**, **ROS 2 Jazzy** und **Gazebo Harmonic**.

Die Simulation enthält eine Lagerhalle mit ArUco-Markern und animierten Personen sowie einen beweglichen ArUco-Marker 8. Optional wird ein **TurtleBot3 Burger** mit LiDAR, Odometrie und einer simulierten, äußerlich unsichtbaren RGB-Kamera gestartet.

## 1. Installation auf einem frischen Rechner

Zuerst das **offizielle ROS-2-Jazzy-Apt-Repository** für Ubuntu 24.04 einrichten: [ROS 2 Jazzy – Ubuntu Installation](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html). Danach ROS 2 und alle benötigten Pakete installieren:

```bash
sudo apt update
sudo apt install -y unzip ros-jazzy-desktop ros-dev-tools \
  ros-jazzy-ros-gz ros-jazzy-ros-gz-image \
  ros-jazzy-turtlebot3-gazebo ros-jazzy-turtlebot3-teleop \
  ros-jazzy-robot-state-publisher \
  ros-jazzy-navigation2 ros-jazzy-nav2-bringup \
  ros-jazzy-nav2-simple-commander ros-jazzy-slam-toolbox \
  ros-jazzy-rviz2 ros-jazzy-rqt-image-view \
  python3-yaml python3-opencv python3-numpy
```

Das Projekt-ZIP im Workspace entpacken. Den ZIP-Dateinamen gegebenenfalls anpassen:

```bash
mkdir -p ~/ROS2/ros2_ws/src
cd ~/ROS2/ros2_ws/src
unzip ~/Downloads/warehouse_world_aktuell.zip
```

Danach müssen die Dateien unter `~/ROS2/ros2_ws/src/warehouse_world/` liegen. Keine zweite Paketkopie im gleichen Workspace ablegen.

Abhängigkeiten über `rosdep` installieren und Paket bauen:

```bash
source /opt/ros/jazzy/setup.bash

# Nur einmal pro Rechner notwendig:
if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then
  sudo rosdep init
fi
rosdep update

cd ~/ROS2/ros2_ws
rosdep install --from-paths src --ignore-src --rosdistro jazzy -y
colcon build --symlink-install --packages-select warehouse_world
source install/setup.bash
```

**In jedem neuen Terminal** vor ROS-Befehlen ausführen:

```bash
source /opt/ros/jazzy/setup.bash
source ~/ROS2/ros2_ws/install/setup.bash
```

## 2. Das richtige Launchfile wählen

| Launchfile | Zweck |
| --- | --- |
| `warehouse_world.launch.py` | Nur Warehouse-Simulation mit beweglichem Marker 8 |
| `warehouse_with_turtlebot.launch.py` | Warehouse + TurtleBot + RGB-Kamera |

**Immer nur eines dieser Launchfiles starten.** `warehouse_with_turtlebot.launch.py` startet die World selbst. Die Startreihenfolge wird anhand der Bereitschaft von World, Marker, Roboter und Sensoren gesteuert, nicht durch feste Startzeiten.

Zum ersten Funktionstest:

```bash
ros2 launch warehouse_world warehouse_with_turtlebot.launch.py
```

### Kamera-Livebild und wichtige ROS-Schnittstellen

Während `warehouse_with_turtlebot.launch.py` läuft, in **einem zweiten Terminal** die ROS-Umgebung laden und den Live-Feed öffnen:

```bash
source /opt/ros/jazzy/setup.bash
source ~/ROS2/ros2_ws/install/setup.bash
ros2 run rqt_image_view rqt_image_view
```

Im Fenster das Topic **`/camera/image_raw`** auswählen. Falls das Dropdown leer bleibt oder kein Bild erscheint, die Bildübertragung prüfen:

```bash
ros2 topic list
ros2 topic hz /camera/image_raw
```

Für eigene ROS-2-Nodes sind diese Schnittstellen relevant:

| Topic / Schnittstelle | Datentyp / Zweck |
| --- | --- |
| `/camera/image_raw` | `sensor_msgs/msg/Image` – RGB-Kamerabild, z. B. für ArUco-Erkennung |
| `/camera/camera_info` | `sensor_msgs/msg/CameraInfo` – Kamera-Kalibrierungsdaten |
| `/scan` | `sensor_msgs/msg/LaserScan` – LiDAR |
| `/odom` | `nav_msgs/msg/Odometry` – Odometrie des Roboters |
| `/tf`, `/tf_static` | `tf2_msgs/msg/TFMessage` – Koordinatentransformationen |
| `/imu` | `sensor_msgs/msg/Imu` – Beschleunigung und Drehrate |
| `/cmd_vel` | `geometry_msgs/msg/TwistStamped` – Fahrbefehle an den TurtleBot |

## 3. Falls etwas nicht funktioniert

- **Paket oder Launchfile nicht gefunden:** ROS- und Workspace-Umgebung erneut laden; prüfen, ob `colcon build` erfolgreich war.
- **TurtleBot startet nicht:** Die erste Fehlermeldung im Launch-Terminal prüfen; bei `warehouse_ready TIMEOUT` den Zustand von Gazebo und `/scan` bzw. `/odom` kontrollieren.

Weitere Informationen: [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/)
