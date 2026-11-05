# Warehouse World mit TurtleBot3 und Navigation

ROS-2-Paket `warehouse_world` für **Ubuntu 24.04**, **ROS 2 Jazzy** und **Gazebo Harmonic**.

Die Simulation enthält eine Lagerhalle mit ArUco-Markern und animierten Personen sowie einen beweglichen ArUco-Marker 8. Optional wird ein **TurtleBot3 Burger** mit LiDAR, Odometrie und einer simulierten, äußerlich unsichtbaren RGB-Kamera gestartet. Mit **SLAM Toolbox** kann eine Karte erstellt und anschließend mit **Nav2 + AMCL** autonom navigiert werden.

**Eine fertige Karte ist nicht enthalten.** Die Welt und die Roboterkonfiguration sind vorbereitet; die Nav2-Navigation muss nach dem Kartieren auf dem Zielrechner getestet werden.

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

| Launchfile | Zweck | Karte nötig? |
| --- | --- | --- |
| `warehouse_world.launch.py` | Nur Warehouse-Simulation mit beweglichem Marker 8 | Nein |
| `warehouse_with_turtlebot.launch.py` | Warehouse + TurtleBot + RGB-Kamera | Nein |
| `warehouse_mapping.launch.py` | Warehouse + TurtleBot + SLAM zur Kartenerstellung | Nein |
| `warehouse_navigation.launch.py` | Warehouse + TurtleBot + Nav2 + AMCL | Ja |

**Immer nur eines dieser Launchfiles starten.** Die kombinierten Launchfiles starten die World selbst. Die Startreihenfolge wird anhand der Bereitschaft von World, Marker, Roboter und Sensoren gesteuert, nicht durch feste Startzeiten.

Zum ersten Funktionstest:

```bash
ros2 launch warehouse_world warehouse_with_turtlebot.launch.py
```

### Kamera-Livebild und wichtige ROS-Schnittstellen

Während `warehouse_with_turtlebot.launch.py` (oder eines der kombinierten Launchfiles) läuft, in **einem zweiten Terminal** die ROS-Umgebung laden und den Live-Feed öffnen:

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
| `/map` | `nav_msgs/msg/OccupancyGrid` – Karte während SLAM oder Navigation |
| `/navigate_to_pose` | **Nav2-Action**, kein Topic – Navigationsziel anfordern |

Die Topics `/map` und die Action `/navigate_to_pose` stehen nur bei entsprechend gestarteter Mapping- bzw. Nav2-Umgebung zur Verfügung. Für autonome Navigation Ziele über Nav2 senden, statt gleichzeitig eigene `/cmd_vel`-Befehle zu veröffentlichen.

## 3. Karte erstellen (einmalig)

Die vorherige Simulation beenden und zum Kartieren starten:

```bash
ros2 launch warehouse_world warehouse_mapping.launch.py
```

In einem zweiten Terminal den TurtleBot durch die Lagerhalle fahren:

```bash
export TURTLEBOT3_MODEL=burger
ros2 run turtlebot3_teleop teleop_keyboard
```

Optional mit `rviz2` die entstehende Karte (`/map`) und den LiDAR-Scan (`/scan`) ansehen. Alle später befahrbaren Gänge möglichst vollständig erfassen.

**Während SLAM noch läuft**, die Karte in einem weiteren Terminal speichern:

```bash
mkdir -p ~/ROS2/ros2_ws/src/warehouse_world/maps
ros2 run nav2_map_server map_saver_cli \
  -f ~/ROS2/ros2_ws/src/warehouse_world/maps/warehouse_map
```

Das erzeugt `warehouse_map.yaml` und eine zugehörige Kartengrafik (üblicherweise `.pgm`). **Beide Dateien** müssen im `maps/`-Ordner bleiben. Anschließend Mapping und Teleop beenden.

## 4. Mit Nav2 navigieren

Navigation mit der gespeicherten Karte starten:

```bash
ros2 launch warehouse_world warehouse_navigation.launch.py \
  map:=$HOME/ROS2/ros2_ws/src/warehouse_world/maps/warehouse_map.yaml
```

**Wichtig:** AMCL benötigt die richtige Startposition des TurtleBots **auf der Karte**. Diese in RViz mit **2D Pose Estimate** setzen oder beim Start als `initial_x`, `initial_y` und `initial_yaw` (Radiant) übergeben. Die Kartenkoordinaten müssen nicht mit den Gazebo-Weltkoordinaten übereinstimmen.

Sobald die Lokalisierung stimmt und Nav2 bereit ist, ein Ziel über die mitgelieferte Python-Node senden:

```bash
ros2 run warehouse_world nav2_go_to.py 1.0 1.0 0.0
```

`1.0 1.0 0.0` bedeutet Ziel `x y yaw` im `map`-Frame. Nur freie, erreichbare Ziele wählen. Alternativ in RViz ein Navigationsziel setzen. Während einer Nav2-Fahrt nicht gleichzeitig mit Teleop fahren.

## 5. Falls etwas nicht funktioniert

- **Paket oder Launchfile nicht gefunden:** ROS- und Workspace-Umgebung erneut laden; prüfen, ob `colcon build` erfolgreich war.
- **TurtleBot startet nicht:** Die erste Fehlermeldung im Launch-Terminal prüfen; bei `warehouse_ready TIMEOUT` den Zustand von Gazebo und `/scan` bzw. `/odom` kontrollieren.
- **Karte nicht gefunden:** Den absoluten Pfad mit `map:=...` übergeben und prüfen, ob Karten-YAML **und** Bilddatei vorhanden sind.
- **Nav2 fährt nicht:** In RViz die AMCL-Startpose setzen und `/scan`, `/odom`, TF und den Nav2-Status prüfen. Die Karte muss zu dieser Warehouse-World passen.

Weitere Informationen: [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/) · [Nav2](https://docs.nav2.org/jazzy/) · [SLAM Toolbox](https://github.com/SteveMacenski/slam_toolbox)
