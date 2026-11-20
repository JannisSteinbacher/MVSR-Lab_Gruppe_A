# MVSR-Lab – TurtleBot3 im Warehouse: Navigation, Linien- und Personenerkennung

ROS-2-Workspace für **Ubuntu 24.04**, **ROS 2 Jazzy** und **Gazebo Harmonic**. Ein simulierter TurtleBot3 Burger fährt durch eine Lagerhalle und nutzt sein Kamerabild für:

- **Gelbe Bodenlinien**: Segmentierung mit einem U-Net (`yellow_line_unet`)
- **Personen**: Erkennung mit YOLO11 und monokulare Entfernungsschätzung (`yolo_detector`)

## Projektstruktur

```
MVSR-Lab/                     # wird als ros2_ws geklont (colcon-Workspace)
├── src/
│   ├── warehouse_world/      # Gazebo-Welt, TurtleBot, SLAM, Nav2 (ament_cmake)
│   ├── yellow_line_unet/     # U-Net: Daten sammeln, trainieren, live erkennen (ament_python)
│   └── yolo_detector/        # YOLO-Personenerkennung + Entfernung (ament_python)
└── Theory/                   # Unterlagen zum Lab
```

## Installation

### 0. Repo klonen

```bash
git clone -b eli https://github.com/JannisSteinbacher/MVSR-Lab.git ~/ros2_ws
```

### 1. ROS 2 und Simulation

Die ausführliche Anleitung (ROS-Apt-Repository, Pakete, `rosdep`) steht in [src/warehouse_world/README.md](src/warehouse_world/README.md). Zusätzlich brauchen die beiden Erkennungspakete:

```bash
sudo apt install -y ros-jazzy-cv-bridge ros-jazzy-vision-msgs ros-jazzy-message-filters
```

### 2. Conda-Umgebungen für die neuronalen Netze

PyTorch, Ultralytics und Co. kommen aus Conda-Umgebungen und nicht aus apt. Die Umgebungen brauchen **Python 3.12**, damit `rclpy` aus `/opt/ros/jazzy` importiert werden kann.

```bash
# U-Net
conda create -n unet python=3.12 -y
conda activate unet
pip install torch torchvision segmentation-models-pytorch albumentations "numpy<2" opencv-python

# YOLO
conda create -n yolo python=3.12 -y
conda activate yolo
pip install torch torchvision ultralytics
```

Die Knoten werden als Skripte mit `#!/usr/bin/env python3` installiert. Deshalb läuft jeder Knoten mit dem Python der **gerade aktiven** Conda-Umgebung.

### 3. Workspace bauen

```bash
source /opt/ros/jazzy/setup.bash
cd ~/ros2_ws
colcon build --symlink-install
source install/setup.bash
```

In jedem neuen Terminal:

```bash
conda activate unet            # bzw. yolo, je nach Knoten
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
```

> `conda activate` **vor** dem Sourcen von ROS ausführen, damit `python3` aus der Conda-Umgebung kommt und ROS trotzdem im `PYTHONPATH` steht.

## Schnellstart

**Terminal 1 – Simulation mit TurtleBot, Kamera und RViz:**

```bash
ros2 launch warehouse_world warehouse_with_turtlebot.launch.py
# ohne RViz: ... rviz:=false
```

**Terminal 2 – Fahren:**

```bash
export TURTLEBOT3_MODEL=burger
ros2 run turtlebot3_teleop teleop_keyboard
```

**Terminal 3 – Linienerkennung** (Umgebung `unet`):

```bash
ros2 run yellow_line_unet detect
```

**Terminal 4 – Personenerkennung mit Entfernung** (Umgebung `yolo`):

```bash
ros2 launch yolo_detector yolo.launch.py
```

Ergebnisse ansehen: `ros2 run rqt_image_view rqt_image_view` oder in RViz eine *Camera*-Anzeige auf `/yellow_lines/overlay`, `/yolo/overlay` bzw. `/yolo/distance_overlay` setzen.

Kartierung mit SLAM Toolbox und Navigation mit Nav2 sind in der [Warehouse-README](src/warehouse_world/README.md) beschrieben.

## Paket `yellow_line_unet`

Ein U-Net (ResNet18-Encoder, `segmentation_models_pytorch`) segmentiert die gelben Bodenlinien. Die Trainingslabels entstehen automatisch über eine HSV-Farbschwelle. Das Netz lernt daraus eine robustere Erkennung, auch bei Schatten und ähnlich gefärbten Objekten wie Säulen und Kartons.

### Ablauf

| Schritt | Befehl | Beschreibung |
| --- | --- | --- |
| 1. Daten sammeln | `ros2 run yellow_line_unet collect --ros-args -p interval:=0.5` | Speichert Kamerabilder und HSV-Masken nach `data/images` und `data/masks`, während der Roboter fährt |
| 2. (optional) Neu labeln | `ros2 run yellow_line_unet relabel` | Erzeugt alle Masken neu, z. B. nach Änderung von `HSV_LOW`/`HSV_HIGH` in `common.py` |
| 3. Trainieren | `ros2 run yellow_line_unet train --epochs 30` | Trainiert mit Augmentierung und Dice-Loss, speichert `models/yellow_lines_unet.pt` |
| 4. Erkennen | `ros2 run yellow_line_unet detect` | Live-Segmentierung des Kamerabilds |

Daten und Modell liegen im **Quellordner** des Pakets (Standard: `~/Documents/Auto/ros2_ws/src/yellow_line_unet`, siehe `common.py`). Liegt der Checkout woanders, z. B. unter `~/ros2_ws/src`, die Umgebungsvariable `YELLOW_LINE_UNET_DIR` setzen. `detect` nimmt bevorzugt das Modell aus dem Quellordner und fällt sonst auf das installierte zurück. Nach einem neuen Training ist deshalb kein Rebuild nötig.

### Parameter

| Knoten | Parameter | Standard |
| --- | --- | --- |
| `collect` | `image_topic` | `/camera/image_raw` |
| | `interval` (s) | `0.5` |
| | `min_yellow_pixels` (Bilder mit weniger gelben Pixeln werden übersprungen) | `0` |
| `detect` | `image_topic` / `camera_info_topic` | `/camera/image_raw` / `/camera/camera_info` |
| | `model_path` | Quellordner bzw. installiertes Modell |
| | `threshold` | `0.5` |
| `train` (CLI) | `--epochs`, `--batch`, `--lr`, `--val-split` | `30`, `16`, `1e-3`, `0.15` |

### Topics (`detect`)

| Topic | Typ |
| --- | --- |
| `/yellow_lines/mask` | `sensor_msgs/Image` (mono8, 0/255) |
| `/yellow_lines/overlay` | `sensor_msgs/Image` (bgr8, Linien magenta eingefärbt) |
| `/yellow_lines/camera_info` | `sensor_msgs/CameraInfo` (weitergeleitet für RViz) |

## Paket `yolo_detector`

### `detect` – Objekterkennung

Erkennt mit Ultralytics YOLO (Standard: `yolo11n.pt`, nur Klasse `person`) Objekte im Kamerabild. Läuft auf der GPU, falls CUDA verfügbar ist.

| Parameter | Standard | Beschreibung |
| --- | --- | --- |
| `model_path` | installiertes `yolo11n.pt` | Pfad zu `.pt` oder offizieller Modellname (wird heruntergeladen) |
| `classes` | `person` | Kommagetrennte Klassennamen, leer = alle |
| `conf` / `iou` / `imgsz` | `0.25` / `0.45` / `640` | YOLO-Inferenzparameter |
| `image_topic` / `camera_info_topic` | `/camera/image_raw` / `/camera/camera_info` | Eingänge |

Publiziert `/yolo/detections` (`vision_msgs/Detection2DArray`), `/yolo/overlay` (bgr8) und `/yolo/camera_info`.

### `distance` – Entfernungsschätzung

Schätzt die Entfernung erkannter Personen nach dem Lochkameramodell. Die Kamera wird dabei als waagerecht angenommen.

- **Höhenmethode** (bevorzugt, wenn die ganze Person sichtbar ist): `Z = fy · person_height / Boxhöhe_px`
- **Bodenmethode** (Füße sichtbar, Kopf abgeschnitten): `Z = fy · camera_height / (v_Füße − cy)`

| Parameter | Standard | Beschreibung |
| --- | --- | --- |
| `person_height` | `1.70` m | Angenommene Personengröße |
| `camera_height` | `0.21` m | Kamerahöhe über dem Boden |
| `border_margin` | `3` px | Boxen näher am Bildrand gelten als abgeschnitten |

Publiziert `/yolo/persons` (`geometry_msgs/PoseArray`, Fußposition im optischen Kameraframe) und `/yolo/distance_overlay` (bgr8).

### Launchfile

`yolo.launch.py` startet beide Knoten zusammen:

```bash
ros2 launch yolo_detector yolo.launch.py conf:=0.4 person_height:=1.75
ros2 launch yolo_detector yolo.launch.py model_path:=yolo11s.pt classes:=""
```

Argumente: `image_topic`, `camera_info_topic`, `model_path`, `classes`, `conf`, `person_height`, `camera_height`.

## Datenfluss

```
Gazebo ──/camera/image_raw──┬──> yellow_line_unet/detect ──> /yellow_lines/{mask,overlay}
       ──/camera/camera_info┤
                            └──> yolo_detector/detect ──> /yolo/{detections,overlay,camera_info}
                                                                     │
                                                                     └──> yolo_detector/distance ──> /yolo/{persons,distance_overlay}
```

## Fehlersuche

- **`ModuleNotFoundError: torch` / `ultralytics`**: Die passende Conda-Umgebung ist nicht aktiv (`which python3` prüfen).
- **`ModuleNotFoundError: rclpy`**: Die Python-Version der Conda-Umgebung ist nicht 3.12, oder ROS wurde nicht gesourct.
- **`cv_bridge`-Fehler mit NumPy**: Falls `cv_bridge` mit NumPy 2 Probleme macht, in der Umgebung `numpy<2` installieren.
- **Kein Bild in RViz**: Prüfen mit `ros2 topic hz /camera/image_raw`. Für Overlays das passende `.../camera_info`-Topic verwenden.
- **Linienerkennung schlecht**: Mehr Daten aus verschiedenen Bereichen sammeln (`collect`), HSV-Grenzen in `common.py` prüfen, `relabel` ausführen und neu trainieren.
