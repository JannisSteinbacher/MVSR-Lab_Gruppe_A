# MVSR Lab – Autonomous Driving (Deep Learning approach)

Camera-based autonomous driving of a TurtleBot3 Burger in the provided Gazebo
warehouse world. The robot's pose from the simulation is **not** used for any
driving decision. All perception comes from the RGB camera.

**Current state:**

- Person detection with a COCO-pretrained YOLO11s model and monocular
  distance estimation (`dl_autonomous_driving`)
- Segmentation of the yellow floor lines with a U-Net and lane following with
  random choices at junctions (`yellow_line_unet`)
- The driving decision (e.g. stopping for persons) follows later.

## Repository structure

The repository root is the colcon workspace root.

```
MVSR-Lab/
├── src/
│   ├── warehouse_world/      provided simulation package (Gazebo world, TurtleBot, SLAM, Nav2)
│   ├── yellow_line_unet/     U-Net line segmentation + lane following (ament_python)
│   └── yolo_detector/        alternative YOLO11n person detector + distance (ament_python)
├── dl_autonomous_driving/    our ROS 2 package (ament_python)
│   ├── dl_autonomous_driving/
│   │   ├── person_detector_node.py   ROS node: camera -> person detections
│   │   ├── yolo_person_detector.py   YOLO wrapper (person class only)
│   │   ├── ground_projection.py      pixel -> floor distance (pinhole model)
│   │   └── visualization.py          debug overlay
│   ├── config/person_detector.yaml   parameters incl. justification
│   ├── launch/person_detection.launch.py
│   ├── models/                       YOLO weights (downloaded by install.sh)
│   └── test/                         unit tests, flake8, pep257
├── install.sh                one-shot installation + build
├── setup_env.sh              environment for every new terminal
└── requirements.txt          Python packages for the venv
```

## Installation

Requirements: Ubuntu 24.04, ROS 2 Jazzy (incl. Gazebo Harmonic, see
[src/warehouse_world/README.md](src/warehouse_world/README.md), section 1) and
OpenCV 4.12 for Python. A CUDA GPU is optional; the detectors fall back to
the CPU.

```bash
cd MVSR-Lab
./install.sh
```

`install.sh` does the following:

1. Installs missing ROS dependencies with `rosdep` (may ask for `sudo`).
2. Creates the virtual environment `.venv/` with `--system-site-packages`,
   so `rclpy`, `cv_bridge` and the system OpenCV 4.12 stay visible.
3. Installs torch and Ultralytics into it. Ultralytics is installed with
   `--no-deps`: its dependency `opencv-python` would hide the required
   OpenCV 4.12 and pull in numpy 2, which breaks `cv_bridge` on Jazzy.
4. Downloads the pretrained `yolo11s.pt` weights.
5. Builds the workspace with `colcon build`.

The workspace is built **without** `--symlink-install` on purpose: only a
regular install writes the `#!/usr/bin/env python3` shebang, which makes the
nodes run with the venv interpreter. After changing code, config or launch
files, run `colcon build` again.

The U-Net nodes of `yellow_line_unet` additionally need
`segmentation-models-pytorch` (and `albumentations` for training) in the venv:

```bash
source .venv/bin/activate
pip install segmentation-models-pytorch albumentations "numpy<2"
```

## Running

In every new terminal:

```bash
source setup_env.sh      # ROS 2 Jazzy + .venv + workspace overlay
```

### Person detection

Start the simulation, the person detector and a live debug view:

```bash
ros2 launch dl_autonomous_driving person_detection.launch.py
```

| Launch argument | Default | Meaning |
| --- | --- | --- |
| `start_sim` | `true` | also start Gazebo + TurtleBot (`warehouse_with_turtlebot.launch.py`) |
| `show_debug` | `true` | open `rqt_image_view` on the annotated image |
| `params_file` | `config/person_detector.yaml` | detector parameters |

To drive the robot manually (e.g. towards the walking persons):

```bash
export TURTLEBOT3_MODEL=burger
ros2 run turtlebot3_teleop teleop_keyboard
```

### Lane following

```bash
# Terminal 1: simulation (skip if person_detection.launch.py already started it)
ros2 launch warehouse_world warehouse_with_turtlebot.launch.py

# Terminal 2: U-Net line detection + lane follower (publishes /cmd_vel)
ros2 launch yellow_line_unet spur_folgen.launch.py
ros2 launch yellow_line_unet spur_folgen.launch.py drive:=false          # debug view only, no /cmd_vel
ros2 launch yellow_line_unet spur_folgen.launch.py seed:=42 v_max:=0.15  # reproducible junction choices
ros2 launch yellow_line_unet spur_folgen.launch.py --show-args           # all parameters
```

The bird's-eye debug view is published on `/lane/birdseye`; the RViz config of
`warehouse_world` already shows it.

## Person detector (`dl_autonomous_driving`)

| Topic | Type | Content |
| --- | --- | --- |
| `/camera/image_raw` (in) | `sensor_msgs/Image` | camera stream |
| `/camera/camera_info` (in) | `sensor_msgs/CameraInfo` | intrinsics |
| `/person_detector/detections` | `vision_msgs/Detection2DArray` | one entry per person |
| `/person_detector/debug_image` | `sensor_msgs/Image` | annotated image (rendered only while subscribed) |

Each detection contains the bounding box, the class `person` with its
confidence, and in `results[0].pose.pose.position` the estimated foot point on
the floor relative to the camera (x right, y down = camera height, z forward,
in metres). If the box touches the lower image border, the feet are not
visible and `z` is an upper bound (closest visible floor distance: 0.50 m).

### Distance estimation

The camera sits at a fixed height above a flat floor, so the bottom edge of a
person's bounding box (the feet) can be projected onto the floor with the
pinhole model. The camera pitch is compensated (see
[ground_projection.py](dl_autonomous_driving/dl_autonomous_driving/ground_projection.py)).
The Burger rests tilted back by 0.71° on its caster. Without compensating for
this, distances were underestimated by 30–40 %.

Validation against the scripted trajectory of `warehouse_walker` (used for
evaluation only, robot standing at its spawn pose, 367 detections):

| True distance | Mean error | Std. dev. |
| --- | --- | --- |
| 4–5 m | −0.28 m (−6 %) | 0.20 m |
| 5–6.5 m | −0.64 m (−11 %) | 0.22 m |
| 6.5–8 m | +0.01 m (0 %) | 0.28 m |
| 8–9 m | −0.23 m (−3 %) | 0.34 m |

The negative bias is expected. The reference point is the actor's body
centre, but the box bottom marks the foot closest to the camera.

Throughput on an RTX 4060: about 12–19 ms inference per frame, so the node
keeps up with the simulated camera (it processes 15–17 frames/s while
Gazebo is running).

## Lane following (`yellow_line_unet`)

A U-Net (ResNet18 encoder, `segmentation_models_pytorch`) segments the yellow
floor lines. Training labels are generated automatically with an HSV colour
threshold; the network learns a more robust detection from them (shadows,
similarly coloured pillars and boxes).

| Node | Purpose |
| --- | --- |
| `collect` | stores camera images + HSV masks while the robot drives (`-p interval:=0.5`) |
| `relabel` | regenerates all masks, e.g. after changing `HSV_LOW`/`HSV_HIGH` in `common.py` |
| `train` | trains the U-Net (`--epochs 30`), writes `models/yellow_lines_unet.pt` |
| `detect` | live segmentation: `/yellow_lines/mask` (mono8), `/yellow_lines/overlay` (bgr8), `/yellow_lines/camera_info` |
| `spur_folgen` | lane follower: reads the mask and `/odom`, publishes `/cmd_vel` (`TwistStamped`) and `/lane/birdseye` |

`spur_folgen` works in three states (details in the docstring of
[spur_folgen.py](src/yellow_line_unet/yellow_line_unet/spur_folgen.py)):

- **FOLGEN**: the mask is warped into a bird's-eye view, the lane centreline
  (skeleton of the free area, `skelett.py`) is followed with pure pursuit.
- **KREUZUNG**: a junction confirmed in 4 of the last 6 frames; one exit is
  chosen at random.
- **WAND**: both lines end at the same height with nothing behind them; the
  robot stops in front of the line ends, turns by 180° and follows again.

Training data and the model live in the package **source** folder. If the
checkout is not at the default path in `common.py`, set
`YELLOW_LINE_UNET_DIR=<repo>/src/yellow_line_unet`. `detect` otherwise falls
back to the installed model. `test_trajektorie.py` tests the path search
offline on images, without ROS.

## Alternative person detector (`yolo_detector`)

A second, simpler person detector (YOLO11n, distance from person height or
foot point), started with `ros2 launch yolo_detector yolo.launch.py`. It
publishes `/yolo/detections`, `/yolo/overlay`, `/yolo/persons` (`PoseArray`)
and `/yolo/distance_overlay`.

## Tests

```bash
source setup_env.sh
cd dl_autonomous_driving && python3 -m pytest test
```

## Third-party components

- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), with
  COCO-pretrained weights `yolo11s.pt` / `yolo11n.pt` (AGPL-3.0)
- [PyTorch](https://pytorch.org/)
- [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)
- `warehouse_world` simulation package provided by the course
