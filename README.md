# MVSR Lab – Autonomous Driving (Deep Learning approach)

Camera-based autonomous driving of a TurtleBot3 Burger in the provided Gazebo
warehouse world. The robot follows the course marked by yellow floor lines,
detects the walking persons, stops before a person crosses its path, waits
and drives on by itself once the path is free.

All perception comes from the RGB camera. The robot's pose from the
simulation is **not** used for any driving decision; only the robot's own
wheel odometry (`/odom`) is used.

| Requirement (project description, 2.1) | Implementation |
| --- | --- |
| Camera-based perception | U-Net line segmentation, YOLO11s person detection |
| Drive the course autonomously, stay between the yellow lines | `spur_folgen`: bird's-eye view, lane centreline, pure pursuit |
| No simulation pose for driving decisions | only camera + wheel odometry |
| Detect persons, avoid collisions | `person_detector` + `person_stop` (tracking, path prediction, driving corridor) |
| Stop in time, wait while blocked, drive on when free | `person_stop` gates the lane follower's velocity command |

## Contents

1. [System overview](#1-system-overview)
2. [Repository structure](#2-repository-structure)
3. [Installation on a new machine](#3-installation-on-a-new-machine)
4. [Dependencies](#4-dependencies)
5. [Running](#5-running)
6. [How it works](#6-how-it-works)
7. [Tests and evaluation](#7-tests-and-evaluation)
8. [Further work](#8-further-work)
9. [Third-party components](#9-third-party-components)

## 1. System overview

```
                         /camera/image_raw, /camera/camera_info
                 ┌───────────────────────┴───────────────────────┐
                 ▼                                               ▼
  yellow_line_unet/detect (U-Net)                dl_autonomous_driving/person_detector (YOLO11s)
                 │ /yellow_lines/mask                            │ /person_detector/detections
                 ▼                                               │ (floor position per person)
  yellow_line_unet/spur_folgen  ◄── /odom ──►                    ▼
                 │ /cmd_vel_lane              dl_autonomous_driving/person_stop
                 └──────────────────────────► (tracking, prediction, corridor check)
                                                                 │ /cmd_vel (gated)
                                                                 ▼
                                                    TurtleBot3 in Gazebo
```

- The **lane follower** decides where to drive and publishes its command on
  `/cmd_vel_lane` (remapped from `/cmd_vel` by the launch file).
- **`person_stop`** forwards that command to `/cmd_vel` while the driving
  corridor is free and sends zero velocity while a person is predicted to
  enter it.
- A single `rqt_image_view` window shows the camera image with person boxes,
  a red **STOP** / green **DRIVE** label and a bird's-eye view of the corridor
  and the tracked persons.

## 2. Repository structure

The repository root is the colcon workspace root.

```
MVSR-Lab/
├── dl_autonomous_driving/            our ROS 2 package (ament_python)
│   ├── dl_autonomous_driving/
│   │   ├── person_detector_node.py   node: camera -> person detections + floor positions
│   │   ├── yolo_person_detector.py   YOLO wrapper (person class only)
│   │   ├── ground_projection.py      pixel -> floor position (pinhole model, pitch compensated)
│   │   ├── person_stop_node.py       node: gates /cmd_vel on predicted person conflicts
│   │   ├── person_tracker.py         Kalman tracking of persons in the odom frame
│   │   ├── camera_model.py           detection -> floor position + uncertainty, field of view
│   │   ├── corridor.py               path prediction vs. driving corridor
│   │   ├── stairs_crossing.py        stairs special case: wait before the walker's line
│   │   ├── person_at_stairs_node.py  node: stairs detector -> is the walker at the stairs?
│   │   ├── person_at_stairs.py       image logic of person_at_stairs (zones, direction)
│   │   ├── odometry.py               pose buffer for delayed image time stamps
│   │   ├── stop_logic.py             STOP/DRIVE hysteresis and fail-safe
│   │   └── visualization.py          debug overlay, status label, bird's-eye view
│   ├── config/
│   │   ├── person_detector.yaml      detector parameters incl. justification
│   │   ├── person_stop.yaml          stop/tracking parameters incl. justification
│   │   └── person_at_stairs.yaml     stairs detector parameters incl. justification
│   ├── launch/
│   │   ├── autonomous_driving.launch.py   full system
│   │   └── person_detection.launch.py     simulation + person detector
│   ├── models/                       YOLO weights (downloaded by install.sh)
│   └── test/                         unit tests, flake8, pep257
├── src/
│   ├── warehouse_world/              provided simulation (Gazebo world, TurtleBot3 + camera)
│   ├── yellow_line_unet/             U-Net line segmentation + lane following (ament_python)
│   │   ├── models/yellow_lines_unet.pt    trained U-Net
│   │   └── data/                     training images + masks
│   └── yolo_detector/                earlier person detector prototype, not used (see 8.)
├── Theory/                           project description and course material
├── install.sh                        one-shot installation + build
├── setup_env.sh                      environment for every new terminal
└── requirements.txt                  Python packages for the virtual environment
```

## 3. Installation on a new machine

Developed on Ubuntu 24.04 with an NVIDIA RTX 4060 (driver 580). A CUDA GPU
is recommended; without one, both networks run on the CPU, which is much
slower.

### 3.1 ROS 2 Jazzy, Gazebo Harmonic and system packages

Set up the official ROS 2 apt repository as described in
[ROS 2 Jazzy – Ubuntu (deb packages)](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html),
then install ROS 2, Gazebo Harmonic (comes with `ros-jazzy-ros-gz`) and the
packages used by the simulation:

```bash
sudo apt update
sudo apt install -y git unzip python3-venv python3-pip \
  ros-jazzy-desktop ros-dev-tools \
  ros-jazzy-ros-gz ros-jazzy-ros-gz-image \
  ros-jazzy-turtlebot3-gazebo ros-jazzy-turtlebot3-teleop \
  ros-jazzy-robot-state-publisher ros-jazzy-rviz2 ros-jazzy-rqt-image-view \
  ros-jazzy-vision-msgs ros-jazzy-cv-bridge
```

`install.sh` later runs `rosdep`, which installs anything still missing from
the `package.xml` files.

### 3.2 OpenCV 4.12

The course requires OpenCV 4.12, but Ubuntu 24.04 ships 4.6, so OpenCV is
built from source with the contrib modules and installed to `/usr/local`
(takes about 20–40 minutes):

```bash
sudo apt install -y build-essential cmake pkg-config libgtk-3-dev \
  libavcodec-dev libavformat-dev libswscale-dev python3-dev python3-numpy
mkdir -p ~/opencv_build && cd ~/opencv_build
git clone --depth 1 --branch 4.12.0 https://github.com/opencv/opencv.git
git clone --depth 1 --branch 4.12.0 https://github.com/opencv/opencv_contrib.git
cmake -S opencv -B build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
  -DOPENCV_EXTRA_MODULES_PATH=../opencv_contrib/modules \
  -DBUILD_opencv_python3=ON -DPYTHON3_EXECUTABLE=/usr/bin/python3 \
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF
cmake --build build -j"$(nproc)"
sudo cmake --install build
sudo ldconfig
```

Check that Python finds it; this must print `4.12.0`:

```bash
python3 -c "import cv2; print(cv2.__version__)"
```

### 3.3 Project

```bash
git clone https://github.com/JannisSteinbacher/MVSR-Lab.git
# or: unzip the submitted .zip and cd into it
cd MVSR-Lab
./install.sh
```

`install.sh` does the following (it can be re-run safely):

1. Installs missing ROS dependencies with `rosdep` (may ask for `sudo`).
2. Creates the virtual environment `.venv/` with `--system-site-packages`,
   so `rclpy`, `cv_bridge` and the system OpenCV 4.12 stay visible.
3. Installs the Python packages from [requirements.txt](requirements.txt)
   (PyTorch, segmentation_models_pytorch, …) and Ultralytics. Ultralytics is
   installed with `--no-deps`: its dependency `opencv-python` would hide the
   required OpenCV 4.12 and pull in numpy 2, which breaks `cv_bridge` on
   Jazzy. Ultralytics' anonymous usage analytics are switched off.
4. Downloads the pretrained `yolo11s.pt` weights (internet required once).
5. Builds the workspace with `colcon build`.

The workspace is built **without** `--symlink-install` on purpose: only a
regular install writes the `#!/usr/bin/env python3` shebang, which makes the
nodes run with the venv interpreter. After changing code, config or launch
files, run `colcon build` again.

### 3.4 Check the installation

```bash
source setup_env.sh
cd dl_autonomous_driving && python3 -m pytest test && cd ..
ros2 launch dl_autonomous_driving autonomous_driving.launch.py
```

All tests must pass. After the launch, Gazebo, RViz and the status window
open; once the models are loaded (a few seconds), the label switches from
STOP ("no detector data") to DRIVE and the robot starts following the lane.

## 4. Dependencies

| Component | Version | Installed by |
| --- | --- | --- |
| Ubuntu | 24.04 | – |
| ROS 2 | Jazzy (`ros-jazzy-desktop`) | apt (3.1) |
| Gazebo | Harmonic (`ros-jazzy-ros-gz`) | apt (3.1) |
| TurtleBot3 simulation | `ros-jazzy-turtlebot3-gazebo` | apt (3.1) |
| ROS packages: `rclpy`, `cv_bridge`, `vision_msgs`, `sensor_msgs`, `geometry_msgs`, `nav_msgs`, `std_msgs`, `launch_ros`, `rqt_image_view` | Jazzy | apt / rosdep |
| OpenCV (Python) | 4.12.0 + contrib | source build (3.2) |
| numpy | 1.26 (`<2`, required by `cv_bridge`) | system / venv |
| PyTorch, torchvision | 2.15.0, 0.29.2 | `install.sh` (venv) |
| Ultralytics (YOLO11) | 8.4.215 | `install.sh` (venv, `--no-deps`) |
| segmentation_models_pytorch, timm | 0.6.0, 1.0.31 | `install.sh` (venv) |
| YOLO11s weights `yolo11s.pt` | COCO-pretrained | `install.sh` (download) |
| U-Net weights `yellow_lines_unet.pt` | trained by us | included in the repository |

Only needed for **training** the U-Net again (not for running): the
`albumentations` package. Its dependency `opencv-python-headless` would hide
the system OpenCV 4.12, so install it in a separate environment, not in
`.venv`.

## 5. Running

In **every new terminal** first:

```bash
cd MVSR-Lab
source setup_env.sh      # ROS 2 Jazzy + .venv + workspace overlay
```

### 5.1 Full system (demonstration mode)

```bash
ros2 launch dl_autonomous_driving autonomous_driving.launch.py
```

This starts the simulation with the TurtleBot, the person detector, the U-Net
line detection, the lane follower, `person_stop` and the status window. Useful
arguments (all arguments: `--show-args`):

| Argument | Default | Meaning |
| --- | --- | --- |
| `drive` | `true` | `false`: the lane follower sends no commands (only debug views) |
| `seed` | `-1` | random junction choices; `>= 0` makes them reproducible |
| `v_max` | `0.22` | maximum speed of the lane follower (m/s) |
| `rviz` | `true` | start RViz with the simulation |
| `show_status` | `true` | status window (camera, STOP/DRIVE, bird's-eye view) |
| `stop_params_file` | `config/person_stop.yaml` | parameters of `person_stop` |
| `params_file` | `config/person_detector.yaml` | parameters of the person detector |
| `start_sim` | `true` | `false`: use an already running simulation |
| `stairs` | `true` | `false`: no stairs special case (6.4) |
| `stairs_params_file` | `config/person_at_stairs.yaml` | parameters of `person_at_stairs` |

Example: `ros2 launch dl_autonomous_driving autonomous_driving.launch.py seed:=42 rviz:=false`

The status window shows `/person_stop/status_image`:

- top left: number of persons and inference time; boxes with distance
- top right: red **STOP** or green **DRIVE** with the reason (`path clear`,
  `person crossing in 0.8 s`, `person in path`, `… (out of view)`,
  `no detector data`)
- bottom right: bird's-eye view. The robot is the white square, cyan lines
  show the camera's field of view, the blue band is the driving corridor.
  Persons are dots (filled: detected, ring: out of view) with their predicted
  path over the next 1.5 s; red means conflict with the corridor.

### 5.2 Individual components

Simulation and person detector with its own debug view:

```bash
ros2 launch dl_autonomous_driving person_detection.launch.py
ros2 launch dl_autonomous_driving person_detection.launch.py show_debug:=false
```

Lane following on its own (drives **without** stopping for persons):

```bash
ros2 launch warehouse_world warehouse_with_turtlebot.launch.py   # terminal 1
ros2 launch yellow_line_unet spur_folgen.launch.py               # terminal 2
ros2 launch yellow_line_unet spur_folgen.launch.py drive:=false  # debug views only
```

Drive the robot manually (e.g. towards the walking persons):

```bash
export TURTLEBOT3_MODEL=burger
ros2 run turtlebot3_teleop teleop_keyboard
```

Useful topics: `/person_stop/stop` (true while stopped),
`/person_detector/debug_image`, `/yellow_lines/overlay`, `/lane/birdseye`
(shown in RViz).

## 6. How it works

### 6.1 Lane following (`yellow_line_unet`)

A U-Net (ResNet18 encoder, `segmentation_models_pytorch`) segments the yellow
floor lines. Training labels were generated automatically with an HSV colour
threshold; the network learns a more robust detection from them (shadows,
similarly coloured pillars and boxes).

| Node | Purpose |
| --- | --- |
| `detect` | live segmentation: `/yellow_lines/mask` (mono8), `/yellow_lines/overlay` (bgr8) |
| `spur_folgen` | lane follower: reads the mask and `/odom`, publishes the velocity command and `/lane/birdseye` |
| `collect` | stores camera images + HSV masks while the robot drives (`-p interval:=0.5`) |
| `relabel` | regenerates all masks, e.g. after changing `HSV_LOW`/`HSV_HIGH` in `common.py` |
| `train` | trains the U-Net (`--epochs 30`), writes `models/yellow_lines_unet.pt` |

`spur_folgen` works in three states (details in the docstring of
[spur_folgen.py](src/yellow_line_unet/yellow_line_unet/spur_folgen.py)):

- **FOLGEN**: the mask is warped into a bird's-eye view, and the lane
  centreline (skeleton of the free area, `skelett.py`) is followed with pure
  pursuit.
- **KREUZUNG**: a junction confirmed in 4 of the last 6 frames; one exit is
  chosen at random.
- **WAND**: both lines end at the same height with nothing behind them; the
  robot stops in front of the line ends, turns by 180° and follows again.

Training data and model live in the package **source** folder. For
`collect`/`relabel`/`train`, set `YELLOW_LINE_UNET_DIR=<repo>/src/yellow_line_unet`;
`detect` falls back to the installed model.

### 6.2 Person detection and distance (`person_detector`)

YOLO11s (COCO-pretrained, person class only, confidence ≥ 0.4) runs on every
camera frame. Only the newest frame is processed, so slow inference never
adds latency.

The camera sits at a fixed height above a flat floor, so the bottom edge of a
person's bounding box (the feet) can be projected onto the floor with the
pinhole model
([ground_projection.py](dl_autonomous_driving/dl_autonomous_driving/ground_projection.py)).
The camera pitch is compensated: the Burger rests tilted back by 0.71° on its
caster, which without compensation made distances 30–40 % too short. If the
box touches the lower image border, the feet are not visible and the
distance is an upper bound (closest visible floor point: 0.50 m).

| Topic | Type | Content |
| --- | --- | --- |
| `/person_detector/detections` | `vision_msgs/Detection2DArray` | box, confidence and floor position (`results[0].pose.pose.position`: x right, z forward, m) |
| `/person_detector/debug_image` | `sensor_msgs/Image` | annotated image (rendered only while subscribed) |

### 6.3 Stopping for persons (`person_stop`)

**Problem.** The walkers are up to 6× faster than the robot (1.35 m/s vs.
0.22 m/s) and the camera only sees 60°. At 1 m distance it covers just
±0.58 m to the side, so a crossing person often appears when already close.
Braking is not the issue (about 5 cm at 0.5 m/s²); the robot has to stop
*before* a person reaches its path, which requires knowing where persons are
going and remembering them after they leave the image.

**1. Tracking on the floor**
([person_tracker.py](dl_autonomous_driving/dl_autonomous_driving/person_tracker.py)).
Each floor position is converted into the world-fixed `odom` frame with the
wheel odometry at the image time stamp
([odometry.py](dl_autonomous_driving/dl_autonomous_driving/odometry.py)). In
the camera frame a standing person would seem to move whenever the robot
turns. A constant-velocity Kalman filter per person estimates position and
velocity. The measurement noise grows with distance (forward with distance²,
[camera_model.py](dl_autonomous_driving/dl_autonomous_driving/camera_model.py)).
Detections are assigned to tracks by Mahalanobis distance inside a 99 %
chi-square gate.

**2. Persons outside the image.** A track confirmed by 3 detections that
leaves the camera view (beside the robot, or below the image) is predicted
for 3 s instead of being deleted. A track inside the view that is no longer
detected is deleted after 3 frames; a single false detection is dropped
immediately. For tracks out of view, a second hypothesis is checked: the
person turns around now and comes back, as the walkers do at the end of their
paths.

**3. Driving corridor**
([corridor.py](dl_autonomous_driving/dl_autonomous_driving/corridor.py)). The
corridor is the area the robot will drive over next: 1 m long, ±0.45 m wide
(robot half width + person radius + margin), bent like the lane follower's
current command. Every track is predicted in 0.1 s steps over 1.5 s. The
robot stops if a predicted position comes closer to the corridor centre line
than the half width plus an uncertainty margin (1 σ, at most 0.3 m).

**4. Decision**
([stop_logic.py](dl_autonomous_driving/dl_autonomous_driving/stop_logic.py)).
STOP while there is a conflict; DRIVE again 0.5 s after the corridor became
free. Fail-safe: STOP if the detector sends nothing for 3 s (also at startup
while the models load). While stopped, zero velocity is published at 20 Hz.

All values and their justification (walker speeds, braking distance, system
delay, camera geometry) are in
[person_stop.yaml](dl_autonomous_driving/config/person_stop.yaml).

| Topic | Type | Content |
| --- | --- | --- |
| `/person_detector/detections` (in) | `vision_msgs/Detection2DArray` | person floor positions |
| `/camera/camera_info` (in) | `sensor_msgs/CameraInfo` | field of view |
| `/odom` (in) | `nav_msgs/Odometry` | wheel odometry |
| `/cmd_vel_lane` (in) | `geometry_msgs/TwistStamped` | lane follower command |
| `/cmd_vel` (out) | `geometry_msgs/TwistStamped` | gated command to the robot |
| `/person_stop/stop` (out) | `std_msgs/Bool` | true while stopped |
| `/person_stop/status_image` (out) | `sensor_msgs/Image` | status label + bird's-eye view |
| `/person_at_stairs/at_stairs` (in) | `std_msgs/Bool` | walker at the stairs (6.4) |
| `/person_at_stairs/stairs_visible` (in) | `std_msgs/Bool` | stairs in view (6.4) |

### 6.4 Special case at the stairs (`person_at_stairs`, `stairs_crossing`)

**Problem.** Near the stairs, a walker crosses the lane back and forth. The
normal corridor check (6.3) lets the robot creep closer to the walker's line
with every pass (see the table in 7.).

**Solution.** The robot waits in front of the walker's line and crosses once
the camera shows the person at the stairs. No timing of the walker is used:

1. **Person at the stairs?**
   ([person_at_stairs.py](dl_autonomous_driving/dl_autonomous_driving/person_at_stairs.py),
   node `person_at_stairs`). A YOLO11s fine-tuned on the warehouse stairs
   (`models/yolo11s_stiegen.pt`, trained with `tools/stiegen_dataset.py`)
   finds the stairs and its side of the image. The node reuses the person
   boxes of `person_detector` and the line mask of `yellow_line_unet`. A
   person whose image line to the robot crosses a yellow line is on the
   stairs side or the other side; otherwise it is in the lane. The state
   "person at the stairs" is set after 3 images on the stairs side, or when
   a person walking towards the stairs leaves the image on that side. It is
   kept while the person is out of view. This logic is ported unchanged
   from `tools/person_bei_stiege.py`; on 4834 recorded images both give
   identical results.
2. **Where to wait**
   ([stairs_crossing.py](dl_autonomous_driving/dl_autonomous_driving/stairs_crossing.py),
   inside `person_stop`). After the stairs come into view at most 4 m away
   (distance from the bottom of the stairs box projected onto the floor, as
   for persons; stairs farther in the background are ignored), every crossing
   of the robot's axis (= the middle of the lane) by a tracked person
   within 3 m is stored in the odom frame as the crossing point. Once the
   robot front is 0.5 m before it, `person_stop` holds.
3. **When to go.** The robot drives on when the person arrives at the
   stairs *while it is waiting at the line*. If the person is already at
   the stairs when the robot gets there (seen when approaching from behind
   the stairs: the normal check holds the robot far before the line), it
   waits until the person has come back and gone to the stairs again.
   When the stairs appear on the other side of the image (robot comes from
   the other direction), the image logic resets its state. While crossing, persons out of view are not assumed to turn
   around, and the normal corridor check stays active. If the person leaves
   the stairs before the robot front reaches the line, the robot waits
   again. Fallback: after 30 s of waiting the normal behaviour applies.

Without the `person_at_stairs` node (`stairs:=false`) the robot behaves as
in 6.3. The crossing point is drawn as a magenta line in the bird's-eye
view; the status shows `stairs: approach / wait / pass`. Parameters and
their justification: `stairs:` in
[person_stop.yaml](dl_autonomous_driving/config/person_stop.yaml) and
[person_at_stairs.yaml](dl_autonomous_driving/config/person_at_stairs.yaml).
`/person_at_stairs/debug_image` shows zones and state.

## 7. Tests and evaluation

```bash
source setup_env.sh
cd dl_autonomous_driving && python3 -m pytest test
```

47 tests: floor projection, odometry, tracker, camera model, corridor, stop
decision, stairs image logic and stairs state machine, plus `flake8` and
`pep257` style checks.

**Distance estimation**, validated against the scripted trajectory of
`warehouse_walker` (for evaluation only; robot standing at its spawn pose,
367 detections):

| True distance | Mean error | Std. dev. |
| --- | --- | --- |
| 4–5 m | −0.28 m (−6 %) | 0.20 m |
| 5–6.5 m | −0.64 m (−11 %) | 0.22 m |
| 6.5–8 m | +0.01 m (0 %) | 0.28 m |
| 8–9 m | −0.23 m (−3 %) | 0.34 m |

The negative bias is expected: the reference is the actor's body centre,
while the box bottom marks the foot closest to the camera.

**Speed** (RTX 4060): 12–15 ms YOLO inference per frame. In the full system
the detector processes 5–9 frames/s, limited by Gazebo delivering camera
frames, not by the networks. Gazebo occasionally pauses camera frames for
more than 1 s; `person_stop` logs every gap above 0.5 s.

**Stopping for persons**, tested with simulated messages (robot driving at
0.2 m/s towards a person crossing its path 2 m ahead at 1.35 m/s, 7
detections/s; "stall" = no camera frames while the person is near the path):

| Walker | Camera stall | Closest approach | Result |
| --- | --- | --- | --- |
| back and forth without pauses (worst case) | no / yes | 1.49 m / 1.28 m | safe; the robot waits about 0.5 m before the walker's line |
| real `warehouse_crossing_walker` timing | no / yes | 0.25 m / 0.25 m | stops correctly for the first pass, but drives on during the walker's 1.4 s pause and gets too close on the next pass |

These tests do not replace a test in the full Gazebo simulation (see 8.).

## 8. Further work

**Driving decision**

- [ ] **Crossing decision near a walker's line.** First version for the
  stairs walker in 6.4; still to be tested in the full Gazebo simulation.
  Once the robot is within
  about 0.6 m of a walker's line, the camera no longer sees the line to the
  side. The robot then needs about 4 s to pass it, and the crossing walker
  can return within 4 s (see the table in 7.). Options: remember where
  persons crossed the corridor and stop at least ~0.8 m before such a point
  until there is time to pass; or drive on right after a person has passed,
  only if they were seen walking towards the far end of their path.
- [ ] **Test `person_stop` in the full Gazebo simulation** with both walkers
  and record the closest approach per pass for the evaluation.
- [ ] **Speed ramp after a stop.** The lane follower does not know it was
  stopped and continues at its previous speed.
- [ ] **Slower driving near persons** (e.g. 0.1 m/s while a track is within
  2.5 m) as an extra safety margin.
- [ ] **Fine-tune YOLO on persons from the simulation**, especially partly
  visible ones at the image border, which the pretrained model detects late.
- [ ] Confirm with the instructor that wheel odometry (`/odom`) is allowed;
  it is the robot's own sensor, not the simulation pose.

**Robustness**

- [ ] Find the cause of the Gazebo camera frame pauses (> 1 s), e.g. by
  running without the Gazebo GUI and RViz.
- [ ] Set `use_sim_time` for the `detect` and `spur_folgen` nodes, like the
  other nodes.

**Clean-up before submission** (unused code is penalised)

- [ ] Remove or justify the unused prototypes: `src/yolo_detector` (earlier
  person detector), `kantenerkennung.py` and its `kantenerkennung` node,
  `kreise.py`, `test_trajektorie.py`.
- [ ] Update outdated comments in `yellow_line_unet` that mention the conda
  environment `unet` (now `.venv`) and the default path in `common.py`
  (another developer's machine).

**Deliverables**

- [ ] PowerPoint presentation (10 min) and demonstration video of the full run.
- [ ] Submission `.zip` named `MVSR-Lab_Autonomes-Fahren_DL_<Name1>_<Name2>.zip`
  (code, README, presentation, video), without `build/`, `install/`,
  `log/` and `.venv/`.
- [ ] Final check: installation on a clean machine using only this README.

## 9. Third-party components

- [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/) and
  [Gazebo Harmonic](https://gazebosim.org/)
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), with
  COCO-pretrained weights `yolo11s.pt` (AGPL-3.0)
- [PyTorch](https://pytorch.org/)
- [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)
- [OpenCV](https://opencv.org/) 4.12
- `warehouse_world` simulation package provided by the course
