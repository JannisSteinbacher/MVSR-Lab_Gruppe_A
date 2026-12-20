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
| Stop in time, wait while blocked, drive on when free | `person_stop` plans the speed along the lane follower's path; a short corridor stops it at once |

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
  yellow_line_unet/spur_folgen  ◄── person boxes (occlusion) ────┤
                 │      ▲ /odom (both)                           ▼
                 │ /cmd_vel_lane, /lane/path  dl_autonomous_driving/person_stop
                 └──────────────────────────► (tracking, prediction, speed planning,
                                               learned crossing points)
                                                                 │ /cmd_vel
                                                                 ▼
                                                    TurtleBot3 in Gazebo
```

- The **lane follower** decides where to drive. It publishes its command on
  `/cmd_vel_lane` (remapped from `/cmd_vel` by the launch file) and the path
  it is about to follow on `/lane/path`.
- **`person_stop`** decides how fast to drive. It plans the speed along
  that path so that the robot passes in front of or behind every predicted
  person; the steering is scaled to keep the lane follower's curve. A short
  corridor right ahead of the robot stops it at once if a person is
  predicted to enter it.
- The lane follower also reads the person detections: the floor area a
  person hides is treated as "not seen", so the path does not run through
  the gap a person leaves in a yellow line (6.1).
- **`person_at_stairs`** (not drawn) tells `person_stop` when the walker at the
  stairs is at the stairs, so the robot knows when to cross its line (6.4).
- Three `rqt_image_view` windows open: the status view (camera image with
  person boxes, a red **STOP** / green **DRIVE** label and a bird's-eye view
  of the corridor and the tracked persons), the stairs debug view and the
  lane follower's bird's-eye view. Each can be switched off (5.1).

There is **one launch file for the whole system**,
`dl_autonomous_driving/launch/autonomous_driving.launch.py`. It includes
`person_detection.launch.py` (simulation + person detector) and
`yellow_line_unet/spur_folgen.launch.py` (U-Net + lane follower); those two
only need to be started on their own for debugging (5.2).

## 2. Repository structure

The repository root is the colcon workspace root.

```
MVSR-Lab/
├── dl_autonomous_driving/            our ROS 2 package (ament_python)
│   ├── dl_autonomous_driving/
│   │   ├── person_detector_node.py   node: camera -> person detections + floor positions
│   │   ├── yolo_person_detector.py   YOLO wrapper (person class only)
│   │   ├── ground_projection.py      pixel -> floor position (pinhole model, pitch compensated)
│   │   ├── person_stop_node.py       node: plans /cmd_vel around predicted persons
│   │   ├── person_tracker.py         Kalman tracking of persons in the odom frame
│   │   ├── camera_model.py           detection -> floor position + uncertainty, field of view
│   │   ├── corridor.py               path prediction vs. driving corridor
│   │   ├── st_planner.py             speed planning in space and time
│   │   ├── map_of_dynamics.py        learned walking routes and crossing points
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
│   ├── models/                       YOLO weights: yolo11s.pt (downloaded by install.sh),
│   │                                 yolo11s_stiegen.pt (stairs, not in git, see 3.3)
│   ├── README.md                     detailed description (German)
│   └── test/                         unit tests, flake8, pep257
├── src/
│   ├── warehouse_world/              provided simulation (Gazebo world, TurtleBot3 + camera)
│   ├── yellow_line_unet/             U-Net line segmentation + lane following (ament_python)
│   │   ├── models/yellow_lines_unet.pt    trained U-Net
│   │   ├── data/                     training images + masks
│   │   ├── README.md                 detailed description (German)
│   │   ├── test_trajektorie.py       offline test of the path search on stored images
│   │   └── notused/                  earlier prototypes, not built (see 8.)
│   └── yolo_detector/                earlier person detector prototype, not used (see 8.)
├── tools/                            offline scripts for the stairs special case:
│                                     dataset + training, model test, image logic prototype
├── Theory/                           project description and course material
├── install.sh                        one-shot installation + build
├── setup_env.sh                      environment for every new terminal
└── requirements.txt                  Python packages for the virtual environment
```

The folders `vlm_bilder/`, `stiegen_test_bilder/`, `person_stiege_bilder/` and
`querung_125936/` hold recorded images and a ROS bag's metadata from
development; no code of the system uses them (see 8.).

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

**Stairs model.** The stairs special case (6.4) needs the fine-tuned
`yolo11s_stiegen.pt`. It is **not** in the repository (`*.pt` in
`dl_autonomous_driving/models/` is ignored by git) and `install.sh` does not
download it. Copy it into `dl_autonomous_driving/models/` and run
`colcon build` again, or retrain it with `tools/stiegen_dataset.py`. Without
it, `person_at_stairs` stops at startup with `Stairs model not found`; start
the system with `stairs:=false` instead.

### 3.4 Check the installation

```bash
source setup_env.sh
cd dl_autonomous_driving && python3 -m pytest test && cd ..
ros2 launch dl_autonomous_driving autonomous_driving.launch.py
```

All tests must pass. After the launch, Gazebo, RViz and the three image
windows open; once the models are loaded (a few seconds), the label switches
from STOP ("no detector data") to DRIVE and the robot starts following the
lane. (Without the stairs model, add `stairs:=false`, see 3.3.)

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
| YOLO11s stairs weights `yolo11s_stiegen.pt` | fine-tuned by us | copy manually (3.3) |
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
| `show_stairs_debug` | `true` | `person_at_stairs` debug view (zones, stairs box, state) |
| `show_lane_debug` | `true` | lane follower's bird's-eye view (skeleton, path, junction exits) |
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
  `no detector data`), and the planned speed and the chosen
  profile, e.g. `0.12 m/s: stop at 0.85 m | yield to 3`.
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

Without the person detector, the occlusion handling and the plausibility
check of the lane follower (6.1) are inactive; line memory and path
trimming still work.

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
  chosen at random. A junction that has been passed is ignored until the
  robot has driven 1.5 m (`revisit_dist`), so it is not chosen twice in a
  row; coming back later (e.g. after a dead end) it is chosen again.
- **WAND**: both lines end at the same height with nothing behind them; the
  robot stops in front of the line ends, turns by 180° and follows again.

**Persons on the lines.** A person standing on or in front of a yellow line
leaves a gap in the mask. Without care, the free area and the path run out
of the lane through that gap. Four measures (details in the
[yellow_line_unet README](src/yellow_line_unet/README.md), section 6.3):

- **Occlusion** (`occl_hold` 0.5 s): the person boxes from
  `/person_detector/detections` are projected into the bird's-eye view. The
  area they hide counts as *not seen*, like the area outside the image:
  neither free nor a wall. The path ends where it would touch such an area,
  and no dead end is assumed behind hidden line ends. (Treating it as a wall
  instead split the lane into two branches and created false junctions: 5
  on 744 recorded images with persons, 0 with the "not seen" approach.)
- **Line memory** (`line_hold` 4 s): for persons the detector misses, the
  line masks of the last 4 s are moved into the current view with the
  odometry, and line pieces missing now are filled in.
- **Trimming the stored path** (`line_clear` 0.1 m): a stored path that
  comes closer than 0.1 m to a line seen now is cut before that point, so a
  wrong path once stored is not driven to its end.
- **Plausibility check** (`max_dev` 0.25 m over the first 1.2 m), only while
  a detected person hides part of the view: a new path that deviates more
  from the stored one is rejected.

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

Exception: if the map of dynamics (6.) knows when the person returns to a
learned crossing (learned return time or pause), and a person out of view is
walking away from that crossing along its line (at most 0.75 m beside it),
the turn-around hypothesis is dropped for that person, in the planner and
in the corridor; the crossing is blocked from the expected return instead.
In front of the line the camera sees only ±0.25 m of it, so the hypothesis
used to block the path for 3 s although the walker returns only after
6–8 s, and the robot missed the long gap. Such a person is also predicted
with the learned walking speed of the crossing instead of the tracker's
estimate, which after only 0.3–0.5 s in view was often half the real speed
(0.71 instead of 1.35 m/s) and kept the person in the corridor 0.4 s too
long. The status shows `no turn-around: <track IDs>`.

**Approach hypothesis for new persons.** The velocity of a new track is
known only after 3–4 detections (about 0.5 s); until then the filter
predicts a standing person. A person stepping out from behind a corner is
already about 0.7 m further, usually on the lane. Visible tracks with an
unknown velocity (fewer than 4 detections, or velocity σ above 0.7 m/s) are
therefore also assumed to walk straight towards the nearest point of the
path at 1.35 m/s (`approach_speed`; 0 switches it off), so corridor and
planner react at the first detection. The hypothesis applies only during the
first 0.5 s of a track (`unknown_time`): far away the velocity never becomes
precise (σ ≈ 0.8 m/s at 5.5 m), and without the limit a walker pacing its
line 5.5 m ahead blocked the robot for as long as it was in view.

**3. Hard-stop corridor**
([corridor.py](dl_autonomous_driving/dl_autonomous_driving/corridor.py)). The
corridor is the area the robot drives over right away: 0.6 m along the
planned path, ±0.45 m wide (robot half width + person radius + margin).
Every track is predicted in 0.1 s steps over 0.8 s (braking 0.45 s + about
0.2 s latency). The robot stops at once if a predicted position comes closer
to the corridor centre line than the half width plus an uncertainty margin
(1 σ, at most 0.3 m). It is the safety net under the speed planner (5.).

**4. Decision**
([stop_logic.py](dl_autonomous_driving/dl_autonomous_driving/stop_logic.py)).
STOP while there is a conflict in the corridor; free again 0.5 s after the
corridor became free, then the planner decides the speed. Fail-safe: STOP if
the detector sends nothing for 3 s (also at startup while the models load).

**5. Speed planning**
([st_planner.py](dl_autonomous_driving/dl_autonomous_driving/st_planner.py)).
STOP/DRIVE alone cannot pass *in front of* a person who is still far away,
and it drives on at full speed right after a stop. The planner keeps the
lane follower's path and only chooses the speed (path–velocity
decomposition):

- The path from `/lane/path` (3 m, in 0.05 m steps) and the next 4 s (in
  0.1 s steps) form a grid of path position × time (ST graph). Every track is
  predicted as in 3. and marks the cells where it is closer to the path than
  the half width plus its uncertainty. Each blocked cell is widened by
  ±0.5 s for latency and prediction errors.
- Candidates: 12 constant target speeds between 0 and the lane follower's
  speed, plus "stop 5 cm before the first blocked cell", all with the
  acceleration limit (0.5 m/s²). The one that gets furthest in 4 s without
  touching a blocked cell wins. So the robot drives on if it passes in
  front of a person in time, slows down to arrive after the person has
  passed, or stops in front of the person's route.
- Once the robot has decided to let a person pass first, it keeps that
  decision until the person has left the path, so a slightly changed
  prediction cannot make it start in front of the person after all.
- The steering of the lane follower is scaled with the speed, so the robot
  stays on the same curve. The hard-stop corridor (3.) and the stop logic
  (4.) stay active as a safety net.

**6. Learned crossing points, map of dynamics**
([map_of_dynamics.py](dl_autonomous_driving/dl_autonomous_driving/map_of_dynamics.py)).
The camera sees only 60°, so a walker coming from the side is often seen too
late. The robot therefore learns where and how often persons walk:

- Every confirmed, detected track adds a pass to the 0.25 m cell it enters
  (with direction, speed and time). Counts halve every 10 minutes.
- A point of the planned path is a **learned crossing** if persons passed
  near it at least twice, mostly across the path (> 45°). The rhythm of the
  walker is learned from the times between passes (alternating pauses, e.g.
  8 s and 4 s, are predicted from the interval before the last one).
- **Hold point.** The crossing is blocked from the nearest part of the
  walker's line: the first cell crossed at least twice on its own, or a
  learned pause spot inside the crossing (e.g. the corner where the square
  walker steps onto the lane and turns). The robot's front keeps 0.3 m
  (`hold_clearance`) to the body edge of a person there (radius 0.25 m),
  i.e. it waits 0.55 m before the cell centre. Before, a corner merged with
  a curve of the path behind it was reported in the curve, and the robot
  waited on the corner, right on the walker's line.
- **The hold point stays in place** (`CrossingMemory`). Once it is 1 m ahead
  or closer, the crossing is fixed in the odom frame; later reports of the
  same crossing keep the map's rhythm and return times but this position.
  Otherwise the 0.25 m cells moved it by 0.1–0.2 m per cycle, and the
  waiting robot crept about 8 cm closer with every pass (recorded: 12 cm
  instead of 0.3 m to the body edge at the end). A crossing not reported for
  2 s is forgotten.
- **Start with a margin, then commit.** The robot starts across a learned
  crossing only if it is across 0.5 s (`free_margin`) plus the planner's
  0.5 s time buffer before the expected return. Once it has started, the
  crossing is `committed` and no longer blocked, so the robot does not stop
  half-way on the walker's line. The decision is dropped if the robot
  stands for 0.5 s (`COMMIT_HOLD`, e.g. held by the corridor for a person
  the camera sees). Why only 0.5 s: after walking to its 5.4 s end the
  crossing walker leaves a gap of about 8 s, the robot needs 5.2 s from the
  hold point plus 0.5 s buffer; with a 1 s margin it missed every gap and
  waited a full 12 s cycle.
- Approaching a learned crossing, the robot drives at most 0.12 m/s while
  the walker's line is 1.5–0.8 m ahead, so the camera has more time to see
  a walker.
- If the walker passed there recently and the camera cannot see the walker's
  line on both sides far enough, the crossing is blocked in the ST graph
  from the expected next pass on (a "phantom" person). The robot crosses
  only in a gap of the walker's rhythm, and at full speed. Crossing from a
  standstill in front of the line takes about 6 s, longer than the 4 s
  horizon: if the next pass is expected beyond the horizon but before the
  robot could be across, the crossing is blocked anyway, so the robot does
  not drive into it and stop on the walker's line.
- **How long persons stay away.** Two things are learned:
  - *Return time per direction*: when a cell is passed again in the
    opposite direction, the time since the previous pass is stored for the
    direction of that pass (walk out + pause + walk back). This needs only
    the crossing itself in view, which is all the camera sees when the lane
    crosses a walker's line at a right angle.
  - *Pauses*: a track seen walking, then standing (below 0.4 m/s) and then
    walking off (0.5 m away) adds its pause duration to that spot, and
    whether it turned back. A track that was measured standing for less than
    half of the time only slowed down (e.g. turning at a corner) and does not
    count.

  The crossing walker pauses 5.4 s at one end of its line and 1.4 s at the
  other (both incl. turning). The next pass is then predicted, in this order:
  from a person **seen standing** at a pause spot (end of the learned pause,
  0.9 × the shortest one seen, plus the walk back; this also applies while
  the line is in view, because the tracker cannot know when somebody starts
  walking); from the **learned return time** for the direction of the last
  pass (the shortest of the last 8, taken from the map cell at the robot's
  path: farther along the walker's line the person turns back sooner; the
  planner's 0.5 s time buffer is the margin); or from a **pause spot ahead** of the last pass
  where persons turn back (walk there, pause, walk back). So after the walker
  passed towards the 5.4 s end, the robot knows it has about 7 s to cross;
  towards the other end, it waits. If the person does not come back as
  learned, the prediction is dropped and the rhythm applies again.
- **Release after a person has passed.** The map remembers which track
  passed the crossing last and where it was measured last. Even if it turns
  around at once, it is back at the earliest after
  (distance − 0.45 m) / walking speed; if that is later than rhythm or
  return time, this bound applies. While the camera sees the person walk
  away, the free window grows; out of view it counts down from the last
  measurement. This helps most with a person passing in one direction whose
  rhythm is not learned yet: the default rhythm (0.7 × 4 s) would block the
  crossing again 2.8 s after the pass. The bound applies only to that one
  person; others in view are handled by the tracker. Status example:
  `track 5 left, 3.2 m away, back in 2.8 s`.
- **Diagnosis in the log.** When the state or the source of the prediction
  of a learned crossing ahead changes, `person_stop` logs one line, e.g.
  `learned crossings: s=1.20 m: blocked from 1.4 s (default rhythm 4.0 s, in 1.4 s)`.
  States: `blocked`, `free` (robot is across before the next pass),
  `in view` (camera sees the approaches), `idle` (nobody crossed recently),
  `on it` (robot is already on the crossing), `committed`. If the planner
  finds no free profile, it names what blocks even standing still, e.g.
  `no free profile, braking: track 3 (approaching) at 0.4 s`.
- New tracks start with the typical walking velocity of their cell instead
  of zero, so their prediction is right after the first detections.
- Every run starts with an **empty map** and learns from scratch (the most
  general case: nothing is known about the persons beforehand). The map is
  saved every minute and on shutdown to
  `~/.ros/dl_autonomous_driving/map_of_dynamics.json` for inspection. With
  `mod.load_on_start: true` the next run continues with it; it is in the
  odom frame, so this only fits runs from the same spawn pose.

All values and their justification (walker speeds, braking distance, system
delay, camera geometry) are in
[person_stop.yaml](dl_autonomous_driving/config/person_stop.yaml).

| Topic | Type | Content |
| --- | --- | --- |
| `/person_detector/detections` (in) | `vision_msgs/Detection2DArray` | person floor positions |
| `/camera/camera_info` (in) | `sensor_msgs/CameraInfo` | field of view |
| `/odom` (in) | `nav_msgs/Odometry` | wheel odometry |
| `/cmd_vel_lane` (in) | `geometry_msgs/TwistStamped` | lane follower command |
| `/lane/path` (in) | `nav_msgs/Path` | lane follower's path ahead (odom frame) |
| `/cmd_vel` (out) | `geometry_msgs/TwistStamped` | command to the robot |
| `/person_stop/stop` (out) | `std_msgs/Bool` | true while stopped |
| `/person_stop/status_image` (out) | `sensor_msgs/Image` | status label + bird's-eye view |
| `/person_stop/st_graph` (out) | `sensor_msgs/Image` | ST graph: blocked cells, candidate and chosen speed profiles |
| `/person_stop/map_of_dynamics` (out) | `nav_msgs/OccupancyGrid` | passes per cell (odom frame, for RViz) |
| `/person_stop/map_of_dynamics_arrows` (out) | `visualization_msgs/MarkerArray` | main walking direction per cell, learned pause spots with durations |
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
in 6.3. A hold of the stairs special case has priority over the
speed planner (zero is sent); in `pass` the planner and the learned
crossings (6.3, parts 5 and 6) still decide the speed. The crossing point is drawn as a magenta line in the bird's-eye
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

95 tests (all passing on 2026-12-20): floor projection, odometry, tracker,
camera model, corridor (incl. a person walking away out of view with the
learned speed), stop decision, stairs image logic and stairs state machine,
ST speed planner (stop before a standing person, pass in front of / wait for
a crossing person, keep and release a yield decision, brake for an oncoming
person) and map of dynamics (learn a crossing and its rhythm, walking along
the path is no crossing, decay, velocity prior, save/load, learn pauses and
return times per direction, return of a person seen pausing, overdue
returns, slowing down is no pause, crossings blocked beyond the horizon,
hold point 0.3 m before the walker's line, a crossing close ahead stays in
place while a far one follows the map, forgetting after 2 s, two crossings
kept apart), plus `flake8` and `pep257` style checks. The lane follower
(`yellow_line_unet`) has no unit tests; `test_trajektorie.py` runs its path
search offline on stored images.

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

> The simulation runs below were recorded **before** the changes of
> 2026-12-19 (hold point, `CrossingMemory`, commit, release after passing,
> no turn-around when leaving a crossing, `unknown_time`, occlusion handling
> in the lane follower). They have not been repeated since (see 8.).

**Full simulation, mode `stop` vs. `st`** (`stop`, STOP/DRIVE only with a
1 m / 1.5 s corridor, was the previous behaviour; it has since been removed):
same seed (7) and start pose,
360 s simulated time each, both walkers active. Evaluation only: the robot
pose comes from Gazebo, the walker positions from their scripted waypoints
in the world file. Distances are centre to centre; below about 0.35 m (robot
half length 0.1 m + person radius 0.25 m) the two touch. The `st` run
started with the map of dynamics learned in the `stop` run.

| Mode | Driven | Standing | Closest to `warehouse_walker` | Closest to `warehouse_crossing_walker` | Approaches below 0.6 m |
| --- | --- | --- | --- | --- | --- |
| `stop` | 64.0 m | 9 % | 0.09 m | 0.03 m | 5 |
| `st` | 60.4 m | 9 % | 0.49 m | 0.61 m | 1 |

In mode `stop` both near-collisions happen while the robot drives at
0.16–0.20 m/s: the square walker turns its corner at (4, 4) into the robot,
and the crossing walker comes back while the robot is on its line. In mode
`st` the robot stands still at both moments.

**Speed planner (`st`) with pause and return learning, empty map per run**
(`mod.load_on_start: false`, the default), 360 s each:

| Seed | Driven | Standing | Closest to `warehouse_walker` | Closest to `warehouse_crossing_walker` | Below 0.6 m while driving |
| --- | --- | --- | --- | --- | --- |
| 7 | 53.1 m | 12 % | 0.52 m | 0.54 m | 1 |
| 3 | 48.8 m | 22 % | 0.34 m | 0.58 m | 1 |

Both runs learn the crossing walker's pauses within the first minutes:
5.0–5.7 s at the south end of its line and 1.0–1.5 s at the north end. All
other approaches below 0.6 m happen while the robot stands and the walker
passes it. The two while driving:
- seed 7, 0.54 m: the robot has crossed the line and the walker passes
  behind it.
- seed 3, 0.34 m: the robot drives south across the square walker's path at
  (3.2, 0). The walker comes from the side, outside the 60° camera view, and
  passes just behind the robot. A camera-only robot cannot see this.

The square walker's 0.5 s corner turn is still sometimes learned as a
1.0–1.4 s pause; it does not turn back there, so it gives no return
prediction. An intermediate version took return times from the map cell
passed last, which is farther along the walker's line, and multiplied them
by 0.9. That underestimated the gap after the walker heads to the south end
by about 2 s, so the robot did not cross and stood 70 % of the time; fixed
by taking the cell at the robot's path and dropping the factor for return
times. Two seeds per configuration; more are still open (see 8.).

## 8. Further work

**Driving decision**

- [x] **Crossing decision near a walker's line.** Speed planner: learned
  crossing points with the walker's rhythm (6.3, part 6), in addition to the
  stairs special case (6.4).
- [x] **Test `person_stop` in the full Gazebo simulation**: first comparison
  `stop` vs. `st` in 7.
- [ ] **More simulation runs** (several seeds, longer runs) for the
  evaluation, with the closest approach per pass. The runs in 7. predate the
  changes of 2026-12-19 and must be repeated.
- [x] **Speed ramp after a stop.** The planner accelerates with 0.5 m/s².
- [x] **Slower driving near persons.** The planner slows down in front of
  predicted persons and before learned crossings.
- [ ] **Stairs special case and learned crossings** handle the same walker
  twice. If the learned crossings prove themselves in more runs, the stairs
  special case could be dropped (one model less).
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

- [ ] Remove or justify the unused prototypes:
  - `src/yolo_detector` (earlier person detector). It is still built by
    `colcon build` and was even extended on 2026-12-18 (YOLO26 pose +
    ByteTrack) and 2026-12-19 (24 MB `yolo26s-pose.pt` committed), but no
    launch file or node of the system uses it or its `/yolo/*` topics. With
    it, the `lap` entry in `requirements.txt` (only for its ByteTrack) and
    `yolo11n.pt` can go.
  - `src/yellow_line_unet/notused/` (`kantenerkennung.py`, `kreise.py`).
  - `test_trajektorie.py`: keep as offline test tool, or remove.
- [ ] Remove the development data that no code uses: `vlm_bilder/` (118 MB
  of camera frames with a `labels.csv`), `stiegen_test_bilder/` and
  `person_stiege_bilder/` (output folders of `tools/yolo_stiegen_test.py`
  and `tools/person_bei_stiege.py`), and `querung_125936/` (metadata of a ROS
  bag whose `.mcap` is not in the repository).
- [ ] **Stairs model distribution.** `yolo11s_stiegen.pt` is not in git and
  not downloaded by `install.sh`, so a clean install cannot run the default
  launch (`stairs:=true`). Commit it (e.g. as an exception in `.gitignore`)
  or host it and download it in `install.sh`.
- [ ] Update outdated comments in `yellow_line_unet` that mention the conda
  environment `unet` (now `.venv`: `scripts/*`, `package.xml`) and the
  default path in `common.py` (`~/Documents/Auto/ros2_ws/...`, another
  developer's machine).
- [ ] The topic table of the `yellow_line_unet` README does not list the new
  input `/person_detector/detections` (occlusion).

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
