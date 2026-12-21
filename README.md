# MVSR Lab – Autonomous Driving (Deep Learning approach)

Camera-based autonomous driving of a TurtleBot3 Burger in the provided Gazebo
warehouse world. The robot follows the course marked by yellow floor lines,
detects the walking persons, stops before a crossing, learns how long the
person stays away and crosses by itself once the person cannot be back in
time.

All perception comes from the RGB camera. The robot's pose from the
simulation is **not** used for any driving decision; only the robot's own
wheel odometry (`/odom`) is used.

| Requirement (project description, 2.1) | Implementation |
| --- | --- |
| Camera-based perception | U-Net line segmentation, YOLO11s person detection |
| Drive the course autonomously, stay between the yellow lines | `spur_folgen`: bird's-eye view, lane centreline, pure pursuit |
| No simulation pose for driving decisions | only camera + wheel odometry |
| Detect persons, avoid collisions | `person_detector` + `person_stop` (tracking in the odom frame, map of dynamics, emergency stop corridor) |
| Stop in time, wait while blocked, drive on when free | `person_stop` stops before each crossing, learns the gaps between the walker's passes and crosses only in a long enough gap |

## Contents

1. [System overview](#1-system-overview)
2. [Repository structure](#2-repository-structure)
3. [System requirements](#3-system-requirements)
4. [Installation on a new machine](#4-installation-on-a-new-machine)
5. [Dependencies](#5-dependencies)
6. [Running](#6-running)
7. [How it works](#7-how-it-works)
8. [Evaluation](#8-evaluation)
9. [Limitations and possible improvements](#9-limitations-and-possible-improvements)
10. [Third-party components](#10-third-party-components)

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
                 └──────────────────────────► (tracking, map of dynamics, crossings,
                                               learned gaps, emergency stop)
                                                                 │ /cmd_vel
                                                                 ▼
                                                    TurtleBot3 in Gazebo
```

- The **lane follower** decides where to drive. It publishes its command on
  `/cmd_vel_lane` (remapped from `/cmd_vel` by the launch file) and the path
  it is about to follow on `/lane/path`.
- **`person_stop`** decides how fast to drive. When a person crosses the
  path ahead, or the map of dynamics knows a crossing there, the robot stops
  in front of it, watches the person and learns the time between passes
  ("gaps"). It crosses at full speed once the person cannot be back before
  the robot is across. The steering is scaled to keep the lane follower's
  curve. A short corridor right ahead of the robot stops it at once if a
  person is predicted to enter it.
- The lane follower also reads the person detections: the floor area a
  person hides is treated as "not seen", so the path does not run through
  the gap a person leaves in a yellow line (7.1).
- Two `rqt_image_view` windows open: the status view (camera image with
  person boxes, a red **STOP** / green **DRIVE** label, the state, the mode
  and the reason) and the lane follower's bird's-eye view. Each can be
  switched off (6.1).

## 2. Repository structure

The repository root is the colcon workspace root; all packages are in `src/`.

```
MVSR-Lab/
├── src/
│   ├── dl_autonomous_driving/        our ROS 2 package (ament_python)
│   │   ├── dl_autonomous_driving/
│   │   │   ├── person_detector_node.py   node: camera -> person detections + floor positions
│   │   │   ├── yolo_person_detector.py   YOLO wrapper (person class only)
│   │   │   ├── ground_projection.py      pixel -> floor position (pinhole model, pitch compensated)
│   │   │   ├── person_stop_node.py       node: limits /cmd_vel at crossings
│   │   │   ├── person_world.py           detections -> floor positions -> tracks -> map
│   │   │   ├── person_tracker.py         Kalman tracking of persons in the odom frame
│   │   │   ├── camera_model.py           detection -> floor position + uncertainty, field of view
│   │   │   ├── odometry.py               pose buffer for delayed image time stamps
│   │   │   ├── map_of_dynamics.py        learned walking routes, rhythm, pauses, gaps
│   │   │   ├── crossing_watch.py         crossings of the path, passes, gap learning
│   │   │   ├── gap_check.py              robot crossing time (learned), modes, go decision
│   │   │   ├── shared_stretch.py         stretches walked along the path: timetable, window, turn around
│   │   │   ├── crossing_fsm.py           state machine, stop points, emergency stop
│   │   │   ├── mod_ros.py                save/load the map, heatmap and markers for RViz
│   │   │   └── visualization.py          detector debug overlay, STOP/DRIVE status image
│   │   ├── config/
│   │   │   ├── person_detector.yaml      detector parameters incl. justification
│   │   │   ├── map_of_dynamics.yaml      map, tracker and camera parameters incl. justification
│   │   │   └── person_stop.yaml          crossing logic parameters incl. justification
│   │   ├── launch/
│   │   │   ├── autonomous_driving.launch.py   full system
│   │   │   └── person_detection.launch.py     simulation + person detector
│   │   └── models/                       YOLO weights (downloaded by install.sh)
│   ├── driving_evaluation/           measures runs (true pose, for evaluation only)
│   │   ├── driving_evaluation/
│   │   │   ├── evaluator_node.py         node: records one run, writes the result files
│   │   │   ├── metrics.py                distances, contacts, crossings, course, success criteria
│   │   │   ├── ground_truth.py           true walker positions and yellow lines from the world files
│   │   │   └── summary.py                table over all runs, runs.csv
│   │   ├── config/evaluation.yaml        success criteria and course
│   │   └── launch/evaluate.launch.py     full system + evaluator
│   ├── warehouse_world/              provided simulation (Gazebo world, TurtleBot3 + camera)
│   └── yellow_line_unet/             U-Net line segmentation + lane following (ament_python)
│       └── models/yellow_lines_unet.pt    trained U-Net
├── evaluation_results/               measured runs, one folder per run, and runs.csv (6.3)
├── Presentation/                     project presentation (pptx) and its images
├── install.sh                        one-shot installation + build
├── setup_env.sh                      environment for every new terminal
├── fastdds_shm.xml                   ROS transport buffer for camera images (set by setup_env.sh)
└── requirements.txt                  Python packages for the virtual environment
```

## 3. System requirements

| | Required | Recommended / used for development |
| --- | --- | --- |
| Operating system | Ubuntu 24.04 LTS, 64-bit (x86_64) | same |
| ROS 2 / Gazebo | Jazzy / Harmonic | same |
| OpenCV | 4.12 with Python bindings (built in 4.2) | same |
| Python | 3.12 (part of Ubuntu 24.04) | same |
| GPU | none, both networks also run on the CPU, but much slower | NVIDIA GPU, developed on an RTX 4060 (8 GB) |
| NVIDIA driver | only with an NVIDIA GPU: 580 or newer (PyTorch 2.15 is built for CUDA 13.2) | 580 |
| Graphics | desktop session with OpenGL 3.3 or newer (Gazebo, RViz and image windows) | same |
| Memory | 8 GB, with all other programs closed | 16 GB |
| Free disk space | about 20 GB (the Python environment alone takes 5.6 GB) | 30 GB |
| Other | internet connection and `sudo` rights during the installation | same |

The CUDA toolkit does not have to be installed; PyTorch brings the libraries
it needs. The installed driver version is shown by `nvidia-smi`.

## 4. Installation on a new machine

The steps have to be done once, in this order. Steps 4.1 and 4.2 can be
skipped if ROS 2 Jazzy with the listed packages and OpenCV 4.12 are already
installed.

### 4.1 ROS 2 Jazzy, Gazebo Harmonic and system packages

Set up the official ROS 2 apt repository (from the
[ROS 2 Jazzy installation guide](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html)):

```bash
sudo apt update
sudo apt install -y software-properties-common curl
sudo add-apt-repository -y universe
VERSION=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
  | grep -F "tag_name" | awk -F'"' '{print $4}')
curl -L -o /tmp/ros2-apt-source.deb \
  "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${VERSION}/ros2-apt-source_${VERSION}.noble_all.deb"
sudo dpkg -i /tmp/ros2-apt-source.deb
```

Then install ROS 2, Gazebo Harmonic (comes with `ros-jazzy-ros-gz`) and the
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

### 4.2 OpenCV 4.12

The course requires OpenCV 4.12, but Ubuntu 24.04 ships 4.6, so OpenCV is
built from source with the contrib modules and installed to `/usr/local`
(takes about 20–40 minutes; with 8 GB of memory use `-j4` instead of
`-j"$(nproc)"`):

```bash
sudo apt install -y build-essential cmake pkg-config libgtk-3-dev \
  libavcodec-dev libavformat-dev libswscale-dev python3-dev python3-numpy
mkdir -p ~/opencv_build && cd ~/opencv_build
git clone --depth 1 --branch 4.12.0 https://github.com/opencv/opencv.git
git clone --depth 1 --branch 4.12.0 https://github.com/opencv/opencv_contrib.git
cmake -S opencv -B build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
  -DOPENCV_EXTRA_MODULES_PATH="$PWD/opencv_contrib/modules" \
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

### 4.3 Project

Unpack the submitted `.zip`, open a terminal in the folder that contains
`install.sh` (the repository root) and run:

```bash
bash install.sh
```

With access to the repository, it can be cloned instead of unpacked:
`git clone https://github.com/JannisSteinbacher/MVSR-Lab.git`.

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

### 4.4 Check the installation

```bash
source setup_env.sh
ros2 launch dl_autonomous_driving autonomous_driving.launch.py
```

Gazebo, RViz, the status window and the bird's-eye view open. Once the
simulation and both models are loaded, the label in the status window
switches from STOP (`Detektor schweigt`) to DRIVE and the robot starts
following the lane. `Ctrl+C` in the terminal stops everything.

### 4.5 Troubleshooting

| Problem | Solution |
| --- | --- |
| `ROS 2 Jazzy not found under /opt/ros/jazzy` | do step 4.1 first |
| `cv2.__version__` is not `4.12.0` | do step 4.2; `pip list` in the `.venv` must not show any `opencv-python` package |
| `Package '...' not found` | run `source setup_env.sh` in this terminal; check that `install.sh` finished without errors |
| `YOLO weights not found` | run `bash install.sh` again with an internet connection |
| `Gazebo is already running`, or several robots / jumping poses | close the old server: `pkill -f "gz sim"` |
| Robot stays on STOP with `Detektor schweigt` | wait until the models are loaded; check the images with `ros2 topic hz /camera/image_raw` |
| Very low frame rate | check with `nvidia-smi` that the GPU is used; start with `rviz:=false show_lane_debug:=false` |

## 5. Dependencies

| Component | Version | Installed by |
| --- | --- | --- |
| Ubuntu | 24.04 | – |
| ROS 2 | Jazzy (`ros-jazzy-desktop`) | apt (4.1) |
| Gazebo | Harmonic (`ros-jazzy-ros-gz`) | apt (4.1) |
| TurtleBot3 simulation | `ros-jazzy-turtlebot3-gazebo` | apt (4.1) |
| ROS packages: `rclpy`, `cv_bridge`, `vision_msgs`, `sensor_msgs`, `geometry_msgs`, `nav_msgs`, `std_msgs`, `launch_ros`, `rqt_image_view` | Jazzy | apt / rosdep |
| OpenCV (Python) | 4.12.0 + contrib | source build (4.2) |
| numpy | 1.26 (`<2`, required by `cv_bridge`) | system / venv |
| PyTorch, torchvision | 2.15.0, 0.29.2 | `install.sh` (venv) |
| Ultralytics (YOLO11) | 8.4.215 | `install.sh` (venv, `--no-deps`) |
| segmentation_models_pytorch, timm | 0.6.0, 1.0.31 | `install.sh` (venv) |
| YOLO11s weights `yolo11s.pt` | COCO-pretrained | `install.sh` (download) |
| U-Net weights `yellow_lines_unet.pt` | trained by us | included in the repository |

## 6. Running

In **every new terminal** first:

```bash
source setup_env.sh      # in the repository root: ROS 2 Jazzy + .venv + workspace overlay
```

### 6.1 Full system (demonstration mode)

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
| `show_status` | `true` | status window (camera, STOP/DRIVE, state and reason) |
| `show_lane_debug` | `true` | bird's-eye view of the lane follower |
| `load_map` | `false` | `true`: continue with the saved map of dynamics (same spawn pose only) |
| `stop_params_file` | `config/person_stop.yaml` | parameters of `person_stop` |
| `mod_params_file` | `config/map_of_dynamics.yaml` | map of dynamics, tracker, camera |
| `params_file` | `config/person_detector.yaml` | parameters of the person detector |
| `start_sim` | `true` | `false`: use an already running simulation |

Example: `ros2 launch dl_autonomous_driving autonomous_driving.launch.py seed:=42 rviz:=false`

The status window shows `/person_stop/status_image`:

- the detector's debug image: person boxes with distance, foot points,
  horizon
- top left: red **STOP** or green **DRIVE**
- bottom: state and mode (e.g. `BEOBACHTEN  [WENIG ZEIT]`), the reason
  (e.g. `Lücke nach rechts: 7.3 s >= 6.7 s`, `Person 3 im Übergang`,
  `Notstopp: …`, `Detektor schweigt`), the learned extra crossing time and the
  image delay

RViz (`warehouse_world/config/turtlebot_camera.rviz`) shows the map of
dynamics (`/map_of_dynamics/grid`, `/map_of_dynamics/arrows`) and the
crossings (`/person_stop/crossings`: zone coloured by mode, learned gaps,
stop point).

### 6.2 Individual components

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
check of the lane follower (7.1) are inactive; line memory and path
trimming still work.

Drive the robot manually (e.g. towards the walking persons):

```bash
export TURTLEBOT3_MODEL=burger
ros2 run turtlebot3_teleop teleop_keyboard
```

Useful topics: `/person_stop/stop` (true while stopped), `/person_stop/state`,
`/person_detector/debug_image`, `/yellow_lines/overlay`, `/lane/birdseye`
(shown in RViz).

### 6.3 Measuring runs

The package `driving_evaluation` has two scripts:

| Script | Purpose |
| --- | --- |
| `evaluator` | measures one run; started by `evaluate.launch.py` together with the full system |
| `summary` | prints a table of all measured runs and rewrites `runs.csv` |

**Measure a run.** Start it from the repository root, so that the results
land in `evaluation_results/`:

```bash
ros2 launch driving_evaluation evaluate.launch.py seed:=1
ros2 launch driving_evaluation evaluate.launch.py seed:=2 rviz:=false   # next run
```

This starts the full system (6.1). The measurement begins when the robot
first moves. It ends when the course is completed or after `duration` seconds
of simulation time; then everything is stopped. Ctrl+C also saves the run, but
it then counts as not successful (`ended_early`).

Every argument of 6.1 works here too; additional or different ones:

| Argument | Default | Meaning |
| --- | --- | --- |
| `seed` | `1` | junction choices of the run |
| `duration` | `600.0` | longest run (s of simulation time) |
| `output_dir` | `evaluation_results` | results folder, relative to the current folder |
| `evaluation_file` | `config/evaluation.yaml` | success criteria and course |

Only one Gazebo may run at a time; the launch refuses to start next to
another one (`pkill -f "gz sim"` closes a leftover server).

**Compare the runs.**

```bash
ros2 run driving_evaluation summary                    # evaluation_results/
ros2 run driving_evaluation summary path/to/results    # another folder
```

The table has one row per run. Below it are the success rate with its 95 %
confidence interval, the smallest distance to a person and the total number
of collisions, crossings and touched lines. To compare two variants, give each
its own folder, e.g. `output_dir:=evaluation_results/v_max_015 v_max:=0.15`,
and call `summary` for each folder.

**Success criteria.** A run is successful if none of these apply; those that
do are listed under `failed`:

| `failed` | Meaning |
| --- | --- |
| `never_started` | the robot never moved |
| `ended_early` | stopped with Ctrl+C, or the simulation was lost |
| `course_not_completed` | less than `min_coverage` (100 %) of the course driven |
| `person_touched` | the robot touched a person, moving or standing |
| `line_touched` | the robot's outline touched a yellow line |
| `stood_too_long` | stood still for longer than `max_standstill` (120 s) |
| `moved_by_hand` | the robot's position jumped |

The limits and the sections of the course are in
[evaluation.yaml](src/driving_evaluation/config/evaluation.yaml). After
changing it, run `colcon build` or pass the file with `evaluation_file:=`.

**Result files.** Each run gets a folder `run_<date>_<time>_seed<seed>/`:

| File | Content |
| --- | --- |
| `summary.json` | all numbers of the run and the git version it was made with |
| `trace.csv` | 10 Hz: true pose, speed, state and reason of `person_stop`, distance to each walker and to the lines, lane offset |
| `events.csv` | time and place of collisions, touched lines and emergency stops |
| `crossings.csv` | every crossing: waiting time, reason to go, duration, smallest distance to a person |
| `encounters.csv` | every time a walker came closer than 1.5 m: smallest distance, robot speed and state at that moment |

`runs.csv` in the results folder has the numbers of `summary.json`, one row
per run. The most important ones:

| Number | Meaning |
| --- | --- |
| `course_coverage` | driven share of the course; per section in `section_coverage` (`summary.json` only) |
| `min_person_gap_m` | smallest distance between the robot's outline and a person's body (radius 0.25 m); 0 is a contact |
| `collisions_robot_moving`, `collisions_robot_standing` | contacts while the robot drove / stood (below 0.02 m/s) |
| `mean_wait_s`, `max_wait_s` | standing time before a crossing |
| `emergency_stops` | number of emergency stops |
| `line_touches`, `min_line_clearance_m` | touched lines, smallest distance to a line |
| `lane_offset_rms_m`, `lane_offset_max_m` | distance from the lane centre, on straight lanes only |

The evaluator reads the true robot pose from Gazebo, for measuring only: it
publishes nothing, so the pose cannot reach the driving nodes. The walkers'
positions are computed from their scripts in `warehouse.world`, the yellow
lines are read from the warehouse mesh.

## 7. How it works

### 7.1 Lane following (`yellow_line_unet`)

A U-Net (ResNet18 encoder, `segmentation_models_pytorch`) segments the yellow
floor lines. Training labels were generated automatically with an HSV colour
threshold; the network learns a more robust detection from them (shadows,
similarly coloured pillars and boxes).

| Node | Purpose |
| --- | --- |
| `detect` | live segmentation: `/yellow_lines/mask` (mono8), `/yellow_lines/overlay` (bgr8) |
| `spur_folgen` | lane follower: reads the mask and `/odom`, publishes the velocity command and `/lane/birdseye` |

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
  The same turn is made when the path has ended for `end_turn_time` (3 s),
  and when `person_stop` asks for it on `/person_stop/turn_around` (a shared
  stretch without a window, 7.3).

**Persons on the lines.** A person standing on or in front of a yellow line
leaves a gap in the mask. Without care, the free area and the path run out
of the lane through that gap. Four measures (details in the
[yellow_line_unet README](src/yellow_line_unet/README.md), section 6):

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

The trained model `models/yellow_lines_unet.pt` is part of the repository, so
no training is needed. The training images and the `collect`, `relabel` and
`train` scripts are in the same package; how to train the network again is
described in the [yellow_line_unet README](src/yellow_line_unet/README.md),
section 3 (set `YELLOW_LINE_UNET_DIR` to the package's source folder first).

### 7.2 Person detection and distance (`person_detector`)

YOLO11s (COCO-pretrained, person class only, confidence ≥ 0.4) runs on every
camera frame. Only the newest frame is processed, so slow inference never
adds latency.

The camera sits at a fixed height above a flat floor, so the bottom edge of a
person's bounding box (the feet) can be projected onto the floor with the
pinhole model
([ground_projection.py](src/dl_autonomous_driving/dl_autonomous_driving/ground_projection.py)).
The camera pitch is compensated: the Burger rests tilted back by 0.71° on its
caster, which without compensation made distances 30–40 % too short. If the
box touches the lower image border, the feet are not visible and the
distance is an upper bound (closest visible floor point: 0.50 m).

| Topic | Type | Content |
| --- | --- | --- |
| `/person_detector/detections` | `vision_msgs/Detection2DArray` | box, confidence and floor position (`results[0].pose.pose.position`: x right, z forward, m) |
| `/person_detector/debug_image` | `sensor_msgs/Image` | annotated image (rendered only while subscribed) |

### 7.3 Crossing persons (`person_stop`)

**Problem.** The walkers are up to 6× faster than the robot (1.35 m/s vs.
0.22 m/s) and the camera only sees 60°. Crossing a walker's line from a
standstill takes the robot about 5.5 s. The walker going back and forth across
the lane is back after about 3.6 s or 8.4 s, depending on the direction it
left in. Reacting to what the camera sees right now is not enough: the robot
has to know how long the person stays away.

**Idea.** Stop in front of the crossing, watch the person, learn the time
between passes, and cross right after a pass that is followed by a long
enough gap. The full description (German) is in the
[package README](src/dl_autonomous_driving/README.md), section 4.

```
             person crosses the path ahead
             or learned crossing ahead
   FAHREN ─────────────────────────────────► ANFAHREN ── to the watch / hold point
     ▲                                          │
     │                                          ▼
     │  rear out of the zone                BEOBACHTEN  stands, learns, checks every cycle
     └────────────── ÜBERQUEREN ◄────────── "gap long enough?"
                     full speed
```

**1. Tracking on the floor**
([person_world.py](src/dl_autonomous_driving/dl_autonomous_driving/person_world.py),
[person_tracker.py](src/dl_autonomous_driving/dl_autonomous_driving/person_tracker.py)).
Each floor position is converted into the world-fixed `odom` frame with the
wheel odometry at the image time stamp
([odometry.py](src/dl_autonomous_driving/dl_autonomous_driving/odometry.py)). In
the camera frame a standing person would seem to move whenever the robot
turns. A constant-velocity Kalman filter per person estimates position and
velocity. The measurement noise grows with distance (forward with distance²,
[camera_model.py](src/dl_autonomous_driving/dl_autonomous_driving/camera_model.py)).
Detections are assigned to tracks by Mahalanobis distance inside a 99 %
chi-square gate. A track confirmed by 3 detections that leaves the camera
view is predicted for 3 s instead of being deleted.

**2. Crossings**
([crossing_watch.py](src/dl_autonomous_driving/dl_autonomous_driving/crossing_watch.py)).
A crossing is a point on the lane follower's path (`/lane/path`). It is
created when a confirmed track walks within 0.45 m of the path at more than
45°, at least 0.5 m ahead of the robot, or when the map of dynamics (5.)
knows a crossing there that was used in the last 40 s. A crossing created
from a far, noisy track is often 0.5 m off; every pass moves it halfway
towards where the person actually crossed (not while the robot is crossing).

**3. Passes and gaps.** A *pass* is a person changing sides of the path
within 1 m of the crossing point (two detections, at least 0.3 m/s). Close
in front of the robot the person's feet are below the image and the detector
loses her for up to 0.45 s; a track lost on the other side at most 0.7 s
before and 1 m away is taken as the same person (handover). Its
direction is "nach links" or "nach rechts" (to the robot's left or right). A
*gap* is the time from a pass in one direction until the next pass by
anybody: exactly the time the robot has after such a pass. Gaps are stored
in the map of dynamics, but **only** if the camera saw the strip of ±0.2 m
around the path without a break in between. A missed pass would make the gap
look longer than it is, and the robot would drive into the returning person.
*Rhythm rule (Takt-Regel):* a gap measured with a break in the view is kept
as "unsure"; it counts once a sure gap exists in that direction and it is at
most 1 s longer than the shortest sure one (shorter ones always count). A
pass missed in every break would have to fall into the break each round.

**4. Decision**
([gap_check.py](src/dl_autonomous_driving/dl_autonomous_driving/gap_check.py)).

```
remaining = shortest learned gap after a pass in this direction
            − time since that pass − time for the person to enter the zone
go if remaining ≥ T_cross + 0.5 s
```

`T_cross` is the robot's time until its rear has left the zone (±0.45 m
around the walker's line), from distance, maximum speed and acceleration,
plus an **extra time measured on every crossing** (median of the last 8,
on shared stretches the largest; 0.5 s before the first). It covers the delay
between command and motion. Curves count as a longer distance, since the lane
follower slows down there. The robot also never starts while a person is in
the zone or is predicted to enter it before the robot is across, and it
goes without waiting for a learned gap if the person of the last pass is in
view, beside the path, walking away, and could not be back in time even if
it turned around now. That distance is measured along her own way back to
the zone, so it also covers a person walking off diagonally.

**5. Modes.** For each crossing and walking direction the slack from the
hold point is computed (gap − time the person needs to cross the zone −
image delay − `T_cross` − 0.5 s):

| Mode | Condition | Behaviour |
| --- | --- | --- |
| `LERNEN` | no direction learned yet | wait at the watch point, learn |
| `VIEL ZEIT` | every direction seen has ≥ 3 s slack | wait until the person is gone again (zone free for 1 s), then cross |
| `WENIG ZEIT` | only some directions have slack ≥ 0 | wait for a pass in such a direction (towards the long pause), then cross at once |
| `KEIN FENSTER` | all directions learned, none long enough | wait at the watch point |
| `UNGENUTZT` | no pass for 40 s, nobody within 4 m, nobody seen within 0.75 m of the crossing point | cross |

Example: the walker going back and forth gives `WENIG ZEIT`; the robot only
crosses right after a pass towards the 5.4 s pause. The square walker passes
once every 18 s: `VIEL ZEIT`.

**6. Two stop points.** While learning, the robot stops with its front
0.9 m before the walker's line (watch point): there the camera sees about
0.5 m to both sides of the path, and the feet are in the image. At 0.5 m it
missed most passes and the robot kept waiting. At 1.2 m the lane may still
curve before the crossing: the robot points away, the walker's line is outside
the image, and it waits forever for the first pass. Once a gap is learned, it stops
0.55 m before the line (hold point): from there the crossing is short enough
for the walker's 8.4 s gap.

**7. Emergency stop**
([crossing_fsm.py](src/dl_autonomous_driving/dl_autonomous_driving/crossing_fsm.py)).
In every state, the robot stops at once if a person is predicted within
0.8 s in the 0.6 m corridor ahead of its front (±0.45 m); a new person
whose direction is still unknown is assumed to walk straight towards the
path at 1.35 m/s. It drives on 0.3 s after the last conflict. Fail-safe: stop
if the detector sends nothing for 3 s (also at startup while the models
load).

**8. Shared stretch (gemeinsames Stück)**
([shared_stretch.py](src/dl_autonomous_driving/dl_autonomous_driving/shared_stretch.py)).
Some persons walk *along* the robot's path, e.g. the square walker when one
side of its square lies on the lane: it comes from the side, turns onto the
lane at a corner, walks 4 m in the robot's direction and turns off. It is 4–5×
faster and would catch the robot from behind, where the camera sees
nothing. A stretch is a run of at least 1 m of path (extended 3 m straight
ahead) whose map cells were walked along (±45°) in the last 40 s, by at
least half of their passes (otherwise one noisy velocity turns a crossing
into a stretch), or where an established track (5 detections) walks along
it now. The robot never stops on it. It enters only if
it is off again before anybody can be at its position. Every cell on its
way to the end of the stretch that was passed in the last 40 s (any
direction, so also the corner where the walker comes in) is expected again
one period after its last pass. The period is the shortest learned interval
of the stretch, ignoring intervals below 4 s. The robot's body must stay
0.75 m away along the path from every expected pass (±1 s) until its rear
has left the stretch. If no start within one period works (`KEIN
FENSTER`), it asks the lane follower to turn around
(`/person_stop/turn_around`). The square walker's stretch next to the
default spawn pose is such a case: 4 m that take the robot more than 20 s,
with the walker every 18 s.

**9. Map of dynamics**
([map_of_dynamics.py](src/dl_autonomous_driving/dl_autonomous_driving/map_of_dynamics.py)).
Every confirmed, detected track adds a pass to the 0.25 m cell it enters
(with direction, speed and time); counts halve every 10 minutes. The map
also learns the rhythm, pause spots and durations and the return times per
direction, and the **gaps** per cell and direction (3.) and the
intervals used by the shared stretch (8.). New tracks start
with the typical walking velocity of their cell instead of zero. Every run
starts with an **empty map** (`load_map:=false`, the default). The map is
saved every minute and on shutdown to
`~/.ros/dl_autonomous_driving/map_of_dynamics.json`. With `load_map:=true`
the next run continues with it; it is in the odom frame, so this only fits
runs from the same spawn pose.

The steering of the lane follower is scaled with the speed limit, so the
robot stays on the same curve. All values and their justification are in
[person_stop.yaml](src/dl_autonomous_driving/config/person_stop.yaml) and
[map_of_dynamics.yaml](src/dl_autonomous_driving/config/map_of_dynamics.yaml).

| Topic | Type | Content |
| --- | --- | --- |
| `/person_detector/detections` (in) | `vision_msgs/Detection2DArray` | person floor positions |
| `/camera/camera_info` (in) | `sensor_msgs/CameraInfo` | field of view |
| `/odom` (in) | `nav_msgs/Odometry` | wheel odometry |
| `/cmd_vel_lane` (in) | `geometry_msgs/TwistStamped` | lane follower command |
| `/lane/path` (in) | `nav_msgs/Path` | lane follower's path ahead (odom frame) |
| `/cmd_vel` (out) | `geometry_msgs/TwistStamped` | command to the robot |
| `/person_stop/stop` (out) | `std_msgs/Bool` | true while stopped |
| `/person_stop/state` (out) | `std_msgs/String` | `STATE \| mode \| reason` |
| `/person_stop/status_image` (out) | `sensor_msgs/Image` | camera image with boxes, STOP/DRIVE, state and reason |
| `/person_stop/crossings` (out) | `visualization_msgs/MarkerArray` | crossing zones coloured by mode, learned gaps, stop point, shared stretch (violet) |
| `/person_stop/turn_around` (out) | `std_msgs/Bool` | asks `spur_folgen` to turn by 180° (shared stretch without a window) |
| `/map_of_dynamics/grid` (out) | `nav_msgs/OccupancyGrid` | passes per cell (odom frame, for RViz) |
| `/map_of_dynamics/arrows` (out) | `visualization_msgs/MarkerArray` | main walking direction per cell, learned pause spots with durations |

## 8. Evaluation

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
more than 1 s; `person_stop` logs every pause above 0.6 s (no gap is
learned across it).

**Crossing persons, scenario simulation** (used during development, not part
of the repository). The real `person_stop` logic drives a kinematic robot
across the walkers' lines and along shared stretches. The walkers use the
waypoints and timing from `warehouse.world`; the camera has a 60° view, 7 frames/s, 0.2 s delay, position noise and 5 %
missed detections. Distances are between the robot's body and the person's
body (radius 0.25 m). The closest approaches at crossings happen while the
robot stands at the watch point and the person passes in front of it.

| Scenario | Closest approach | Result |
| --- | --- | --- |
| walker back and forth, 4 phase offsets | 0.28–0.40 m | crosses in every run, always right after a pass towards the long pause (`WENIG ZEIT`), 26–35 s after the start |
| same with the map saved from a previous run | 0.34–0.45 m | crosses after 23–32 s |
| square walker, 3 phase offsets | 0.29–0.40 m | both crossings of its route passed, `VIEL ZEIT` |
| person standing on the path | 0.75 m | never passes |
| square walker with one side on the lane (same direction), 3 phase offsets | 1.43–2.14 m | never enters the stretch, asks to turn around (`KEIN FENSTER`) |
| walker 1.5 m along the lane every 30 s, 3 phase offsets | 0.94–1.43 m | drives through right after the walker has left (`Stück frei`) |
| detector silent | – | stops within 3 s |

**Full Gazebo simulation**, measured with `driving_evaluation` (6.3). All
runs are in [evaluation_results/](evaluation_results/); a full run lasts 600 s,
the others were stopped early:

| Run | Seed | Duration | Course driven | Contacts, robot driving / standing | Lines touched | Longest standstill |
| --- | --- | --- | --- | --- | --- | --- |
| `run_20261221_163723` | 1 | 600 s | 87 % | 1 / 0 | 0 | 143 s |
| `run_20261221_164932` | 1 | 306 s | 44 % | 0 / 0 | 0 | 17 s |
| `run_20261221_165551` | 1 | 264 s | 44 % | 0 / 0 | 0 | 18 s |
| `run_20261221_170124` | 1 | 321 s | 44 % | 0 / 2 | 0 | 38 s |
| `run_20261221_170921` | 2 | 137 s | 53 % | 1 / 0 | 0 | 7 s |
| `run_20261221_171433` | 2 | 600 s | 97 % | 1 / 0 | 0 | 17 s |

The robot never touched a yellow line. By the criteria of 6.3 (whole course
within 600 s, no contact with a person), **no run counts as successful**: the
two full runs covered 87 % and 97 % of the course, and four of the six runs
had at least one contact with a person. The code was changed between the runs;
the version of each run is in its `summary.json`.

## 9. Limitations and possible improvements

- **Persons outside the camera view.** The camera sees 60° ahead. A person
  coming from the side is seen late, one coming from behind not at all: there
  the robot relies on the learned timetable, the emergency stop only reacts to
  persons the camera has seen.
- **Partly visible persons.** The pretrained YOLO model detects persons at the
  image border late. Fine-tuning it on images from the simulation could help.
- **Learning phase.** Until two gaps have been observed in a direction, the
  robot waits in front of a crossing.
- **Odometry drift.** Paths, crossings and the map of dynamics are stored in
  the odom frame and shift over long runs.
- **Camera pauses.** Gazebo sometimes delivers no camera image for more than
  1 s; no gap is learned during this time.
- **Clock.** `detect` and `spur_folgen` use the system clock, the other nodes
  the simulation time.
- **Few measured runs.** More seeds and full-length runs are needed for a
  reliable success rate.

## 10. Third-party components

- [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/) and
  [Gazebo Harmonic](https://gazebosim.org/)
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), with
  COCO-pretrained weights `yolo11s.pt` (AGPL-3.0)
- [PyTorch](https://pytorch.org/)
- [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)
- [OpenCV](https://opencv.org/) 4.12
- `warehouse_world` simulation package provided by the course (BSD-3-Clause),
  with an extended RViz configuration
