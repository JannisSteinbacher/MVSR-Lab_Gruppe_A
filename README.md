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
| Drive the course, stay between the yellow lines | `spur_folgen`: bird's-eye view, lane centreline, pure pursuit |
| No simulation pose for driving decisions | only camera + wheel odometry |
| Detect persons, avoid collisions | `person_detector` + `person_stop` (tracking, map of dynamics, emergency stop) |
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
9. [Limitations](#9-limitations)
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

- The **lane follower** decides where to drive (`/cmd_vel_lane`, path on
  `/lane/path`).
- **`person_stop`** decides how fast to drive: it stops in front of a
  crossing, learns the time between passes ("gaps") and crosses once the
  person cannot be back in time. A short corridor ahead of the robot triggers
  an emergency stop.
- Two `rqt_image_view` windows open: the status view (camera image, person
  boxes, red **STOP** / green **DRIVE**, state and reason) and the lane
  follower's bird's-eye view. Both can be switched off (6.1).

## 2. Repository structure

The repository root is the colcon workspace root; all packages are in `src/`.

```
MVSR-Lab/
├── src/
│   ├── dl_autonomous_driving/   our ROS 2 package: person_detector + person_stop nodes,
│   │   │                        launch files, config/*.yaml (parameters with justification)
│   │   └── models/              YOLO weights (downloaded by install.sh)
│   ├── yellow_line_unet/        U-Net line segmentation + lane following
│   │   └── models/yellow_lines_unet.pt    trained U-Net (included)
│   ├── driving_evaluation/      measures runs (true pose, for evaluation only)
│   └── warehouse_world/        provided simulation (Gazebo world, TurtleBot3 + camera)
├── evaluation_results/          measured runs, one folder per run, and runs.csv (6.3)
├── Presentation/                project presentation and its images
├── install.sh                   one-shot installation + build
├── setup_env.sh                 environment for every new terminal
├── fastdds_shm.xml              ROS transport buffer for camera images (set by setup_env.sh)
└── requirements.txt             Python packages for the virtual environment
```

The module-level file list of `dl_autonomous_driving` is in its
[package README](src/dl_autonomous_driving/README.md), section 2.

## 3. System requirements

| | Required | Used for development |
| --- | --- | --- |
| Operating system | Ubuntu 24.04 LTS, 64-bit (x86_64) | same |
| ROS 2 / Gazebo | Jazzy / Harmonic | same |
| OpenCV | 4.12 with Python bindings (built in 4.2) | same |
| Python | 3.12 (part of Ubuntu 24.04) | same |
| GPU | none (CPU works, but much slower) | NVIDIA RTX 4060 (8 GB) |
| NVIDIA driver | only with an NVIDIA GPU: 580 or newer (PyTorch 2.15 is built for CUDA 13.2) | 580 |
| Graphics | desktop session with OpenGL 3.3+ (Gazebo, RViz, image windows) | same |
| Memory | 8 GB, other programs closed | 16 GB |
| Free disk space | about 20 GB (the Python environment alone takes 5.6 GB) | 30 GB |
| Other | internet connection and `sudo` rights during installation | same |

The CUDA toolkit does not have to be installed; PyTorch brings the libraries
it needs. The driver version is shown by `nvidia-smi`.

## 4. Installation on a new machine

Do the steps once, in this order. Skip 4.1 and 4.2 if ROS 2 Jazzy with the
listed packages and OpenCV 4.12 are already installed.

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

Then install ROS 2, Gazebo Harmonic and the packages used by the simulation:

```bash
sudo apt update
sudo apt install -y git unzip python3-venv python3-pip \
  ros-jazzy-desktop ros-dev-tools \
  ros-jazzy-ros-gz ros-jazzy-ros-gz-image \
  ros-jazzy-turtlebot3-gazebo ros-jazzy-turtlebot3-teleop \
  ros-jazzy-robot-state-publisher ros-jazzy-rviz2 ros-jazzy-rqt-image-view \
  ros-jazzy-vision-msgs ros-jazzy-cv-bridge
```

`install.sh` later runs `rosdep` for anything still missing.

### 4.2 OpenCV 4.12

The course requires OpenCV 4.12, but Ubuntu 24.04 ships 4.6, so it is built
from source with the contrib modules and installed to `/usr/local` (20–40
minutes; with 8 GB of memory use `-j4` instead of `-j"$(nproc)"`):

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

Unpack the submitted `.zip` to a folder of your choice (a path without spaces
is safest), open a terminal in the unpacked folder (the one that contains
`install.sh`; this is the repository root) and run:

```bash
unzip MVSR-Lab.zip -d ~/MVSR-Lab    # file name as submitted; adjust the path
cd ~/MVSR-Lab                       # if the zip has a top-level folder, cd into it
bash install.sh
```

The zip already contains the trained U-Net, so no git access or training is
needed; only `yolo11s.pt` is downloaded during the installation.

`install.sh` (safe to re-run) does the following:

1. Installs missing ROS dependencies with `rosdep` (may ask for `sudo`).
2. Creates the virtual environment `.venv/` with `--system-site-packages`,
   so `rclpy`, `cv_bridge` and the system OpenCV 4.12 stay visible.
3. Installs the packages from [requirements.txt](requirements.txt) (PyTorch,
   segmentation_models_pytorch, …) and Ultralytics. Ultralytics is installed
   with `--no-deps`: its dependency `opencv-python` would hide OpenCV 4.12
   and pull in numpy 2, which breaks `cv_bridge` on Jazzy. Ultralytics'
   usage analytics are switched off.
4. Downloads the pretrained `yolo11s.pt` weights (internet required once).
5. Builds the workspace with `colcon build`.

The workspace is built **without** `--symlink-install` on purpose: only a
regular install writes the shebang that makes the nodes run with the venv
interpreter. After changing code, config or launch files, run `colcon build`
again.

### 4.4 Check the installation

```bash
source setup_env.sh
ros2 launch dl_autonomous_driving autonomous_driving.launch.py
```

Gazebo, RViz, the status window and the bird's-eye view open. Once the
simulation and both models are loaded, the label in the status window
switches from STOP (`Detektor schweigt`) to DRIVE and the robot starts
following the lane. `Ctrl+C` stops everything.

### 4.5 Troubleshooting

| Problem | Solution |
| --- | --- |
| `ROS 2 Jazzy not found under /opt/ros/jazzy` | do step 4.1 first |
| `cv2.__version__` is not `4.12.0` | do step 4.2; `pip list` in the `.venv` must not show any `opencv-python` package |
| `Package '...' not found` | run `source setup_env.sh` in this terminal; check that `install.sh` finished without errors |
| `YOLO weights not found` | run `bash install.sh` again with an internet connection |
| `Gazebo is already running`, or several robots / jumping poses | close the old server: `pkill -f "gz sim"` |
| Robot stays on STOP with `Detektor schweigt` | wait until the models are loaded; check `ros2 topic hz /camera/image_raw` |
| Very low frame rate | check with `nvidia-smi` that the GPU is used; start with `rviz:=false show_lane_debug:=false` |

## 5. Dependencies

| Component | Version | Installed by |
| --- | --- | --- |
| Ubuntu / ROS 2 / Gazebo | 24.04 / Jazzy / Harmonic | apt (4.1) |
| TurtleBot3 simulation, ROS packages (`cv_bridge`, `vision_msgs`, `rqt_image_view`, …) | Jazzy | apt / rosdep |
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

This starts the simulation, the person detector, the U-Net line detection,
the lane follower, `person_stop` and the status window. Useful arguments
(all: `--show-args`):

| Argument | Default | Meaning |
| --- | --- | --- |
| `drive` | `true` | `false`: the lane follower sends no commands (only debug views) |
| `seed` | `-1` | random junction choices; `>= 0` makes them reproducible |
| `v_max` | `0.22` | maximum speed of the lane follower (m/s) |
| `rviz` | `true` | start RViz with the simulation |
| `show_status` | `true` | status window (camera, STOP/DRIVE, state and reason) |
| `show_lane_debug` | `true` | bird's-eye view of the lane follower |
| `load_map` | `false` | `true`: continue with the saved map of dynamics (same spawn pose only) |
| `stop_params_file`, `mod_params_file`, `params_file` | `config/*.yaml` | parameters of `person_stop`, map of dynamics, person detector |
| `start_sim` | `true` | `false`: use an already running simulation |

Example: `ros2 launch dl_autonomous_driving autonomous_driving.launch.py seed:=42 rviz:=false`

The status window shows person boxes with distance, a red **STOP** or green
**DRIVE** label, the state and mode (e.g. `BEOBACHTEN  [WENIG ZEIT]`) and the
reason (e.g. `Lücke nach rechts: 7.3 s >= 6.7 s`, `Person 3 im Übergang`,
`Notstopp: …`, `Detektor schweigt`). RViz shows the map of dynamics
(`/map_of_dynamics/grid`, `/map_of_dynamics/arrows`) and the crossings
(`/person_stop/crossings`).

### 6.2 Individual components

```bash
# simulation + person detector with its own debug view
ros2 launch dl_autonomous_driving person_detection.launch.py [show_debug:=false]

# lane following alone (drives WITHOUT stopping for persons)
ros2 launch warehouse_world warehouse_with_turtlebot.launch.py   # terminal 1
ros2 launch yellow_line_unet spur_folgen.launch.py [drive:=false]  # terminal 2

# drive manually (e.g. towards the walking persons)
export TURTLEBOT3_MODEL=burger
ros2 run turtlebot3_teleop teleop_keyboard
```

Without the person detector, the occlusion handling and the plausibility
check of the lane follower (7.1) are inactive. Useful topics:
`/person_stop/stop`, `/person_stop/state`, `/person_detector/debug_image`,
`/yellow_lines/overlay`, `/lane/birdseye`.

### 6.3 Measuring runs

The package `driving_evaluation` has two scripts: `evaluator` (measures one
run, started by `evaluate.launch.py` together with the full system) and
`summary` (table over all runs, rewrites `runs.csv`).

**Measure a run.** Start it from the repository root, so that the results
land in `evaluation_results/`:

```bash
ros2 launch driving_evaluation evaluate.launch.py seed:=1
ros2 launch driving_evaluation evaluate.launch.py seed:=2 rviz:=false   # next run
```

All arguments of 6.1 work here too, plus `seed` (default `1`), `duration`
(longest run in s of simulation time, default `600`), `output_dir` (default
`evaluation_results`) and `evaluation_file` (default `config/evaluation.yaml`).
The measurement starts when the robot first moves and ends when the course is
completed or `duration` has passed. Ctrl+C also saves the run, but it then
counts as not successful (`ended_early`). Only one Gazebo may run at a time
(`pkill -f "gz sim"` closes a leftover server).

**Compare the runs.**

```bash
ros2 run driving_evaluation summary                    # evaluation_results/
ros2 run driving_evaluation summary path/to/results    # another folder
```

The table has one row per run, followed by the success rate with its 95 %
confidence interval, the smallest distance to a person and the totals of
collisions, crossings and touched lines. To compare two variants, give each
its own folder, e.g. `output_dir:=evaluation_results/v_max_015 v_max:=0.15`.

**Success criteria.** A run is successful if none of these apply (they are
listed under `failed`):

| `failed` | Meaning |
| --- | --- |
| `never_started` | the robot never moved |
| `ended_early` | stopped with Ctrl+C, or the simulation was lost |
| `course_not_completed` | less than `min_coverage` (100 %) of the course driven |
| `person_touched` | the robot touched a person, moving or standing |
| `line_touched` | the robot's outline touched a yellow line |
| `stood_too_long` | stood still for longer than `max_standstill` (120 s) |
| `moved_by_hand` | the robot's position jumped |

Limits and course sections are in
[evaluation.yaml](src/driving_evaluation/config/evaluation.yaml) (run
`colcon build` after changing it, or pass it with `evaluation_file:=`).

**Result files.** Each run gets a folder `run_<date>_<time>_seed<seed>/` with
`summary.json` (all numbers; the git version is empty when the code comes from a zip), `trace.csv` (10 Hz: true
pose, speed, state, distances, lane offset), `events.csv` (collisions, touched
lines, emergency stops), `crossings.csv` (waiting time, reason to go,
duration, smallest distance per crossing) and `encounters.csv` (every time a
walker came closer than 1.5 m). `runs.csv` holds the numbers of all
`summary.json` files, one row per run; the most important ones:

| Number | Meaning |
| --- | --- |
| `course_coverage` | driven share of the course |
| `min_person_gap_m` | smallest distance between the robot's outline and a person's body (radius 0.25 m); 0 is a contact |
| `collisions_robot_moving`, `collisions_robot_standing` | contacts while the robot drove / stood (below 0.02 m/s) |
| `mean_wait_s`, `max_wait_s`, `emergency_stops` | standing time before a crossing, number of emergency stops |
| `line_touches`, `min_line_clearance_m` | touched lines, smallest distance to a line |
| `lane_offset_rms_m`, `lane_offset_max_m` | distance from the lane centre, on straight lanes only |

The evaluator reads the true robot pose from Gazebo for measuring only: it
publishes nothing, so the pose cannot reach the driving nodes.

## 7. How it works

A short summary; details are in the package READMEs
([dl_autonomous_driving](src/dl_autonomous_driving/README.md), German, and
[yellow_line_unet](src/yellow_line_unet/README.md)) and in the commented
`config/*.yaml` files.

### 7.1 Lane following (`yellow_line_unet`)

A U-Net (ResNet18 encoder, `segmentation_models_pytorch`) segments the yellow
floor lines; the training labels were generated with an HSV colour threshold,
and the network learns a more robust detection from them (shadows, similarly
coloured pillars and boxes). `detect` publishes `/yellow_lines/mask` and
`/yellow_lines/overlay`; `spur_folgen` reads the mask and `/odom` and has
three states:

- **FOLGEN**: the mask is warped into a bird's-eye view and the lane
  centreline is followed with pure pursuit.
- **KREUZUNG**: at a confirmed junction one exit is chosen at random; the same
  junction is ignored for the next 1.5 m.
- **WAND**: at a dead end the robot stops, turns by 180° and follows again
  (also when `person_stop` asks for it on `/person_stop/turn_around`).

**Persons on the lines** leave gaps in the mask. Four measures keep the path
inside the lane: the area hidden by a detected person counts as *not seen*
(occlusion), line masks of the last 4 s are moved into the current view with
the odometry (line memory), a stored path is cut before it comes closer than
0.1 m to a line seen now (trimming), and a new path that deviates more than
0.25 m from the stored one is rejected while a person hides part of the view
(plausibility check).

The trained model is part of the repository, so no training is needed.
Retraining is described in the
[yellow_line_unet README](src/yellow_line_unet/README.md), section 3.

### 7.2 Person detection (`person_detector`)

YOLO11s (COCO-pretrained, person class only, confidence ≥ 0.4) runs on the
newest camera frame. The bottom edge of a person's box (the feet) is projected
onto the floor with the pinhole model
([ground_projection.py](src/dl_autonomous_driving/dl_autonomous_driving/ground_projection.py)),
compensating the camera pitch (the Burger rests tilted back by 0.71°, which
made distances 30–40 % too short). Output: `/person_detector/detections`
(`vision_msgs/Detection2DArray`, floor position in
`results[0].pose.pose.position`: x right, z forward, m) and
`/person_detector/debug_image`.

### 7.3 Crossing persons (`person_stop`)

**Problem.** The walkers are up to 6× faster than the robot (1.35 m/s vs.
0.22 m/s) and the camera sees only 60°. Crossing a walker's line takes the
robot about 5.5 s; the walker going back and forth is back after 3.6 s or
8.4 s, depending on the direction. Reacting to what the camera sees is not
enough: the robot must know how long the person stays away.

**Idea.** Stop in front of the crossing, watch the person, learn the time
between passes, and cross right after a pass that is followed by a long
enough gap.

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

1. **Tracking.** Floor positions are converted into the world-fixed `odom`
   frame with the odometry at the image time stamp; a Kalman filter per person
   estimates position and velocity.
2. **Crossings.** A crossing is a point on `/lane/path` that a confirmed
   track walks across, or that the map of dynamics knows.
3. **Passes and gaps.** A *pass* is a person changing sides of the path near
   the crossing. A *gap* is the time from a pass in one direction until the
   next pass by anybody, and only stored if the camera saw the strip around
   the path without a break.
4. **Decision.** The robot goes if the shortest learned gap, minus the time
   since the pass, is at least its own crossing time plus 0.5 s. The crossing
   time includes an extra time measured on every crossing. It never starts
   while a person is in or about to enter the zone.
5. **Modes.** `LERNEN` (nothing learned yet: wait and learn), `VIEL ZEIT` (wait
   until the person is gone), `WENIG ZEIT` (cross right after a pass towards
   the long pause), `KEIN FENSTER` (no gap long enough: wait), `UNGENUTZT`
   (crossing unused for 40 s: cross).
6. **Two stop points.** While learning, the robot stops 0.9 m before the
   walker's line (watch point, where the feet are in the image); once a gap is
   learned, it stops 0.55 m before it (hold point).
7. **Emergency stop.** In every state the robot stops at once if a person is
   predicted within 0.8 s in the 0.6 m corridor ahead. Fail-safe: stop if the
   detector sends nothing for 3 s (also while the models load at startup).
8. **Shared stretch.** Where a walker walks *along* the path and would catch
   the robot from behind, the robot never stops on it. It enters only if it is
   off again before anybody can be at its position; otherwise (`KEIN FENSTER`)
   it asks the lane follower to turn around.
9. **Map of dynamics.** Every confirmed track adds a pass to the 0.25 m cell it
   enters (direction, speed, time); counts halve every 10 minutes. Every run
   starts with an **empty map** (`load_map:=false`). The map is saved every
   minute and on shutdown to `~/.ros/dl_autonomous_driving/map_of_dynamics.json`;
   with `load_map:=true` the next run continues with it (odom frame, so only
   from the same spawn pose).

Main topics: in `/person_detector/detections`, `/odom`, `/cmd_vel_lane`,
`/lane/path`; out `/cmd_vel`, `/person_stop/stop` (`Bool`, true while
stopped), `/person_stop/state` (`STATE | mode | reason`),
`/person_stop/status_image`, `/person_stop/crossings` (markers),
`/person_stop/turn_around`, `/map_of_dynamics/grid`, `/map_of_dynamics/arrows`.
All values and their justification are in
[person_stop.yaml](src/dl_autonomous_driving/config/person_stop.yaml) and
[map_of_dynamics.yaml](src/dl_autonomous_driving/config/map_of_dynamics.yaml).

## 8. Evaluation

**Distance estimation**, validated against the scripted trajectory of
`warehouse_walker` (robot standing at its spawn pose, 367 detections):

| True distance | Mean error | Std. dev. |
| --- | --- | --- |
| 4–5 m | −0.28 m (−6 %) | 0.20 m |
| 5–6.5 m | −0.64 m (−11 %) | 0.22 m |
| 6.5–8 m | +0.01 m (0 %) | 0.28 m |
| 8–9 m | −0.23 m (−3 %) | 0.34 m |

The negative bias is expected: the reference is the actor's body centre,
while the box bottom marks the foot closest to the camera.

**Speed** (RTX 4060): 12–15 ms YOLO inference per frame. In the full system
the detector processes 5–9 frames/s, limited by Gazebo's camera frames, not
by the networks.

**Scenario simulation** (development only, not in the repository): the real
`person_stop` logic drives a kinematic robot across the walkers' lines with a
60° view, 7 frames/s, 0.2 s delay, position noise and 5 % missed detections.
The robot crossed in every run of the back-and-forth walker (closest approach
0.28–0.45 m) and the square walker (0.29–0.40 m); it never passed a person
standing on the path, never entered a shared stretch without a window (asks to
turn around), and stopped within 3 s when the detector was silent.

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

## 9. Limitations

- **Persons outside the camera view** (60° ahead): one coming from the side is
  seen late, one from behind not at all; there the robot relies on the learned
  timetable.
- **Partly visible persons** at the image border are detected late; fine-tuning
  YOLO on simulation images could help.
- **Learning phase:** until two gaps have been observed in a direction, the
  robot waits in front of a crossing.
- **Odometry drift** shifts paths, crossings and the map over long runs.
- **Camera pauses:** Gazebo sometimes delivers no image for more than 1 s; no
  gap is learned during this time.
- **Few measured runs:** more seeds and full-length runs are needed for a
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
