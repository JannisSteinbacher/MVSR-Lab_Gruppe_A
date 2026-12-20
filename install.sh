#!/usr/bin/env bash
# Installs everything needed for the DL autonomous-driving project and builds
# the ROS 2 workspace. Usage (from anywhere):  ./install.sh
#
# Prerequisites: Ubuntu 24.04 with ROS 2 Jazzy installed under /opt/ros/jazzy
# (see src/warehouse_world/README.md, section 1) and OpenCV 4.12 for Python.
set -eo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${REPO_DIR}/.venv"
MODELS_DIR="${REPO_DIR}/src/dl_autonomous_driving/models"
YOLO_WEIGHTS="yolo11s.pt"
ULTRALYTICS_VERSION="8.4.215"

if [ ! -f /opt/ros/jazzy/setup.bash ]; then
    echo "ROS 2 Jazzy not found under /opt/ros/jazzy. Install it first." >&2
    exit 1
fi
# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash
set -u

echo "==> [1/5] ROS package dependencies (rosdep)"
if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then
    sudo rosdep init
fi
if ! rosdep check --from-paths "${REPO_DIR}" --ignore-src \
        --rosdistro jazzy >/dev/null 2>&1; then
    rosdep update
    rosdep install --from-paths "${REPO_DIR}" --ignore-src \
        --rosdistro jazzy -y
fi

echo "==> [2/5] Python virtual environment (${VENV_DIR})"
# --system-site-packages keeps rclpy, cv_bridge and the system OpenCV 4.12
# visible inside the venv.
if [ ! -d "${VENV_DIR}" ]; then
    python3 -m venv --system-site-packages "${VENV_DIR}"
fi
# Prevent colcon from searching the venv for packages.
touch "${VENV_DIR}/COLCON_IGNORE"
"${VENV_DIR}/bin/pip" install --upgrade pip
"${VENV_DIR}/bin/pip" install -r "${REPO_DIR}/requirements.txt"
# ultralytics is installed without dependencies on purpose: its dependency
# "opencv-python" would shadow the required system OpenCV 4.12 and pull in
# numpy 2, which breaks ROS 2 Jazzy's cv_bridge (built against numpy 1.x).
# All other dependencies are listed in requirements.txt.
"${VENV_DIR}/bin/pip" install --no-deps "ultralytics==${ULTRALYTICS_VERSION}"
# Disable the anonymous usage analytics that Ultralytics sends by default.
"${VENV_DIR}/bin/yolo" settings sync=False >/dev/null

echo "==> [3/5] Pretrained YOLO weights (${YOLO_WEIGHTS})"
mkdir -p "${MODELS_DIR}"
if [ ! -f "${MODELS_DIR}/${YOLO_WEIGHTS}" ]; then
    "${VENV_DIR}/bin/python" -c \
        "from ultralytics.utils.downloads import attempt_download_asset; \
attempt_download_asset('${MODELS_DIR}/${YOLO_WEIGHTS}')"
fi

echo "==> [4/5] Building the ROS 2 workspace"
cd "${REPO_DIR}"
# No --symlink-install: only a regular install honours the
# "#!/usr/bin/env python3" shebang from setup.cfg, which makes the nodes run
# with the venv interpreter.
colcon build

echo "==> [5/5] Done."
echo "In every new terminal run:  source ${REPO_DIR}/setup_env.sh"
