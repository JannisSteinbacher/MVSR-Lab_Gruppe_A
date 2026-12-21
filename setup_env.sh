# Source this file (do not execute it) in every terminal before using the
# project:   source setup_env.sh
# It loads ROS 2 Jazzy, the Python venv (torch / ultralytics) and the
# workspace overlay, in exactly this order.

_REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash
# shellcheck disable=SC1091
source "${_REPO_DIR}/.venv/bin/activate"
# shellcheck disable=SC1091
source "${_REPO_DIR}/install/setup.bash"
# Larger shared memory buffer, otherwise most camera images are lost.
export FASTRTPS_DEFAULT_PROFILES_FILE="${_REPO_DIR}/fastdds_shm.xml"
unset _REPO_DIR
