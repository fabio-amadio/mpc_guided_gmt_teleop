#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_DIR="$(cd "${PACKAGE_DIR}/.." && pwd)"
PACKAGE_SRC_DIR="${PACKAGE_DIR}"
HURO_DIR="${WORKSPACE_DIR}/huro"
MPC_MSGS_DIR="${WORKSPACE_DIR}/humanoid_mpc_msgs"

CONTAINER_NAME="mpc_guided_gmt_teleop_container"
IMAGE_NAME="mpc_guided_gmt_teleop"
STARTED_CONTAINER=0

cleanup() {
    if [ "${STARTED_CONTAINER}" -eq 1 ] && docker ps --filter "name=${CONTAINER_NAME}" --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
        echo
        echo "Stopping container '${CONTAINER_NAME}'..."
        docker stop "${CONTAINER_NAME}" >/dev/null
    fi
}

trap cleanup EXIT INT TERM

if [ ! -d "${HURO_DIR}" ]; then
    echo "Expected package directory not found: ${HURO_DIR}"
    exit 1
fi

if [ ! -d "${MPC_MSGS_DIR}" ]; then
    echo "Expected package directory not found: ${MPC_MSGS_DIR}"
    exit 1
fi

if [ ! -d "${PACKAGE_SRC_DIR}" ]; then
    echo "Expected package directory not found: ${PACKAGE_SRC_DIR}"
    exit 1
fi

xhost +

if docker ps --filter "name=${CONTAINER_NAME}" --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo "Container '${CONTAINER_NAME}' is already running. Opening a new shell..."
    docker exec -it "${CONTAINER_NAME}" bash
else
    echo "Starting a new container named '${CONTAINER_NAME}'..."
    STARTED_CONTAINER=1
    docker run \
        --interactive \
        --tty \
        --rm \
        --network host \
        --env DISPLAY="${DISPLAY}" \
        --privileged \
        --volume /tmp/.X11-unix:/tmp/.X11-unix \
        --volume "${SCRIPT_DIR}/setup_uri.sh:/huro_ws/setup_uri.sh" \
        --volume "${HURO_DIR}:/huro_ws/src/huro" \
        --volume "${MPC_MSGS_DIR}:/huro_ws/src/humanoid_mpc_msgs" \
        --volume "${PACKAGE_SRC_DIR}:/huro_ws/src/mpc_guided_gmt_teleop" \
        --workdir /huro_ws \
        --name "${CONTAINER_NAME}" \
        "${IMAGE_NAME}" \
        bash -lc "source /opt/ros/\${ROS_DISTRO}/setup.bash && colcon build --symlink-install && exec bash"
fi
