#!/usr/bin/env bash
# Environment for the Gazebo AI-GP course + PX4 SITL (source this).
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PX4_DIR="${PX4_DIR:-$HOME/jonathan-dev/PX4-Autopilot}"
source /opt/ros/lyrical/setup.bash
export PX4_GZ_MODELS="$PX4_DIR/Tools/simulation/gz/models"
export GZ_SIM_RESOURCE_PATH="$REPO/sim/gz/models:$REPO/sim/gz/worlds:$PX4_GZ_MODELS:${GZ_SIM_RESOURCE_PATH:-}"
export GZ_SIM_SYSTEM_PLUGIN_PATH="$PX4_DIR/build/px4_sitl_default/src/modules/simulation/gz_plugins:${GZ_SIM_SYSTEM_PLUGIN_PATH:-}"
export GZ_SIM_SERVER_CONFIG_PATH="$PX4_DIR/src/modules/simulation/gz_bridge/server.config"
export AIGP_REPO="$REPO"
