#!/usr/bin/env bash
# Open the Gazebo GUI (WSLg window) attached to the running aigp_course server.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
nohup gz sim -g > /tmp/aigp_gui.log 2>&1 &
echo $! > /tmp/aigp_gui.pid
echo "gz gui pid $(cat /tmp/aigp_gui.pid)"
