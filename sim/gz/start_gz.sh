#!/usr/bin/env bash
# Start the Gazebo AI-GP course headless (server only, with sensor rendering).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
# only one simulation at a time (all worlds share the name aigp_course and PX4 instance 0)
if pgrep -f "[g]z-sim-main -s" >/dev/null || pgrep -x px4 >/dev/null; then
  echo "Another simulation is already running (e.g. a background batch)."
  echo "Wait for it to finish, or stop it with: ./sim/gz/stop_all.sh"
  exit 1
fi
LOG="${1:-/tmp/aigp_gz.log}"
# course selected by AIGP_COURSE (default: the 6-gate AI-GP course); every world is named aigp_course
nohup gz sim -s -r --headless-rendering "$AIGP_REPO/sim/gz/worlds/${AIGP_COURSE:-aigp_course}.sdf" > "$LOG" 2>&1 &
echo $! > /tmp/aigp_gz.pid
for i in $(seq 1 60); do gz topic -l 2>/dev/null | grep -q "^/world/aigp_course/clock" && { echo "gz ready (pid $(cat /tmp/aigp_gz.pid))"; exit 0; }; sleep 0.5; done
echo "gz did not come up; see $LOG"; exit 1
