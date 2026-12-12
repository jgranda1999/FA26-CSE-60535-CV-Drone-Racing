#!/usr/bin/env bash
# Stop PX4 SITL and the Gazebo server started by start_gz.sh / start_px4.sh.
for f in /tmp/aigp_px4.pid /tmp/aigp_gz.pid /tmp/aigp_gui.pid; do [ -f "$f" ] && kill "$(cat "$f")" 2>/dev/null; rm -f "$f"; done
pkill -x px4 2>/dev/null
pkill -f "[p]ilot/pilot.py" 2>/dev/null
pkill -f "[a]igp_bridge.py" 2>/dev/null
pgrep -f "[g]z-sim-main" | xargs -r kill 2>/dev/null
sleep 1; echo stopped
