#!/usr/bin/env bash
# Attach PX4 SITL (x500 airframe) to the drone "racer" already in the running world.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export PATH="$HOME/miniconda3/envs/px4/bin:$PATH"
LOG="${1:-/tmp/aigp_px4.log}"
cd "$PX4_DIR"
rm -rf build/px4_sitl_default/rootfs/0/eeprom 2>/dev/null
PX4_SYS_AUTOSTART=4001 PX4_GZ_STANDALONE=1 PX4_GZ_WORLD=aigp_course PX4_GZ_MODEL_NAME=racer \
PX4_GZ_NO_FOLLOW=1 nohup ./build/px4_sitl_default/bin/px4 -d > "$LOG" 2>&1 &
echo $! > /tmp/aigp_px4.pid
for i in $(seq 1 90); do grep -q "Ready for takeoff\|Startup script returned successfully" "$LOG" && { echo "px4 up (pid $(cat /tmp/aigp_px4.pid))"; exit 0; }; sleep 0.5; done
echo "px4 did not come up; see $LOG"; tail -20 "$LOG"; exit 1
