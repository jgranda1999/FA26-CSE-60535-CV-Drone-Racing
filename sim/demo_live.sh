#!/usr/bin/env bash
# Live demo: simulator + Gazebo GUI + pilot-view window.
# usage: [AIGP_COURSE=course20] sim/demo_live.sh [mode] [seed] [speed m/s]   (fast guidance profile)
#   GUI=0 skips the Gazebo 3D window (lighter); the pilot-view window always opens
#   modes: vision (map-agnostic, no memory) | fused (needs a memory for the course) | det | gt
MODE=${1:-fused}; SEED=${2:-21}; SPEED=${3:-7}
FAST="--approach-slope 1.5 --approach-min 3.0 --commit-frac 1.0 --commit-s 0.35 --vz-max 5.0 --steer vector --recall-heading --async-recall --recall-device cpu --assoc-nearest --timeout 200 ${EXTRA:-}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/../data/gz_runs/demo_${AIGP_COURSE:-aigp_course}_${MODE}_v${SPEED}_seed$SEED"; mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
"$HERE/gz/stop_all.sh" >/dev/null
"$HERE/gz/start_gz.sh" "$OUT/gz.log" || exit 1
# GUI=0 skips the Gazebo 3D window (it renders the scene a second time on the same GPU)
[ "${GUI:-1}" != "0" ] && "$HERE/gz/start_gui.sh"
"$HERE/gz/start_px4.sh" "$OUT/px4.log" || exit 1
source "$HERE/gz/env.sh"
nohup /usr/bin/python3 "$HERE/gz/aigp_bridge.py" --course "$HERE/gz/${AIGP_COURSE:-aigp_course}.json" --log-dir "$OUT" > "$OUT/bridge.log" 2>&1 &
BRIDGE=$!
sleep 6   # give the GUI time to open
"$HOME/miniconda3/envs/dronevision/bin/python" "$HERE/pilot/pilot.py" --mode "$MODE" --seed "$SEED" --out "$OUT" --show --save-frames --v-cruise "$SPEED" $FAST
kill $BRIDGE 2>/dev/null
grep -h "referee" "$OUT/bridge.log"
python3 -c "import json;r=json.load(open('$OUT/result.json'));print('LAP TIME:', r['lap_time'], 's' if r['lap_time'] else '(not completed)')"
echo "Gazebo GUI left open; run sim/gz/stop_all.sh to close everything."
