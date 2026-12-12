#!/usr/bin/env bash
# One closed-loop trial: fresh Gazebo + PX4 + AI-GP bridge, then the pilot.
# usage: sim/run_trial.sh <mode> <seed> <outdir> [extra pilot args...]
# Course: AIGP_COURSE (default aigp_course). If PX4 refuses to arm (an occasional SITL
# start-up flake: "resolve system health failures"), the trial is retried once from scratch.
MODE=$1; SEED=$2; OUT=$3; shift 3
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
for attempt in 1 2; do
  "$HERE/gz/stop_all.sh" >/dev/null
  "$HERE/gz/start_gz.sh" "$OUT/gz.log" >/dev/null || exit 1
  "$HERE/gz/start_px4.sh" "$OUT/px4.log" >/dev/null || exit 1
  source "$HERE/gz/env.sh"
  nohup /usr/bin/python3 "$HERE/gz/aigp_bridge.py" --course "$HERE/gz/${AIGP_COURSE:-aigp_course}.json" \
      --log-dir "$OUT" > "$OUT/bridge.log" 2>&1 &
  BRIDGE=$!
  sleep 2
  timeout 240 "$HOME/miniconda3/envs/dronevision/bin/python" "$HERE/pilot/pilot.py" \
      --mode "$MODE" --seed "$SEED" --out "$OUT" "$@" > "$OUT/pilot.log" 2>&1
  kill $BRIDGE 2>/dev/null
  "$HERE/gz/stop_all.sh" >/dev/null
  if grep -q "could not engage offboard" "$OUT/pilot.log" && [ $attempt -eq 1 ]; then
    echo "PX4 refused to arm; retrying trial once" >&2
    continue
  fi
  break
done
grep -h "referee\|RESULT" "$OUT/bridge.log" "$OUT/pilot.log" | tail -10
