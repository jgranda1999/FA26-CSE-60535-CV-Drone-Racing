#!/usr/bin/env bash
# Generalization test: fly unseen maps with NO map-specific data or tuning.
#   gt      perfect perception (upper bound, same guidance)
#   det     Part 3-5 pipeline: top-ranked detection only
#   vision  map-agnostic pilot: detector + EKF (gyro, nearest-gate association) + look-ahead
# usage: sim/run_generalization.sh "<maps>" [speed] [seed]
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAPS=${1:-"map_a map_b map_c"}; V=${2:-7}; SEED=${3:-1}
FAST="--approach-slope 1.5 --approach-min 3.0 --commit-frac 1.0 --commit-s 0.35 --vz-max 5.0 --steer vector --timeout 200"
for map in $MAPS; do for m in gt det vision; do
  OUT="$HERE/../data/gz_runs/gen_${map}_${m}_v${V}_seed$SEED"
  [ -f "$OUT/result.json" ] && { echo "skip $map $m"; continue; }
  AIGP_COURSE=$map "$HERE/run_trial.sh" "$m" "$SEED" "$OUT" --v-cruise "$V" $FAST > /dev/null
  python3 -c "
import json; r=json.load(open('$OUT/result.json'))
print(f\"{'$map':6s} {r['mode']:7s} passed {len(r['passed']):2d}/{r['n_gates']} missed {len(r['missed'])} \" + (f\"LAP {r['lap_time']:.2f}s\" if r['lap_time'] and len(r['passed'])==r['n_gates'] else ('CRASH' if r['crashed'] else 'finished w/ misses' if r['finished'] else 'TIMEOUT')))" 2>/dev/null || echo "$map $m: no result"
done; done
