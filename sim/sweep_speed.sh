#!/usr/bin/env bash
# Speed sweep: fly each mode at several cruise speeds with the fast guidance profile; print lap times.
# usage: sim/sweep_speed.sh "<modes>" "<speeds>" [seed] [tag]
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODES=${1:-"gt fused"}; SPEEDS=${2:-"5 7 9 11"}; SEED=${3:-31}; TAG=${4:-fast}
FAST="--approach-slope 1.5 --approach-min 3.0 --commit-frac 1.0 --commit-s 0.35 --vz-max 5.0 ${EXTRA:-}"
for v in $SPEEDS; do for m in $MODES; do
  OUT="$HERE/../data/gz_runs/${TAG}_${m}_v${v}_seed$SEED"
  [ -f "$OUT/result.json" ] && { echo "skip $m v=$v (done)"; continue; }
  "$HERE/run_trial.sh" "$m" "$SEED" "$OUT" --v-cruise "$v" $FAST > /dev/null
  python3 -c "
import json; r=json.load(open('$OUT/result.json'))
print(f\"{r['mode']:6s} v={$v:>4} passed {len(r['passed'])}/{r.get('n_gates') or 6} missed {len(r['missed'])} \" + (f\"LAP {r['lap_time']:.2f}s\" if r['lap_time'] else ('CRASH' if r['crashed'] else 'TIMEOUT')) + f\"  splits {r['splits']}\")" 2>/dev/null || echo "$m v=$v: no result"
done; done
