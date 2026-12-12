#!/usr/bin/env bash
# Showcase batch across courses. One simulation at a time; finished runs are skipped.
# Each line: course mode speed seed
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="--approach-slope 1.5 --approach-min 3.0 --commit-frac 1.0 --commit-s 0.35 --vz-max 5.0 --steer vector --timeout 200"
MEMFLAGS="--recall-heading --async-recall --recall-device cpu --assoc-nearest"
PLAN=${PLAN:-"
course20 gt 7 1
course20 det 7 1
course20 vision 7 1
course20 vision 7 2
map_a gt 7 1
map_a det 7 1
map_a vision 7 1
map_b gt 7 1
map_b det 7 1
map_b vision 7 1
map_c gt 7 1
map_c det 7 1
map_c vision 7 1
tech20 gt 5 1
tech20 det 5 1
tech20 vision 5 1
tech20 fused 5 1
tech20 fused 5 2
"}
echo "$PLAN" | while read course mode v seed; do
  [ -z "$course" ] && continue
  OUT="$HERE/../data/gz_runs/show_${course}_${mode}_v${v}_seed${seed}"
  [ -f "$OUT/result.json" ] && { echo "skip $course $mode v$v s$seed"; continue; }
  EXTRA=""; [ "$mode" = "fused" ] && EXTRA="$MEMFLAGS"
  AIGP_COURSE=$course "$HERE/run_trial.sh" "$mode" "$seed" "$OUT" --v-cruise "$v" $BASE $EXTRA > /dev/null
  python3 -c "
import json; r=json.load(open('$OUT/result.json')); n=r['n_gates']; p=len(r['passed'])
print(f\"{'$course':9s} {r['mode']:7s} v={$v} seed={$seed}  {p:2d}/{n}  \" + (f\"LAP {r['lap_time']:.2f}s\" if r['lap_time'] and p==n else ('CRASH' if r['crashed'] else ('finished, missed '+str(r['missed']) if r['finished'] else 'TIMEOUT'))))" 2>/dev/null || echo "$course $mode v$v s$seed: no result"
done
