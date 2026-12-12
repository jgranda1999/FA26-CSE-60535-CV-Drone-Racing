#!/usr/bin/env bash
# Closed-loop evaluation: each vision mode flies the course from a fresh simulator.
# usage: sim/run_eval.sh "<seeds>" [modes] [extra pilot args...]
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEEDS=${1:-"11 12 13 14 15"}; MODES=${2:-"det recall fused"}; shift 2 2>/dev/null
TAG=${TAG:-v4}
for s in $SEEDS; do for m in $MODES; do
  "$HERE/run_trial.sh" "$m" "$s" "$HERE/../data/gz_runs/${TAG}_${m}_seed$s" --save-frames "$@" | grep RESULT | cut -c1-200
done; done
