#!/usr/bin/env bash
# Fly ground-truth-guided laps with random aim offsets/speeds and save frames (memory training data).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for s in "$@"; do "$HERE/run_trial.sh" gt "$s" "$HERE/../data/gz_runs/gt_seed$s" --save-frames --v-cruise-random | grep RESULT; done
