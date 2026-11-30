#!/usr/bin/env bash
# Run the T-1000 pass-through on every before/after pair in videos/  ->  work/<pair>/result.mp4
# usage: bash run_all.sh [extra t1000.py args]      e.g.  bash run_all.sh --r-max 8 --body-chrome 0.5
set -e
PY=${PY:-python}
for b in videos/*_walk_before*.mp4; do
  a=${b/_before/_after}
  [ -f "$a" ] || { echo "no partner for $b"; continue; }
  name=$(basename "$b" .mp4); person=${name%%_*}; idx=${name##*before}
  echo "=== $person pair $idx"
  $PY t1000.py --before "$b" --after "$a" --out "work/${person}_${idx}" "$@"
done
