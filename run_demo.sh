#!/usr/bin/env bash
# End-to-end demo on the synthetic scene. Run from inside this folder:  bash run_demo.sh
set -e
W=work_demo
HSV="--hsv-lo 90 30 40 --hsv-hi 120 120 200"      # range of the synthetic blue-grey bars

python synth_test.py --out $W/synth

# ---- plate mode (recommended): video without bars + clean plate with bars
python slicer.py $W/synth/walk.mp4 --out $W/frames
python process.py --frames $W/frames --plate $W/synth/plate.png --out $W/processed --debug $W/debug \
                  $HSV --r-max 14 --schedule pass
python glue.py --orig $W/frames --proc $W/processed --out $W/result.mp4
python glue.py --orig $W/frames --proc $W/processed --out $W/result_side_by_side.mp4 --side-by-side
python glue.py --orig $W/debug/4_panels --out $W/debug_panels.mp4 --fps 4

# ---- single mode: bars already in the video
python slicer.py $W/synth/walk_with_bars.mp4 --out $W/frames_single
python process.py --frames $W/frames_single --out $W/processed_single --debug $W/debug_single \
                  $HSV --r-max 14 --fill extrude
python glue.py --orig $W/frames_single --proc $W/processed_single --out $W/result_single.mp4

# ---- example ablation: fill modes on the same frames
for f in chrome extrude flat; do
  python process.py --frames $W/frames --plate $W/synth/plate.png --out $W/abl_$f --debug $W/abl_debug_$f \
                    $HSV --r-max 14 --schedule pass --fill $f --debug-every 0
done
python compare.py --runs $W/abl_chrome $W/abl_extrude $W/abl_flat --names chrome extrude flat \
                  --frames 30 38 46 --crop 380 60 200 360 --out $W/ablation_fill.png
echo "done -> $W/"
