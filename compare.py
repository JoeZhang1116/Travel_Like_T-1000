"""
compare.py -- build a comparison grid from several processed folders (for the ablation figures in the report).
Rows = runs, columns = frames.

    python compare.py --runs work/out_chrome work/out_extrude work/out_flat \
                      --names chrome extrude flat --frames 30 38 46 --crop 380 60 200 360 --out grid.png
"""
import argparse
import os

import cv2

from utils import panel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="processed frame folders")
    ap.add_argument("--names", nargs="+", default=None)
    ap.add_argument("--frames", nargs="+", type=int, required=True)
    ap.add_argument("--crop", nargs=4, type=int, default=None, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--tile-width", type=int, default=240)
    ap.add_argument("--out", default="compare.png")
    a = ap.parse_args()
    names = a.names or [os.path.basename(os.path.normpath(r)) for r in a.runs]
    ims, titles = [], []
    for run, name in zip(a.runs, names):
        for i in a.frames:
            im = cv2.imread(os.path.join(run, f"frame_{i:05d}.png"))
            if im is None:
                raise FileNotFoundError(f"{run}/frame_{i:05d}.png")
            if a.crop:
                x, y, w, h = a.crop
                im = im[y:y + h, x:x + w]
            ims.append(im)
            titles.append(f"{name} | {i}")
    cv2.imwrite(a.out, panel(ims, titles, cols=len(a.frames), width=a.tile_width))
    print(f"[compare] -> {a.out}")


if __name__ == "__main__":
    main()
