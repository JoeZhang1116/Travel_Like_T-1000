"""
hsv_picker.py -- find the HSV range of your bars.

Interactive (opens a window with 6 trackbars, press q / Esc to quit and print the arguments):
    python hsv_picker.py plate.png

Non-interactive (give a rectangle that lies on a bar; prints a suggested range from percentiles):
    python hsv_picker.py plate.png --roi 400 100 20 300        # x y w h
"""
import argparse

import cv2
import numpy as np

from bar_mask import hsv_threshold


def suggest_from_roi(img, x, y, w, h, margin=(8, 30, 30)):
    hsv = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    lo = np.percentile(hsv, 2, axis=0) - margin
    hi = np.percentile(hsv, 98, axis=0) + margin
    lo = np.clip(lo, 0, [180, 255, 255]).astype(int)
    hi = np.clip(hi, 0, [180, 255, 255]).astype(int)
    return lo, hi


def interactive(img):
    win = "hsv picker (q to quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    for name, mx, init in [("H lo", 180, 0), ("S lo", 255, 0), ("V lo", 255, 0),
                           ("H hi", 180, 180), ("S hi", 255, 80), ("V hi", 255, 90)]:
        cv2.createTrackbar(name, win, init, mx, lambda v: None)
    scale = 900 / img.shape[1]
    small = cv2.resize(img, None, fx=scale, fy=scale)
    while True:
        lo = [cv2.getTrackbarPos(k, win) for k in ("H lo", "S lo", "V lo")]
        hi = [cv2.getTrackbarPos(k, win) for k in ("H hi", "S hi", "V hi")]
        m = hsv_threshold(small, lo, hi)
        vis = np.hstack([small, cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)])
        cv2.imshow(win, vis)
        if cv2.waitKey(30) & 0xFF in (ord("q"), 27):
            break
    cv2.destroyAllWindows()
    return lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    a = ap.parse_args()
    img = cv2.imread(a.image)
    if img is None:
        raise IOError(a.image)
    lo, hi = suggest_from_roi(img, *a.roi) if a.roi else interactive(img)
    print("--hsv-lo {} {} {} --hsv-hi {} {} {}".format(*lo, *hi))


if __name__ == "__main__":
    main()
