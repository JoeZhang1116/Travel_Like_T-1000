"""
synth_test.py -- generate a synthetic test scene so the whole pipeline can be debugged before shooting.

Writes (default folder synth/):
    plate.png            empty scene WITH bars                      (clean plate)
    walk.mp4             scene WITHOUT bars, a person walks toward the camera through the bar plane
                         (first 0.5 s empty -> background model)    -> plate mode
    walk_with_bars.mp4   same walk with the bars drawn in front      -> single mode
The person casts a soft floor shadow (tests shadow suppression) and the frames have sensor noise.
"""
import argparse
import os

import cv2
import numpy as np

W, H, FPS = 960, 540, 30
Y_HORIZON, Y_WALL, Y_BAR_FLOOR = 0.35 * H, 0.60 * H, 0.72 * H
BAR_XS, BAR_W = [300, 390, 480, 570, 660], 16
CROSS_Y, CROSS_H = int(0.40 * H), 14


def background(rng):
    img = np.zeros((H, W, 3), np.float32)
    img[: int(Y_WALL)] = (185, 180, 170)                                   # wall (BGR, pale blue-grey)
    img[int(Y_WALL):] = (92, 104, 118)                                    # floor
    for y in range(int(Y_WALL) + 12, H, 26):                              # floor tiles
        cv2.line(img, (0, y), (W, y), (80, 92, 104), 1)
    for x in range(-600, W + 600, 70):
        cv2.line(img, (W // 2 + (x - W // 2) // 6, int(Y_WALL)), (x, H), (80, 92, 104), 1)
    cv2.rectangle(img, (80, 60), (220, 200), (120, 150, 170), -1)          # a poster on the wall
    cv2.rectangle(img, (760, 90), (880, 260), (150, 120, 110), -1)
    img += rng.normal(0, 4, img.shape).astype(np.float32)                 # wall texture
    return cv2.GaussianBlur(img, (0, 0), 1.2)


def draw_bars(img):
    out = img.copy()
    top, bottom = int(0.05 * H), int(Y_BAR_FLOOR)
    prof = np.cos(np.linspace(-1.2, 1.2, BAR_W))                           # cylindrical shading
    for x in BAR_XS:
        for k in range(BAR_W):
            v = 0.55 + 0.6 * prof[k]
            out[top:bottom, x - BAR_W // 2 + k] = np.array((118, 100, 82)) * v
    prof_h = np.cos(np.linspace(-1.2, 1.2, CROSS_H))
    for k in range(CROSS_H):
        out[CROSS_Y + k, BAR_XS[0] - 20:BAR_XS[-1] + 20] = np.array((118, 100, 82)) * (0.55 + 0.6 * prof_h[k])
    return out


def draw_person(img, foot_y, cx, phase):
    """Very simple walking person; size from the ground-plane perspective."""
    out = img.copy()
    hp = 1.09 * (foot_y - Y_HORIZON)                    # body height in px
    u = hp / 10.0
    skin, uni, dark = (150, 172, 212), (72, 46, 30), (30, 25, 25)
    # floor shadow (multiplicative)
    sh = np.ones((H, W), np.float32)
    cv2.ellipse(sh, (int(cx + 1.5 * u), int(foot_y)), (int(2.6 * u), int(0.5 * u)), 0, 0, 360, 0.6, -1)
    sh = cv2.GaussianBlur(sh, (0, 0), 0.4 * u)
    out *= sh[..., None]
    swing = np.sin(phase) * 0.9 * u
    # legs
    for s in (-1, 1):
        x0, x1 = int(cx + s * 0.55 * u), int(cx + s * 0.55 * u + s * swing)
        cv2.line(out, (x0, int(foot_y - 4.6 * u)), (x1, int(foot_y - 0.3 * u)), uni, max(2, int(1.0 * u)))
        cv2.ellipse(out, (x1, int(foot_y - 0.2 * u)), (int(0.6 * u), int(0.3 * u)), 0, 0, 360, dark, -1)
    # torso + arms
    cv2.rectangle(out, (int(cx - 1.3 * u), int(foot_y - 8.0 * u)), (int(cx + 1.3 * u), int(foot_y - 4.4 * u)), uni, -1)
    for s in (-1, 1):
        cv2.line(out, (int(cx + s * 1.45 * u), int(foot_y - 7.7 * u)),
                 (int(cx + s * 1.7 * u - s * swing * 0.5), int(foot_y - 4.9 * u)), uni, max(2, int(0.75 * u)))
    for k in range(3):                                   # uniform buttons / badge (some texture)
        cv2.circle(out, (int(cx + 0.15 * u), int(foot_y - (7.4 - k) * u)), max(1, int(0.12 * u)), (160, 160, 150), -1)
    cv2.rectangle(out, (int(cx - 1.0 * u), int(foot_y - 7.4 * u)), (int(cx - 0.4 * u), int(foot_y - 7.0 * u)),
                  (40, 140, 170), -1)
    # head
    cv2.rectangle(out, (int(cx - 0.35 * u), int(foot_y - 8.6 * u)), (int(cx + 0.35 * u), int(foot_y - 7.9 * u)), skin, -1)
    cv2.ellipse(out, (int(cx), int(foot_y - 9.2 * u)), (int(0.75 * u), int(0.95 * u)), 0, 0, 360, skin, -1)
    cv2.ellipse(out, (int(cx), int(foot_y - 9.75 * u)), (int(0.78 * u), int(0.5 * u)), 0, 180, 360, dark, -1)
    for s in (-1, 1):
        cv2.circle(out, (int(cx + s * 0.3 * u), int(foot_y - 9.3 * u)), max(1, int(0.09 * u)), (40, 40, 40), -1)
    cv2.line(out, (int(cx - 0.25 * u), int(foot_y - 8.75 * u)), (int(cx + 0.25 * u), int(foot_y - 8.75 * u)),
             (90, 90, 150), max(1, int(0.08 * u)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synth")
    ap.add_argument("--seconds", type=float, default=3.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    bg = background(rng)
    plate = draw_bars(bg)
    cv2.imwrite(os.path.join(a.out, "plate.png"), np.clip(plate + rng.normal(0, 2, plate.shape), 0, 255).astype(np.uint8))

    n, n_empty = int(a.seconds * FPS), int(0.5 * FPS)
    vw1 = cv2.VideoWriter(os.path.join(a.out, "walk.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    vw2 = cv2.VideoWriter(os.path.join(a.out, "walk_with_bars.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(n):
        f = bg.copy()
        if i >= n_empty:
            s = (i - n_empty) / (n - n_empty - 1)
            foot = 0.60 * H + s * (0.985 * H - 0.60 * H)
            f = draw_person(f, foot, 455 + 25 * s, phase=i * 0.45)
        noise = rng.normal(0, 2.0, f.shape)
        vw1.write(np.clip(f + noise, 0, 255).astype(np.uint8))
        vw2.write(np.clip(draw_bars(f) + noise, 0, 255).astype(np.uint8))
    vw1.release()
    vw2.release()
    print(f"[synth] {n} frames -> {a.out}/ (plate.png, walk.mp4, walk_with_bars.mp4)")


if __name__ == "__main__":
    main()
