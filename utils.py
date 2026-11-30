"""utils.py -- small shared helpers (I/O, median background, debug visualisation)."""
import glob
import json
import os

import cv2
import numpy as np


# ----------------------------------------------------------------------------- I/O
def list_frames(frames_dir):
    files = sorted(glob.glob(os.path.join(frames_dir, "frame_*.png")))
    if not files:
        raise FileNotFoundError(f"No frame_*.png in {frames_dir} (run slicer.py first)")
    return files


def read_meta(frames_dir):
    p = os.path.join(frames_dir, "meta.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {"fps": 30.0}


def median_image(images):
    """Pixel-wise median of a list of BGR images (robust 'clean plate')."""
    return np.median(np.stack(images, 0), axis=0).astype(np.uint8)


def load_plate(path, size=None, n=15):
    """Load a clean plate from an image file, or the median of the first n frames of a video."""
    img = cv2.imread(path)
    if img is None:  # try as a video
        cap = cv2.VideoCapture(path)
        frames = []
        while len(frames) < n:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        if not frames:
            raise IOError(f"Cannot read plate: {path}")
        img = median_image(frames)
    if size is not None and (img.shape[1], img.shape[0]) != tuple(size):
        img = cv2.resize(img, tuple(size), interpolation=cv2.INTER_AREA)
    return img


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p


# ----------------------------------------------------------------------- debug viz
def to_bgr(img):
    if img.dtype == bool:
        img = img.astype(np.uint8) * 255
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def overlay(img, mask, color=(0, 255, 0), alpha=0.45):
    """Tint mask pixels of img with color."""
    out = img.copy()
    m = mask.astype(bool)
    out[m] = (out[m] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    return out


def label(img, text, scale=0.6):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], int(28 * scale / 0.6)), (0, 0, 0), -1)
    cv2.putText(out, text, (6, int(20 * scale / 0.6)), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), 1, cv2.LINE_AA)
    return out


def panel(images, titles, cols=2, width=480):
    """Tile images (with titles) into one debug panel."""
    tiles = []
    for im, t in zip(images, titles):
        im = to_bgr(im)
        h = int(im.shape[0] * width / im.shape[1])
        tiles.append(label(cv2.resize(im, (width, h)), t))
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def plot_curves(path, xs, curves, title="", xlabel="frame", ylabel="", vlines=(), hlines=()):
    """Save a simple line plot. curves = [(ys, label), ...]; vlines/hlines = [(value, label), ...]."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[utils] matplotlib not installed, skip plot", path)
        return
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=120)
    for ys, lab in curves:
        ax.plot(xs, ys, label=lab)
    for v, lab in vlines:
        ax.axvline(v, ls="--", c="gray")
        ax.text(v, ax.get_ylim()[1], f" {lab}", va="top", fontsize=8, color="gray")
    for v, lab in hlines:
        ax.axhline(v, ls=":", c="k", label=lab)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
