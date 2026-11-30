"""video_io.py -- read a whole clip into memory, write H.264 mp4 (ffmpeg from PATH or imageio-ffmpeg)."""
import shutil
import subprocess

import cv2
import numpy as np


def read_video(path, resize_width=None):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if resize_width and f.shape[1] != resize_width:
            h = int(round(f.shape[0] * resize_width / f.shape[1] / 2)) * 2
            f = cv2.resize(f, (resize_width, h), interpolation=cv2.INTER_AREA)
        frames.append(f)
    cap.release()
    if not frames:
        raise IOError(f"No frames in {path}")
    return frames, fps


def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


class VideoWriter:
    """H.264 (yuv420p, plays everywhere) through an ffmpeg pipe; falls back to OpenCV mp4v."""

    def __init__(self, path, fps, size, crf=18):
        self.size = size
        exe = ffmpeg_exe()
        if exe:
            w, h = size
            cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                   "-r", f"{fps:.4f}", "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                   "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            self.vw = None
        else:
            self.proc = None
            self.vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, img):
        if (img.shape[1], img.shape[0]) != tuple(self.size):
            img = cv2.resize(img, tuple(self.size))
        if self.proc:
            self.proc.stdin.write(np.ascontiguousarray(img).tobytes())
        else:
            self.vw.write(img)

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait()
        else:
            self.vw.release()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
