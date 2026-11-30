"""
glue.py -- Step 5: glue frames back into a video.

For every frame index the processed frame is used if it exists, otherwise the original frame
(so process.py may write only the key segment).

Usage
-----
    python glue.py --orig work/frames --proc work/processed --out result.mp4
    python glue.py --orig work/frames --proc work/processed --out compare.mp4 --side-by-side
    python glue.py --orig work/debug/4_panels --out debug_panels.mp4 --fps 6      # debug panels as a video
    python glue.py ... --audio input.mp4      # copy the audio track of the source video (needs ffmpeg)
"""
import argparse
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

from utils import label, list_frames, read_meta
from video_io import ffmpeg_exe


def glue(orig_dir, out_path, proc_dir=None, fps=None, side_by_side=False, audio=None):
    files = list_frames(orig_dir)
    meta = read_meta(orig_dir)
    fps = fps or meta.get("fps", 30.0)

    def frame_at(f):
        o = cv2.imread(f)
        p = None
        if proc_dir:
            pf = os.path.join(proc_dir, os.path.basename(f))
            if os.path.exists(pf):
                p = cv2.imread(pf)
        res = p if p is not None else o
        if side_by_side:
            res = np.hstack([label(o, "original"), label(res, "result" if p is not None else "result (unchanged)")])
        return res, p is not None

    first, _ = frame_at(files[0])
    h, w = first.shape[:2]
    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n_proc = 0
    for f in files:
        img, used = frame_at(f)
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))
        vw.write(img)
        n_proc += used
    vw.release()

    ffmpeg = ffmpeg_exe()  # system ffmpeg, else the one bundled with imageio-ffmpeg
    if ffmpeg:  # re-encode to H.264 so it plays everywhere (+ optional audio)
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", tmp]
        if audio:
            ss = meta.get("start_frame_in_source", 0) / meta.get("src_fps", fps)
            cmd += ["-ss", f"{ss:.3f}", "-i", audio, "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-shortest"]
        cmd += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                "-pix_fmt", "yuv420p", out_path]
        subprocess.run(cmd, check=True)
        os.remove(tmp)
    else:
        shutil.move(tmp, out_path)
        if audio:
            print("[glue] ffmpeg not found -> audio not copied")
    print(f"[glue] {len(files)} frames ({n_proc} processed) @ {fps:.2f} fps -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Glue frames back into a video.")
    ap.add_argument("--orig", required=True, help="original frames (from slicer.py) or any frame_*.png folder")
    ap.add_argument("--proc", default=None, help="processed frames (override originals with the same name)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--side-by-side", action="store_true")
    ap.add_argument("--audio", default=None, help="source video to copy the audio from")
    a = ap.parse_args()
    glue(a.orig, a.out, a.proc, a.fps, a.side_by_side, a.audio)


if __name__ == "__main__":
    main()
