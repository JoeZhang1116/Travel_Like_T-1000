"""
slicer.py -- Step 0: slice a video into numbered PNG frames.

Usage
-----
    python slicer.py input.mp4 --out work/frames
    python slicer.py input.mp4 --out work/frames --start 2.0 --end 8.5 --resize-width 960

Writes
------
    <out>/frame_00000.png, frame_00001.png, ...
    <out>/meta.json   (fps, size, frame count, source info -> used by process.py / glue.py)
"""
import argparse
import json
import os

import cv2


def slice_video(video_path, out_dir, start_s=0.0, end_s=None, every=1, resize_width=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_f = int(round(start_s * src_fps))
    end_f = total if end_s is None else min(total, int(round(end_s * src_fps)))

    os.makedirs(out_dir, exist_ok=True)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    idx_src, n_out, size = start_f, 0, None
    while idx_src < end_f:
        ok, frame = cap.read()
        if not ok:
            break
        if (idx_src - start_f) % every == 0:
            if resize_width and frame.shape[1] != resize_width:
                h = int(round(frame.shape[0] * resize_width / frame.shape[1]))
                frame = cv2.resize(frame, (resize_width, h), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(out_dir, f"frame_{n_out:05d}.png"), frame)
            size = frame.shape[1], frame.shape[0]
            n_out += 1
        idx_src += 1
    cap.release()

    meta = {
        "source": os.path.abspath(video_path),
        "src_fps": src_fps,
        "fps": src_fps / every,
        "every": every,
        "start_frame_in_source": start_f,
        "n_frames": n_out,
        "width": size[0] if size else None,
        "height": size[1] if size else None,
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[slicer] {n_out} frames -> {out_dir}  ({meta['width']}x{meta['height']} @ {meta['fps']:.2f} fps)")
    return meta


def main():
    ap = argparse.ArgumentParser(description="Slice a video into PNG frames.")
    ap.add_argument("video")
    ap.add_argument("--out", required=True, help="output folder for frames")
    ap.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    ap.add_argument("--end", type=float, default=None, help="end time in seconds")
    ap.add_argument("--every", type=int, default=1, help="keep every N-th frame")
    ap.add_argument("--resize-width", type=int, default=None,
                    help="resize frames to this width (e.g. 960) to speed up processing")
    a = ap.parse_args()
    slice_video(a.video, a.out, a.start, a.end, a.every, a.resize_width)


if __name__ == "__main__":
    main()
