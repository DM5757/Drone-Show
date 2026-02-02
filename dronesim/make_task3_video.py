from __future__ import annotations

import argparse
from pathlib import Path
import math
import numpy as np
import cv2


def make_writer(path: Path, fps: int, w: int, h: int):
    """
    Preview-friendly defaults:
    - .avi -> XVID (often previews better in VS Code / Cursor)
    - .mp4 -> mp4v
    """
    suffix = path.suffix.lower()
    if suffix == ".avi":
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
    elif suffix == ".mp4":
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    else:
        raise ValueError(f"Unsupported output extension '{path.suffix}'. Use .avi or .mp4.")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(
            f"Could not open VideoWriter for {path}. "
            f"Try using .avi (XVID) or .mp4 (mp4v)."
        )
    return writer


def draw_object(frame: np.ndarray, cx: int, cy: int, shape: str, size: int, color: tuple[int, int, int], thickness: int):
    """
    Draw the moving object onto the frame.

    If thickness <= 0, draw a filled silhouette.
    If thickness > 0, draw an outline only with the given thickness.
    """
    draw_thickness = -1 if thickness <= 0 else int(thickness)

    if shape == "circle":
        cv2.circle(frame, (cx, cy), size, color, thickness=draw_thickness)

    elif shape == "square":
        x1, y1 = cx - size, cy - size
        x2, y2 = cx + size, cy + size
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness=-1)
    else:
        raise ValueError("shape must be 'circle' or 'square'")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/task3_synth.avi")
    ap.add_argument("--shape", choices=["circle", "square"], default="circle")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", "--w", dest="w", type=int, default=1280)
    ap.add_argument("--height", "--h", dest="h", type=int, default=720)
    ap.add_argument("--size", type=int, default=110, help="radius for circle, half-side for square")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--motion", choices=["none", "horizontal", "orbit", "lissajous"], default="lissajous",
                    help="Motion type: none=static, horizontal=sinusoidal left-right, orbit=circular, lissajous=complex")
    ap.add_argument("--amp_px", type=int, default=120, help="Amplitude in pixels for horizontal/orbit motion")
    ap.add_argument("--period_sec", type=float, default=6.0, help="Period in seconds for horizontal/orbit motion")
    ap.add_argument("--noise", type=float, default=0.0, help="Stddev of Gaussian noise to add to frames (0 = none)")
    ap.add_argument("--blur", type=int, default=0, help="Gaussian blur kernel size (must be odd, 0 = no blur)")
    ap.add_argument("--low_contrast", action="store_true", help="Use low contrast between background and object")
    ap.add_argument("--thickness", type=int, default=0, help="If >0, draw outline only with this thickness instead of filled shape")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    total_frames = int(round(args.seconds * args.fps))
    writer = make_writer(out_path, args.fps, args.w, args.h)

    # Keep margins so object stays fully in frame.
    margin = args.size + 40
    cx0, cy0 = args.w // 2, args.h // 2

    # Small random phase (deterministic) so it's not "too symmetric"
    ph1 = float(rng.uniform(0, 2 * math.pi))
    ph2 = float(rng.uniform(0, 2 * math.pi))

    # Configure background and object grayscale levels
    if args.low_contrast:
        bg_gray = 180  # light gray
        obj_gray = 120  # darker gray, but close -> low contrast
    else:
        bg_gray = 240  # very light
        obj_gray = 30   # dark object -> high contrast

    obj_color = (obj_gray, obj_gray, obj_gray)

    # Ensure blur kernel size is odd if requested
    blur_ksize = int(args.blur)
    if blur_ksize < 0:
        blur_ksize = 0
    if blur_ksize > 0 and blur_ksize % 2 == 0:
        blur_ksize += 1  # make it odd

    for k in range(total_frames):
        t = k / args.fps

        if args.motion == "none":
            x, y = cx0, cy0
        elif args.motion == "horizontal":
            # Simple horizontal sinusoidal motion
            x = cx0 + int(args.amp_px * math.sin(2.0 * math.pi * t / args.period_sec + ph1))
            y = cy0
        elif args.motion == "orbit":
            # Circular orbit
            x = cx0 + int(args.amp_px * math.cos(2.0 * math.pi * t / args.period_sec + ph1))
            y = cy0 + int(args.amp_px * math.sin(2.0 * math.pi * t / args.period_sec + ph1))
        else:  # lissajous (default)
            ax = (args.w // 2) - margin
            ay = (args.h // 2) - margin
            x = cx0 + int(ax * math.sin(2.0 * math.pi * (t / args.seconds) * 1.0 + ph1))
            y = cy0 + int(ay * math.sin(2.0 * math.pi * (t / args.seconds) * 2.0 + ph2))

        # Start from uniform gray background
        frame = np.full((args.h, args.w, 3), bg_gray, dtype=np.uint8)

        # Draw object (filled or outline depending on thickness)
        draw_object(frame, x, y, args.shape, args.size, obj_color, args.thickness)

        # Optional Gaussian noise (deterministic via rng)
        if args.noise and args.noise > 0.0:
            noise = rng.normal(0.0, float(args.noise), frame.shape).astype(np.float32)
            noisy = frame.astype(np.float32) + noise
            noisy = np.clip(noisy, 0.0, 255.0)
            frame = noisy.astype(np.uint8)

        # Optional Gaussian blur (must use odd kernel size)
        if blur_ksize > 1:
            frame = cv2.GaussianBlur(frame, (blur_ksize, blur_ksize), 0.0)

        writer.write(frame)

    writer.release()
    print(f"[make_task3_video] Wrote {out_path} ({total_frames} frames @ {args.fps} fps, motion={args.motion})")


if __name__ == "__main__":
    main()
