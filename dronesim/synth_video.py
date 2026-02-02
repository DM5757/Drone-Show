"""
Synthetic video generation for drone target tasks.
"""
from __future__ import annotations
import numpy as np
import cv2
from pathlib import Path


def make_synthetic_video(
    out_path: Path,
    duration_s: float = 6.0,
    fps: int = 30,
    W: int = 640,
    H: int = 360,
) -> None:
    """
    Generates a high-contrast video: a filled shape moving on a clean background.
    Perfect for Task 3 robustness.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))

    T = int(duration_s * fps)
    for k in range(T):
        t = k / fps
        frame = np.full((H, W, 3), 255, dtype=np.uint8)

        # moving "blob"
        cx = int(W * (0.2 + 0.6 * (0.5 + 0.5 * np.sin(2 * np.pi * t / duration_s))))
        cy = int(H * (0.5 + 0.2 * np.sin(4 * np.pi * t / duration_s)))
        r = int(40 + 12 * np.sin(2 * np.pi * t / duration_s))

        cv2.circle(frame, (cx, cy), r, (0, 0, 0), thickness=-1)

        # add a small rotating triangle attached (more interesting silhouette)
        angle = 2 * np.pi * t / duration_s
        pts = np.array([
            [cx + int(1.8 * r * np.cos(angle)), cy + int(1.8 * r * np.sin(angle))],
            [cx + int(1.0 * r * np.cos(angle + 2.3)), cy + int(1.0 * r * np.sin(angle + 2.3))],
            [cx + int(1.0 * r * np.cos(angle - 2.3)), cy + int(1.0 * r * np.sin(angle - 2.3))],
        ], dtype=np.int32)
        cv2.fillConvexPoly(frame, pts, (0, 0, 0))

        vw.write(frame)

    vw.release()


