"""
Render animations from saved NPZ trajectory files.
"""
from __future__ import annotations
import argparse
from pathlib import Path

from .utils import load_npz_trajectories
from .visualize import animate_3d, animate_topdown


def main():
    ap = argparse.ArgumentParser(description="Render animations from NPZ trajectory file")
    ap.add_argument("--npz", type=str, required=True, help="Path to trajectories.npz file")
    ap.add_argument("--out_dir", type=str, required=True, help="Output directory for animations")
    ap.add_argument("--fps", type=int, default=30, help="Frames per second for animations")
    ap.add_argument("--gif_only", action="store_true", help="Only save GIF files, skip MP4")
    args = ap.parse_args()

    npz_path = Path(args.npz)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load trajectory and metadata
    traj, meta = load_npz_trajectories(npz_path)
    print(f"[Render] Loaded trajectory: {traj.shape[0]} steps, {traj.shape[1]} drones")
    
    # Extract dt from metadata if available
    dt = meta.get("dt", None)
    if dt is None:
        print("[Render] Warning: dt not found in metadata, using stride=1")

    # Compute bounds from final frame (small padding, 5-10%)
    final_xy = traj[-1, :, :2]
    xmin, xmax = float(final_xy[:, 0].min()), float(final_xy[:, 0].max())
    ymin, ymax = float(final_xy[:, 1].min()), float(final_xy[:, 1].max())
    x_span = xmax - xmin
    y_span = ymax - ymin
    pad_x = max(0.05 * x_span, 0.1) if x_span > 0 else 0.1
    pad_y = max(0.05 * y_span, 0.1) if y_span > 0 else 0.1
    bounds_xy = (xmin - pad_x, xmax + pad_x, ymin - pad_y, ymax + pad_y)

    # Render top-down animation
    print("[Render] Rendering top-down animation...")
    animate_topdown(
        traj,
        out_path=out_dir / "animation_topdown",
        bounds_xy=bounds_xy,
        fps=args.fps,
        title="Task 1: Name (Top-down)",
        point_size=7,
        dt=dt,
        gif_only=args.gif_only,
    )

    # Render 3D animation
    print("[Render] Rendering 3D animation...")
    animate_3d(
        traj,
        out_path=out_dir / "animation",
        fps=args.fps,
        title="Task 1: Name Formation",
        point_size=16,
        dt=dt,
        gif_only=args.gif_only,
    )

    print(f"[Render] Saved animations to: {out_dir}")


if __name__ == "__main__":
    main()

