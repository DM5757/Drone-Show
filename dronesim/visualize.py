"""
Visualization utilities for drone trajectories and scenes.
"""
from __future__ import annotations
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.animation import PillowWriter

try:
    from matplotlib.animation import FFMpegWriter
    HAS_FFMPEG = True
except ImportError:
    HAS_FFMPEG = False



def _bounds_from_points_xy(xy: np.ndarray, pad_frac: float = 0.05) -> tuple[float, float, float, float]:
    """
    Compute bounds from points with percentage-based padding (default 5%).
    Falls back to absolute padding if span is too small.
    """
    xmin, xmax = float(xy[:, 0].min()), float(xy[:, 0].max())
    ymin, ymax = float(xy[:, 1].min()), float(xy[:, 1].max())
    x_span = xmax - xmin
    y_span = ymax - ymin
    pad_x = max(pad_frac * x_span, 0.1) if x_span > 0 else 0.1
    pad_y = max(pad_frac * y_span, 0.1) if y_span > 0 else 0.1
    return (xmin - pad_x, xmax + pad_x, ymin - pad_y, ymax + pad_y)


def animate_3d(
    traj: np.ndarray,  # (steps, N, 3)
    out_path: Path,
    fps: int = 30,
    title: str = "Drone Show",
    point_size: int = 16,
    dt: float | None = None,
    gif_only: bool = False,
    save_gif: bool = True,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    steps, N, _ = traj.shape
    # choose stride so that animation plays back close to real time
    if dt is not None and dt > 0.0:
        steps_per_sec = int(round(1.0 / dt))
        stride = max(1, int(round(steps_per_sec / fps)))
    else:
        stride = 1
    traj_vis = traj[::stride]
    steps_vis = traj_vis.shape[0]

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title(title)

    x = traj_vis[0, :, 0]
    y = traj_vis[0, :, 1]
    z = traj_vis[0, :, 2]
    scat = ax.scatter(x, y, z, s=point_size)

    # set fixed bounds based on the full trajectory for better readability
    pad_frac = 0.08
    xs = traj[:, :, 0].ravel()
    ys = traj[:, :, 1].ravel()
    zs = traj[:, :, 2].ravel()
    xmin, xmax = float(xs.min()), float(xs.max())
    ymin, ymax = float(ys.min()), float(ys.max())
    zmin, zmax = float(zs.min()), float(zs.max())
    x_span = xmax - xmin
    y_span = ymax - ymin
    z_span = zmax - zmin
    pad_x = pad_frac * (x_span + 1e-9)
    pad_y = pad_frac * (y_span + 1e-9)
    pad_z = pad_frac * (z_span + 1e-9)
    ax.set_xlim(xmin - pad_x, xmax + pad_x)
    ax.set_ylim(ymin - pad_y, ymax + pad_y)
    ax.set_zlim(zmin - pad_z, zmax + pad_z)

    def update(frame_idx: int):
        pts = traj_vis[frame_idx]
        scat._offsets3d = (pts[:, 0], pts[:, 1], pts[:, 2])
        return (scat,)

    anim = FuncAnimation(fig, update, frames=steps_vis, interval=1000 / fps, blit=False)

    # Save GIF (optional)
    if save_gif:
        gif_path = out_path.with_suffix(".gif")
        writer_gif = PillowWriter(fps=fps)
        anim.save(str(gif_path), writer=writer_gif, dpi=140)
        print(f"[Visualize] Saved GIF: {gif_path}")

    # Save MP4 if requested and FFmpeg is available
    if not gif_only:
        mp4_path = out_path.with_suffix(".mp4")
        if HAS_FFMPEG:
            try:
                writer_mp4 = FFMpegWriter(fps=fps)
                anim.save(str(mp4_path), writer=writer_mp4, dpi=140)
                print(f"[Visualize] Saved MP4: {mp4_path}")
            except Exception as e:
                print(f"[Visualize] Warning: Failed to save MP4 ({e}), GIF saved instead")
        else:
            print(f"[Visualize] Warning: FFmpeg not available, skipping MP4")

    plt.close(fig)


def animate_topdown(
    traj: np.ndarray,  # (steps, N, 3)
    out_path: Path,
    bounds_xy: tuple[float, float, float, float] | None = None,
    fps: int = 30,
    title: str = "Drone Show (Top-down)",
    point_size: int = 16,
    dt: float | None = None,
    gif_only: bool = False,
    save_gif: bool = True,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    steps, N, _ = traj.shape
    # choose stride so that animation plays back close to real time
    if dt is not None and dt > 0.0:
        steps_per_sec = int(round(1.0 / dt))
        stride = max(1, int(round(steps_per_sec / fps)))
    else:
        stride = 1
    traj_vis = traj[::stride]
    steps_vis = traj_vis.shape[0]

    fig, ax = plt.subplots()
    ax.set_title(title)

    x = traj_vis[0, :, 0]
    y = traj_vis[0, :, 1]
    # small marker size for readability (6-8 range)
    point_size_actual = max(6, min(8, point_size))
    scat = ax.scatter(x, y, s=point_size_actual)

    if bounds_xy is None:
        # use bounds from full trajectory with small padding (5-10%)
        xs = traj[:, :, 0].ravel()
        ys = traj[:, :, 1].ravel()
        xmin, xmax = float(xs.min()), float(xs.max())
        ymin, ymax = float(ys.min()), float(ys.max())
        x_span = xmax - xmin
        y_span = ymax - ymin
        pad_x = 0.08 * (x_span + 1e-9)
        pad_y = 0.08 * (y_span + 1e-9)
        xmin, xmax, ymin, ymax = xmin - pad_x, xmax + pad_x, ymin - pad_y, ymax + pad_y
    else:
        xmin, xmax, ymin, ymax = bounds_xy

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    def update(frame_idx: int):
        pts = traj_vis[frame_idx]
        scat.set_offsets(pts[:, :2])
        return (scat,)

    anim = FuncAnimation(fig, update, frames=steps_vis, interval=1000 / fps, blit=False)

    # Save GIF (optional)
    if save_gif:
        gif_path = out_path.with_suffix(".gif")
        writer_gif = PillowWriter(fps=fps)
        anim.save(str(gif_path), writer=writer_gif, dpi=140)
        print(f"[Visualize] Saved GIF: {gif_path}")

    # Save MP4 if requested and FFmpeg is available
    if not gif_only:
        mp4_path = out_path.with_suffix(".mp4")
        if HAS_FFMPEG:
            try:
                writer_mp4 = FFMpegWriter(fps=fps)
                anim.save(str(mp4_path), writer=writer_mp4, dpi=140)
                print(f"[Visualize] Saved MP4: {mp4_path}")
            except Exception as e:
                print(f"[Visualize] Warning: Failed to save MP4 ({e}), GIF saved instead")
        else:
            print(f"[Visualize] Warning: FFmpeg not available, skipping MP4")

    plt.close(fig)


def animate_3d_topdown(
    traj: np.ndarray,  # (steps, N, 3)
    out_path: Path,
    bounds_xy: tuple[float, float, float, float] | None = None,
    fps: int = 30,
    title: str = "Drone Show (3D Top-down)",
    point_size: int = 12,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    steps, N, _ = traj.shape
    stride = max(1, int(round((steps / (fps * 12)))))  # aim ~12s output if simulation is long
    traj_vis = traj[::stride]
    steps_vis = traj_vis.shape[0]

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title(title)

    x = traj_vis[0, :, 0]
    y = traj_vis[0, :, 1]
    z = traj_vis[0, :, 2]
    scat = ax.scatter(x, y, z, s=point_size)

    if bounds_xy is None:
        xy_final = traj_vis[-1, :, :2]
        xmin, xmax, ymin, ymax = _bounds_from_points_xy(xy_final)
    else:
        xmin, xmax, ymin, ymax = bounds_xy

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_zlim(-0.2, 0.2)

    # true top-down view
    ax.view_init(elev=90, azim=-90)

    def update(frame_idx: int):
        pts = traj_vis[frame_idx]
        scat._offsets3d = (pts[:, 0], pts[:, 1], pts[:, 2])
        return (scat,)

    anim = FuncAnimation(fig, update, frames=steps_vis, interval=1000 / fps, blit=False)

    if out_path.suffix.lower() == ".mp4":
        try:
            anim.save(str(out_path), fps=fps, dpi=140)
        except Exception:
            gif_path = out_path.with_suffix(".gif")
            anim.save(str(gif_path), fps=fps, dpi=140, writer="pillow")
    else:
        anim.save(str(out_path), fps=fps, dpi=140, writer="pillow")

    plt.close(fig)


def animate_3d_rotating(
    traj: np.ndarray,  # (steps, N, 3)
    out_path: Path,
    fps: int = 30,
    title: str = "Drone Show (Rotating 3D)",
    point_size: int = 16,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    steps, N, _ = traj.shape
    stride = max(1, int(round((steps / (fps * 12)))))  # aim ~12s output if simulation is long
    traj_vis = traj[::stride]
    steps_vis = traj_vis.shape[0]

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title(title)

    x = traj_vis[0, :, 0]
    y = traj_vis[0, :, 1]
    z = traj_vis[0, :, 2]
    scat = ax.scatter(x, y, z, s=point_size)

    pad = 1.0
    xmin, xmax = np.min(traj_vis[..., 0]), np.max(traj_vis[..., 0])
    ymin, ymax = np.min(traj_vis[..., 1]), np.max(traj_vis[..., 1])
    zmin, zmax = np.min(traj_vis[..., 2]), np.max(traj_vis[..., 2])
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_zlim(zmin - pad, zmax + pad)

    def update(frame_idx: int):
        pts = traj_vis[frame_idx]
        scat._offsets3d = (pts[:, 0], pts[:, 1], pts[:, 2])
        ax.view_init(elev=20, azim=45 + 0.8 * frame_idx)
        return (scat,)

    anim = FuncAnimation(fig, update, frames=steps_vis, interval=1000 / fps, blit=False)

    if out_path.suffix.lower() == ".mp4":
        try:
            anim.save(str(out_path), fps=fps, dpi=140)
        except Exception:
            gif_path = out_path.with_suffix(".gif")
            anim.save(str(gif_path), fps=fps, dpi=140, writer="pillow")
    else:
        anim.save(str(out_path), fps=fps, dpi=140, writer="pillow")

    plt.close(fig)


