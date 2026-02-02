"""
Task definitions for the drone simulation assignments.
"""

from __future__ import annotations
import numpy as np
from pathlib import Path
from typing import Callable, Tuple, Optional

from .config import SimulationParams
from .utils import smoothstep
from .assignment import hungarian_assignment
from .image_targets import extract_points_from_image, render_text_image
from .video_targets import extract_video_silhouette_targets


def make_task1_targets(
    params: SimulationParams,
    name_image: Path,
    N: int,
) -> np.ndarray:
    pts = extract_points_from_image(
        image_path=name_image,
        N=N,
        seed=params.seed,
        method="edges",
        invert=False,
        world_width=params.world_width,
        world_height=params.world_height,
    )
    # Ensure we return exactly N targets in a deterministic way
    pts = np.asarray(pts, dtype=float)
    if pts.shape[0] != N:
        rng = np.random.default_rng(params.seed)
        if pts.shape[0] > 0:
            if pts.shape[0] >= N:
                idx = rng.choice(pts.shape[0], size=N, replace=False)
            else:
                # sample with replacement if there are fewer mask points than N
                idx = rng.choice(pts.shape[0], size=N, replace=True)
            pts = pts[idx]
        else:
            # degenerate fallback: create zeros if image produced no points
            pts = np.zeros((N, 3), dtype=float)
    return pts


def make_task2_targets(
    params: SimulationParams,
    out_dir: Path,
    N: int,
    text: str = "Happy New Year!",
) -> np.ndarray:
    out_dir.mkdir(parents=True, exist_ok=True)
    text_img = out_dir / "happy_new_year.png"
    render_text_image(text=text, out_path=text_img)
    return extract_points_from_image(
        image_path=text_img,
        N=N,
        seed=params.seed + 1,
        method="edges",
        invert=False,
        world_width=params.world_width,
        world_height=params.world_height,
    )


def make_transition_target_fn(
    params: SimulationParams,
    start_pos: np.ndarray,      # (N,3)
    end_points: np.ndarray,     # (N,3)
    use_altitude_layers: bool,
    move_duration: Optional[float] = None,
) -> Tuple[Callable[[float], Tuple[np.ndarray, Optional[np.ndarray]]], np.ndarray]:
    """
    Returns:
      target_fn(t) -> (T(t), None)
      pi assignment used
    """
    pi = hungarian_assignment(start_pos, end_points)
    end = end_points[pi]

    # altitude layers (deterministic)
    if use_altitude_layers and params.use_altitude_layers:
        L = max(1, int(params.layers))
        layer_id = (np.arange(start_pos.shape[0]) % L).astype(int)
    else:
        layer_id = np.zeros(start_pos.shape[0], dtype=int)

    def target_fn(t: float):
        # t in [0, T]; allow targets to reach final shape earlier via move_duration
        Tmove = float(move_duration) if (move_duration is not None and move_duration > 0.0) else float(params.T)
        u = np.clip(t / Tmove, 0.0, 1.0)
        s = smoothstep(u)

        Tpos = (1 - s) * start_pos + s * end

        if use_altitude_layers and params.use_altitude_layers:
            # smooth altitude bump: up then down
            bump = 4 * s * (1 - s)  # 0->1->0
            z = (layer_id - (L - 1) / 2.0) * (params.z_amplitude / max(1, L - 1))
            Tpos[:, 2] += bump * z

        return Tpos, None

    return target_fn, pi


def make_task3_targets_from_video(
    params: SimulationParams,
    video_path: Path,
    N: int,
    max_frames: Optional[int] = None,
    progress_every: int = 0,
    extract_stride: int = 1,
    mode: str = "filled_centroid",
) -> Tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """
    Returns (targets_xyz, targets_vxyz, fps, mapping_scale, derived_world_height, chosen_r_min)
    """
    return extract_video_silhouette_targets(
        video_path=video_path,
        N=N,
        seed=params.seed + 2,
        world_width=params.world_width,
        world_height=params.world_height,
        max_frames=max_frames,
        progress_every=progress_every,
        extract_stride=extract_stride,
        mode=mode,
    )


def make_task3_target_fn_from_frames(
    params: SimulationParams,
    frames_xyz: np.ndarray,     # (F,N,3)
    frames_vxyz: np.ndarray,    # (F,N,3)
    fps: float,
    loop_video: bool = False,
) -> Callable[[float], Tuple[np.ndarray, Optional[np.ndarray]]]:
    """
    Build a target function that interpolates between video frames in time.

    When loop_video=True, the silhouette motion is treated as perfectly cyclic:
      - time is wrapped modulo the full video period
      - interpolation is done between frame i0 and (i0+1) % F

    When loop_video=False, time is clamped to the range covered by the frames,
    and interpolation uses the last two frames near the end.
    """
    F = frames_xyz.shape[0]
    dt_frame = 1.0 / fps
    period = F * dt_frame if F > 1 else dt_frame

    def target_fn(t: float):
        if F == 1:
            # Degenerate case: single frame, just hold it
            T = frames_xyz[0]
            V = frames_vxyz[0]
            return T, V

        if loop_video:
            # Cyclic interpolation: wrap time over full period
            t_mod = float(t % period)
            u = t_mod / dt_frame
            i0_f = np.floor(u)
            i0 = int(i0_f) % F
            i1 = (i0 + 1) % F
            alpha = float(u - i0_f)
        else:
            # Clamp to [0, (F-1)*dt_frame] and interpolate between last two frames at the end
            t_clamped = float(np.clip(t, 0.0, (F - 1) * dt_frame))
            u = t_clamped / dt_frame
            i0 = int(np.floor(u))
            i0 = min(i0, F - 2)  # ensure we have a valid i1=i0+1
            i1 = i0 + 1
            alpha = float((t_clamped - i0 * dt_frame) / dt_frame)
            alpha = float(np.clip(alpha, 0.0, 1.0))

        T = (1.0 - alpha) * frames_xyz[i0] + alpha * frames_xyz[i1]
        V = (1.0 - alpha) * frames_vxyz[i0] + alpha * frames_vxyz[i1]
        return T, V

    return target_fn

