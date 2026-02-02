"""
Utility functions for the drone simulation.
"""
from __future__ import annotations
import numpy as np
from pathlib import Path
from typing import Tuple, Optional


def set_seed(seed: int) -> None:
    np.random.seed(seed)


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def normalize_points_to_world(points_xy: np.ndarray, world_width: float, world_height: float) -> np.ndarray:
    """
    points_xy: (N,2) pixel-space or arbitrary-space points.
    Returns (N,2) world-space points roughly centered at (0,0) with given width/height.
    """
    pts = points_xy.astype(np.float64)
    min_xy = pts.min(axis=0)
    max_xy = pts.max(axis=0)
    span = np.maximum(max_xy - min_xy, 1e-9)
    pts01 = (pts - min_xy) / span  # [0,1]
    pts_centered = pts01 - 0.5
    pts_world = np.zeros_like(pts_centered)
    pts_world[:, 0] = pts_centered[:, 0] * world_width
    pts_world[:, 1] = -pts_centered[:, 1] * world_height  # invert y for nicer display
    return pts_world


def make_initial_positions_cube(N: int, cube_size: float = 6.0, z_size: float = 2.0, seed: int = 0) -> np.ndarray:
    """
    Generate N points in a cube (uniform).
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(-cube_size / 2, cube_size / 2, size=N)
    y = rng.uniform(-cube_size / 2, cube_size / 2, size=N)
    z = rng.uniform(-z_size / 2, z_size / 2, size=N)
    return np.stack([x, y, z], axis=1)


def load_initial_positions_csv(path: Path) -> np.ndarray:
    """
    CSV format: x,y,z (one drone per line). If only 2 columns provided, z=0 is assumed.
    """
    arr = np.loadtxt(str(path), delimiter=",")
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] == 2:
        arr = np.hstack([arr, np.zeros((arr.shape[0], 1))])
    if arr.shape[1] != 3:
        raise ValueError("initial positions CSV must have 2 or 3 columns")
    return arr.astype(np.float64)


def save_npz_trajectories(path: Path, traj: np.ndarray, meta: dict) -> None:
    """
    traj: (steps, N, 3)
    meta: JSON-serializable dict
    """
    ensure_dir(path.parent)
    np.savez_compressed(str(path), traj=traj, meta=np.array([meta], dtype=object))


def load_npz_trajectories(path: Path) -> Tuple[np.ndarray, dict]:
    data = np.load(str(path), allow_pickle=True)
    traj = data["traj"]
    # when saved, we stored meta as np.array([meta_dict], dtype=object)
    meta_arr = data["meta"]
    meta_obj = meta_arr[0]
    # with numpy>=2, this will already be a Python dict
    if isinstance(meta_obj, dict):
        meta = meta_obj
    else:
        # older numpy may return 0-d object array, so call item()
        meta = meta_obj.item()
    return traj, meta


def smoothstep(t: np.ndarray) -> np.ndarray:
    # cubic easing: 3t^2 - 2t^3
    return 3 * t**2 - 2 * t**3


def clamp_norm(v: np.ndarray, max_norm: float, eps: float = 1e-12) -> np.ndarray:
    """
    v: (..., d)
    """
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    scale = np.minimum(1.0, max_norm / (n + eps))
    return v * scale


