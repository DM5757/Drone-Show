"""
Simple, guaranteed-convergent first-order dynamics for Task 1.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree

from .config import SimulationParams
from .tasks import make_task1_targets
from .utils import clamp_norm


def poisson_filter(candidates_xy: np.ndarray, N: int, r_min: float, seed: int) -> np.ndarray | None:
    """
    Greedy Poisson-style filtering: keep points that are at least r_min apart.
    
    Args:
        candidates_xy: (M, 2) candidate points.
        N: target number of points to keep.
        r_min: minimum spacing radius.
        seed: random seed for permutation order.
    
    Returns:
        Filtered points (N, 2) if successful, None otherwise.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(candidates_xy))
    kept = []
    r_min_sq = r_min * r_min
    for i in idx:
        p = candidates_xy[i]
        ok = True
        for q in kept:
            if np.sum((p - q) ** 2) < r_min_sq:
                ok = False
                break
        if ok:
            kept.append(p)
            if len(kept) == N:
                break
    if len(kept) == N:
        return np.array(kept, dtype=float)
    return None


def build_targets_from_image(
    path: Path,
    N: int,
    seed: int,
    border_trim_frac: float = 0.035,
    candidate_mult: float = 3.0,
) -> tuple[np.ndarray, float, float, int, float]:
    """
    Build 2D world-space targets from an image with enforced minimum spacing.
    Automatically scales coordinates if needed to fit N points.
    
    Returns:
        targets_xy: (N, 2)
        chosen_r_min: the minimum spacing radius that succeeded
        chosen_scale: the scale factor applied to candidates_xy
        candidate_points_count: number of candidate points before filtering
        border_trim_frac: fraction of width trimmed on left/right borders
    """
    params = SimulationParams()
    params.seed = seed
    
    # First, extract MORE candidates than N (use a larger N for extraction)
    # We'll filter these down with Poisson spacing
    extract_N = max(int(N * candidate_mult), 2000)  # extract many candidates
    try:
        targets_xyz_raw = make_task1_targets(params, name_image=path, N=extract_N)
    except Exception:
        # Fallback: try with original N if extraction fails
        targets_xyz_raw = make_task1_targets(params, name_image=path, N=N)
    
    candidates_xy = np.asarray(targets_xyz_raw[:, :2], dtype=float)
    candidate_points_count = int(candidates_xy.shape[0])

    # Optional border trim to remove vertical edge artifacts (e.g., | MACHITIDZE |)
    if candidate_points_count > 0 and border_trim_frac > 0.0:
        xmin, xmax = float(candidates_xy[:, 0].min()), float(candidates_xy[:, 0].max())
        width = xmax - xmin
        if width > 0.0:
            margin = border_trim_frac * width
            mask = (candidates_xy[:, 0] > xmin + margin) & (candidates_xy[:, 0] < xmax - margin)
            trimmed = candidates_xy[mask]
            if trimmed.shape[0] >= N:
                candidates_xy = trimmed
                candidate_points_count = int(candidates_xy.shape[0])
    
    # Try progressively larger scales until we can place N points
    chosen_r_min = None
    chosen_scale = None
    targets_xy = None
    scales = [1.0, 1.3, 1.6, 2.0, 2.5, 3.0]
    r_min_list = [0.14, 0.12, 0.10, 0.08, 0.06]
    
    for scale in scales:
        scaled_candidates = candidates_xy * scale
        for r in r_min_list:
            result = poisson_filter(scaled_candidates, N=N, r_min=r, seed=seed)
            if result is not None:
                targets_xy = result
                chosen_r_min = r
                chosen_scale = scale
                break
        if targets_xy is not None:
            break
    
    if targets_xy is None:
        max_scale = scales[-1]
        raise ValueError(
            f"Could not find {N} points with minimum spacing >= 0.06 "
            f"even after scaling up to {max_scale}x. "
            f"Try reducing N (current: {N}) or using a clearer/thicker image."
        )
    
    return targets_xy, chosen_r_min, chosen_scale, candidate_points_count, border_trim_frac


def hungarian_assign(xy0: np.ndarray, targets_xy: np.ndarray) -> np.ndarray:
    """
    Fixed one-to-one assignment from initial positions to target points
    using the Hungarian algorithm on squared Euclidean distances.

    Args:
        xy0: (N, 2) initial positions.
        targets_xy: (N, 2) target positions.
    """
    if xy0.shape[0] != targets_xy.shape[0]:
        raise ValueError("xy0 and targets_xy must have the same number of points")
    C = cdist(xy0, targets_xy, metric="sqeuclidean")
    row_ind, col_ind = linear_sum_assignment(C)
    perm = np.empty_like(col_ind)
    perm[row_ind] = col_ind
    return perm


def _repulsion_field(
    x: np.ndarray,
    k_rep: float,
    R_safe: float,
) -> np.ndarray:
    """
    Compute short-range barrier-like repulsion in 2D:
      For each pair i!=j with d < R_safe:
        v_rep_i += k_rep * (1/d - 1/R_safe) * (r / (d^3 + eps))
    using a KD-tree to find near neighbors efficiently.
    """
    N = x.shape[0]
    v_rep = np.zeros_like(x)
    if N <= 1:
        return v_rep

    tree = cKDTree(x)
    pairs = tree.query_pairs(r=R_safe, output_type="set")
    if not pairs:
        return v_rep

    eps = 1e-9
    for i, j in pairs:
        r = x[i] - x[j]
        d = float(np.linalg.norm(r))
        if d <= eps:
            continue
        factor = k_rep * (1.0 / d - 1.0 / R_safe) / (d**3 + eps)
        f = factor * r
        v_rep[i] += f
        v_rep[j] -= f

    return v_rep


def simulate_task1(
    x0: np.ndarray,                # (N,2)
    assigned_targets: np.ndarray,  # (N,2)
    T: float,
    dt: float,
    move_duration: float,
    k_att: float,
    v_max: float,
    k_rep: float,
    R_safe: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    First-order overdamped dynamics in 2D:
      target(t) = (1-u)*x0 + u*assigned_targets,  u = clip(t/move_duration, 0..1)
      v_att = k_att * (target - x)
      v_rep = barrier-like short-range repulsion
      v = v_att + v_rep
      ||v_i|| <= v_max
      x_{n+1} = x_n + dt * v

    Returns:
        traj_xy: (steps, N, 2)
        times: (steps,)
    """
    x0 = np.asarray(x0, dtype=float)
    assigned_targets = np.asarray(assigned_targets, dtype=float)
    N = x0.shape[0]

    steps = int(np.round(T / dt)) + 1
    times = np.linspace(0.0, T, steps)
    traj = np.zeros((steps, N, 2), dtype=float)
    traj[0] = x0

    move_T = max(0.0, float(move_duration))

    for k in range(1, steps):
        t = times[k]
        x = traj[k - 1]
        if move_T > 0.0:
            u = max(0.0, min(1.0, t / move_T))
        else:
            u = 1.0
        target = (1.0 - u) * x0 + u * assigned_targets

        v_att = k_att * (target - x)
        v_rep = _repulsion_field(x, k_rep=k_rep, R_safe=R_safe)
        v = v_att + v_rep
        v = clamp_norm(v, v_max)

        traj[k] = x + dt * v

    return traj, times



