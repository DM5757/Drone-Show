"""
Drone dynamics and motion models.
"""

from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from typing import Callable, Tuple, Optional

from .utils import clamp_norm
from .config import SimulationParams


def compute_repulsion(positions: np.ndarray, params: SimulationParams) -> np.ndarray:
    """
    positions: (N,3)
    Returns repulsion force sum for each i: (N,3)
    Uses KD-tree to find neighbors within R_safe.
    """
    N = positions.shape[0]
    out = np.zeros_like(positions)

    tree = cKDTree(positions)
    pairs = tree.query_pairs(r=params.R_safe, output_type="set")

    if not pairs:
        return out

    for (i, j) in pairs:
        rij = positions[i] - positions[j]
        dist = float(np.linalg.norm(rij))
        if dist < params.eps:
            # extremely rare; jitter direction
            rij = np.random.uniform(-1, 1, size=3)
            dist = float(np.linalg.norm(rij)) + params.eps

        # repulsion ~ k * (r / ||r||^3)
        mag = params.k_rep / (dist**3 + params.eps)
        fij = mag * rij

        # cap magnitude for stability
        fn = np.linalg.norm(fij)
        if fn > params.repulsion_cap:
            fij = fij * (params.repulsion_cap / (fn + params.eps))

        out[i] += fij
        out[j] -= fij

    return out


def make_ivp_rhs(
    params: SimulationParams,
    target_fn: Callable[[float], Tuple[np.ndarray, Optional[np.ndarray]]],
) -> Callable[[float, np.ndarray], np.ndarray]:
    """
    target_fn(t) -> (T: (N,3), Vt: (N,3) or None)
    State y = [x_flat, v_flat] where x_flat is (N*3,), v_flat is (N*3,)
    """

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        N = y.shape[0] // 6
        x = y[: 3 * N].reshape(N, 3)
        v = y[3 * N :].reshape(N, 3)

        T, Vt = target_fn(t)

        # forces
        f_attr = params.kp * (T - x)
        f_rep = compute_repulsion(x, params)
        f_damp = -params.kd * v

        f_vel = 0.0
        if Vt is not None and params.kv != 0.0:
            f_vel = params.kv * (Vt - v)

        a = (f_attr + f_rep + f_damp + f_vel) / params.mass

        dx = clamp_norm(v, params.v_max)
        dv = a

        return np.concatenate([dx.reshape(-1), dv.reshape(-1)])

    return rhs


def min_pairwise_distance(positions: np.ndarray) -> float:
    """
    positions: (N,3)
    Returns minimum distance between any two points (approx exact via KD-tree nearest neighbor).
    """
    tree = cKDTree(positions)
    # query k=2 to get nearest neighbor distance excluding itself
    dists, _ = tree.query(positions, k=2)
    # dists[:,0]=0, dists[:,1]=nearest
    return float(np.min(dists[:, 1]))

