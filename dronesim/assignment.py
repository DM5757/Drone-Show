"""
Entry points for assignment tasks.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def hungarian_assignment(src: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    """
    Returns permutation pi where drone i -> target pi[i]
    src: (N, d)
    tgt: (N, d)
    """
    if src.shape[0] != tgt.shape[0]:
        raise ValueError("src and tgt must have same N for assignment")
    # cost matrix: squared distances
    # for large N, this is O(N^2) memory; keep N moderate (e.g. <= 1200)
    diff = src[:, None, :] - tgt[None, :, :]
    cost = np.sum(diff * diff, axis=2)
    row_ind, col_ind = linear_sum_assignment(cost)
    pi = np.empty_like(col_ind)
    pi[row_ind] = col_ind
    return pi


def assign_targets_hungarian(x0_xy: np.ndarray, targets_xy: np.ndarray) -> np.ndarray:
    """
    Determine a fixed one-to-one assignment from initial positions to target points
    using the Hungarian algorithm (scipy.optimize.linear_sum_assignment).

    Args:
        x0_xy: (N, 2) initial drone positions in the x-y plane.
        targets_xy: (N, 2) candidate target positions in the x-y plane.

    Returns:
        perm: integer array of shape (N,) such that target_for_drone_i = targets_xy[perm[i]].
        The result is deterministic for the same inputs.
    """
    if x0_xy.shape[0] != targets_xy.shape[0]:
        raise ValueError("x0_xy and targets_xy must have the same number of points for assignment")
    C = cdist(x0_xy, targets_xy, metric="sqeuclidean")
    row_ind, col_ind = linear_sum_assignment(C)
    perm = np.empty_like(col_ind)
    perm[row_ind] = col_ind
    return perm


def hungarian_assign(xy0: np.ndarray, targets_xy: np.ndarray) -> np.ndarray:
    """
    Convenience wrapper matching the Task1 API:
    xy0: (N,2), targets_xy: (N,2) -> perm with one-to-one assignment.
    """
    return assign_targets_hungarian(xy0, targets_xy)


