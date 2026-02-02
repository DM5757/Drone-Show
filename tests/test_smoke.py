"""
Basic smoke test to ensure the dronesim package imports correctly.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np

from dronesim.config import SimulationParams
from dronesim.utils import make_initial_positions_cube
from dronesim.tasks import make_transition_target_fn
from dronesim.dynamics import make_ivp_rhs, min_pairwise_distance
from dronesim.integrators import integrate_rk4


def test_small_swarm_no_explosions():
    params = SimulationParams(dt=0.05, T=1.0, seed=1)
    N = 40
    x0 = make_initial_positions_cube(N, seed=params.seed)
    v0 = np.zeros_like(x0)

    # simple target: spread points on a circle in xy plane
    ang = np.linspace(0, 2*np.pi, N, endpoint=False)
    tgt = np.stack([2*np.cos(ang), 2*np.sin(ang), np.zeros(N)], axis=1)

    target_fn, _ = make_transition_target_fn(params, x0, tgt, use_altitude_layers=False)
    rhs = make_ivp_rhs(params, target_fn)
    y0 = np.concatenate([x0.reshape(-1), v0.reshape(-1)])
    _, states = integrate_rk4(rhs, y0, dt=params.dt, T=params.T)

    traj = states[:, :3*N].reshape(states.shape[0], N, 3)
    assert np.isfinite(traj).all()

    # not guaranteed but should be reasonably separated for this small test
    dmin = min_pairwise_distance(traj[-1])
    assert dmin > 0.02

