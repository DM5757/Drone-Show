"""
Numerical integration methods for simulating drone dynamics.
"""
from __future__ import annotations
import numpy as np
from typing import Callable


def rk4_step(f: Callable[[float, np.ndarray], np.ndarray], t: float, y: np.ndarray, dt: float) -> np.ndarray:
    k1 = f(t, y)
    k2 = f(t + dt / 2, y + dt * k1 / 2)
    k3 = f(t + dt / 2, y + dt * k2 / 2)
    k4 = f(t + dt, y + dt * k3)
    return y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def integrate_rk4(
    f: Callable[[float, np.ndarray], np.ndarray],
    y0: np.ndarray,
    dt: float,
    T: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns times, states
    times: (steps,)
    states: (steps, len(y0))
    """
    steps = int(np.ceil(T / dt)) + 1
    times = np.linspace(0.0, T, steps)
    y = y0.copy()
    states = np.zeros((steps, y0.shape[0]), dtype=np.float64)
    states[0] = y
    for k in range(1, steps):
        t = times[k - 1]
        y = rk4_step(f, t, y, dt)
        states[k] = y
    return times, states


