"""
Configuration settings for the drone simulation.
"""


from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any
import json
from pathlib import Path


@dataclass
class SimulationParams:
    # time
    dt: float = 0.02
    T: float = 8.0  # seconds
    # dynamics
    mass: float = 1.0
    kp: float = 6.0
    kd: float = 3.0
    kv: float = 0.0  # velocity tracking gain (used in task3)
    v_max: float = 2.5
    # repulsion
    k_rep: float = 0.12
    R_safe: float = 0.35
    eps: float = 1e-6
    repulsion_cap: float = 8.0  # cap per-pair repulsion magnitude for numerical stability
    # world scaling
    world_width: float = 8.0
    world_height: float = 3.0
    # altitude separation for transitions
    use_altitude_layers: bool = True
    layers: int = 4
    z_amplitude: float = 1.2

    seed: int = 7

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")

    @staticmethod
    def load(path: Path) -> "SimulationParams":
        data: Dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return SimulationParams(**data)
