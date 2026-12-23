"""Success criterion of configs/task.yaml, as pure functions (used by the task and the evaluator)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_task() -> dict:
    return yaml.safe_load((ROOT / "configs" / "task.yaml").read_text())


def standing_mask(height, g_z, feet_force_min, base_speed, base_ang_speed, crit: dict):
    """Elementwise: is the robot standing?  Works on numpy arrays or torch tensors.

    g_z is the z component of gravity in the base frame (-1 = perfectly upright)."""
    cos_tilt = float(np.cos(np.deg2rad(crit["tilt_max_deg"])))
    return ((height >= crit["base_height_min_m"]) & (g_z <= -cos_tilt) & (feet_force_min >= crit["feet_force_min_N"])
            & (base_speed <= crit["base_speed_max_m_s"]) & (base_ang_speed <= crit["base_ang_speed_max_rad_s"]))


def first_success_step(standing: np.ndarray, hold_steps: int) -> np.ndarray:
    """standing: (T, N) bool.  Returns, per episode, the first step that starts a run of
    `hold_steps` consecutive standing steps fully inside the episode, or -1."""
    T, N = standing.shape
    out = np.full(N, -1, dtype=np.int64)
    if hold_steps > T:
        return out
    s = standing.astype(np.int64)
    c = np.concatenate([np.zeros((1, N), dtype=np.int64), np.cumsum(s, axis=0)])
    window = c[hold_steps:] - c[:-hold_steps]          # (T - hold + 1, N): standing steps in [t, t+hold)
    full = window == hold_steps
    has = full.any(axis=0)
    out[has] = full.argmax(axis=0)[has]
    return out
