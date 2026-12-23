import json
from pathlib import Path

import numpy as np

from evaluation.metrics import wilson
from getup.success import first_success_step, load_task, standing_mask

ROOT = Path(__file__).resolve().parents[1]
CRIT = load_task()["standing"]


def test_first_success_step_needs_a_full_window():
    s = np.zeros((10, 4), dtype=bool)
    s[2:5, 0] = True          # 3 steps: enough for hold 3
    s[2:4, 1] = True          # 2 steps: not enough
    s[8:10, 2] = True         # runs to the end, but only 2 steps
    s[:, 3] = True
    assert first_success_step(s, 3).tolist() == [2, -1, -1, 0]


def test_first_success_step_picks_the_first_window():
    s = np.zeros((12, 1), dtype=bool)
    s[1:3, 0] = True
    s[5:9, 0] = True
    assert first_success_step(s, 3).tolist() == [5]


def test_standing_reference_is_standing():
    ref = json.loads((ROOT / "results" / "env" / "standing_reference.json").read_text())
    g_z = -np.cos(np.deg2rad(ref["tilt_deg_max"]))
    assert standing_mask(np.array(ref["base_height_min"]), np.array(g_z), np.array(ref["feet_force_min_N"]),
                         np.array(0.0), np.array(0.0), CRIT)


def test_no_fallen_pose_is_standing():
    for name in ("train", "test", "p2"):
        d = np.load(ROOT / "configs" / f"fallen_poses_{name}.npz")
        n = len(d["height"])
        # even granting perfect foot contact and zero speed, no fallen pose meets the criterion
        ok = standing_mask(d["height"], d["g_b"][:, 2], np.full(n, 100.0), np.zeros(n), np.zeros(n), CRIT)
        assert not ok.any(), name


def test_test_set_is_held_out_and_balanced():
    tr = np.load(ROOT / "configs" / "fallen_poses_train.npz")
    te = np.load(ROOT / "configs" / "fallen_poses_test.npz")
    key = lambda d: {tuple(np.round(np.r_[q, j], 5)) for q, j in zip(d["quat"], d["joint_pos"])}  # noqa: E731
    assert not key(tr) & key(te)
    cats, counts = np.unique(te["category"], return_counts=True)
    assert dict(zip(cats.tolist(), counts.tolist())) == {"back": 200, "belly": 200}


def test_wilson():
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi and abs((lo + hi) / 2 - 0.5) < 1e-9


def test_action_delay():
    from evaluation.perturbations import ActionDelay
    d = ActionDelay(2)
    out = [d(np.array([float(k)])) for k in range(1, 6)]
    assert [float(o[0]) for o in out] == [0.0, 0.0, 1.0, 2.0, 3.0]
    assert float(ActionDelay(0)(np.array([7.0]))[0]) == 7.0
