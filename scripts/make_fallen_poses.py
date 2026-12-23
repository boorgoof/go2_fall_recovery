"""P3.1: standing reference and fallen-pose datasets.  Run BEFORE any getup training.

    ./run.sh scripts/make_fallen_poses.py stand                 # -> results/env/standing_reference.json
    ./run.sh scripts/make_fallen_poses.py synthetic             # -> configs/fallen_poses_{train,test}.npz
    ./run.sh scripts/make_fallen_poses.py settle --raw configs/p2_falls_raw_*.npz --out configs/fallen_poses_p2.npz

stand      Go2 in its default standing pose, nominal joint gains, zero actions, 3 s on flat ground:
           base height, tilt and foot contact of a robot that IS standing.  The success criterion of
           configs/task.yaml is derived from these numbers.
synthetic  Robots dropped 0.15-0.45 m above the standing height with an orientation drawn uniformly
           on SO(3), a random spin and random joint offsets (+-0.8 rad, clipped to the soft limits),
           then limp (joint stiffness 1) for 2.5 s.  Only settled robots are kept (base speed
           < 0.05 m/s, base angular speed < 0.2 rad/s, every joint < 0.5 rad/s).  Split into a test
           set (TEST_PER_CATEGORY per category that has at least twice that many poses, never used
           in training) and a training set.
settle     The same limp settling applied to externally captured poses (orientation + joints, e.g.
           the real falls of Project 2 captured on rough terrain): they are re-settled on flat ground.

Category of a pose, from gravity in the base frame g_b (z component; -1 = upright):
  belly  g_z < -0.5   (on the belly or crouched, feet roughly below)
  side   |g_z| <= 0.5
  back   g_z > 0.5    (upside down)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import warp as wp

wp.config.enable_backward = False

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

import getup  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261118
TEST_PER_CATEGORY = 200
CATEGORIES = ("belly", "side", "back")


def category(g_z):
    import numpy as np
    return np.where(g_z < -0.5, "belly", np.where(g_z > 0.5, "back", "side"))


def make_env(task: str, num_envs: int, args):
    from isaaclab_tasks.utils import resolve_task_config
    cfg, _ = resolve_task_config(task, None, overrides=[])
    cfg.scene.num_envs = num_envs
    cfg.seed = SEED
    return cfg


def write_state(env, pos_z, quat, joint_pos, ang_vel=None):
    import torch
    rob = env.scene["robot"]
    n = env.num_envs
    pos = env.scene.env_origins.clone()
    pos[:, 2] += pos_z
    rob.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=1))
    vel = torch.zeros(n, 6, device=env.device)
    if ang_vel is not None:
        vel[:, 3:] = ang_vel
    rob.write_root_velocity_to_sim_index(root_velocity=vel)
    rob.write_joint_position_to_sim_index(position=joint_pos)
    rob.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_pos))


def run_still(env, seconds: float) -> dict:
    """Zero actions for `seconds`; returns the final state and settling flags."""
    import torch
    rob = env.scene["robot"]
    act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    with torch.inference_mode():
        for _ in range(int(round(seconds / env.step_dt))):
            env.step(act)
        d = rob.data
        settled = ((d.root_lin_vel_w.torch.norm(dim=1) < 0.05) & (d.root_ang_vel_w.torch.norm(dim=1) < 0.2)
                   & (d.joint_vel.torch.abs().max(dim=1).values < 0.5))
        return dict(settled=settled.cpu().numpy(),
                    height=(d.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]).cpu().numpy(),
                    quat=d.root_quat_w.torch.cpu().numpy(), joint_pos=d.joint_pos.torch.cpu().numpy(),
                    g_b=d.projected_gravity_b.torch.cpu().numpy())


def cmd_stand(args):
    import numpy as np
    cfg = make_env("Getup-Go2-Stand", 1024, args)
    with launch_simulation(cfg, args):
        import gymnasium as gym
        import torch
        env = gym.make("Getup-Go2-Stand", cfg=cfg).unwrapped
        env.reset()
        rob = env.scene["robot"]
        h0 = float(rob.data.default_root_pose.torch[0, 2])
        quat = torch.zeros(env.num_envs, 4, device=env.device)
        quat[:, 3] = 1.0
        write_state(env, h0, quat, rob.data.default_joint_pos.torch.clone())
        s = run_still(env, 3.0)
        sens = env.scene["contact_forces"]
        feet = [i for i, b in enumerate(sens.body_names) if b.endswith("_foot")]
        f = sens.data.net_forces_w.torch[:, feet].norm(dim=-1)
        tilt = np.degrees(np.arccos(np.clip(-s["g_b"][:, 2], -1, 1)))
        out = dict(envs=env.num_envs, authored_root_height=h0,
                   base_height_mean=float(s["height"].mean()), base_height_min=float(s["height"].min()),
                   base_height_max=float(s["height"].max()), tilt_deg_max=float(tilt.max()),
                   settled_share=float(s["settled"].mean()),
                   feet_force_min_N=float(f.min()), feet_in_contact_all_share=float((f > 1.0).all(dim=1).float().mean()),
                   default_joint_pos=rob.data.default_joint_pos.torch[0].cpu().tolist(), joint_names=rob.joint_names)
        print(json.dumps(out, indent=1))
        (ROOT / "results" / "env" / "standing_reference.json").write_text(json.dumps(out, indent=1) + "\n")
        env.close()


def settle(env, quat, joint_pos, ang_vel, drop_height):
    write_state(env, drop_height, quat, joint_pos, ang_vel)
    return run_still(env, 2.5)


def cmd_synthetic(args):
    import numpy as np
    cfg = make_env("Getup-Go2-Settle", args.num_envs, args)
    with launch_simulation(cfg, args):
        import gymnasium as gym
        import torch
        from isaaclab.utils.math import random_orientation
        env = gym.make("Getup-Go2-Settle", cfg=cfg).unwrapped
        env.reset()
        rob = env.scene["robot"]
        g = torch.Generator(device=env.device).manual_seed(SEED)
        h0 = float(rob.data.default_root_pose.torch[0, 2])
        lo, hi = rob.data.soft_joint_pos_limits.torch[..., 0], rob.data.soft_joint_pos_limits.torch[..., 1]
        rows = []
        for b in range(args.batches):
            torch.manual_seed(SEED + b)
            n = env.num_envs
            quat = random_orientation(n, env.device)
            jp = rob.data.default_joint_pos.torch + (torch.rand(n, 12, device=env.device, generator=g) * 1.6 - 0.8)
            jp = torch.max(torch.min(jp, hi), lo)
            spin = torch.rand(n, 3, device=env.device, generator=g) * 4 - 2
            drop = h0 + 0.15 + 0.3 * torch.rand(n, device=env.device, generator=g)
            s = settle(env, quat, jp, spin, drop.unsqueeze(1).squeeze(1))
            keep = s["settled"]
            print(f"batch {b}: settled {keep.mean():.3f}", flush=True)
            rows.append({k: s[k][keep] for k in ("height", "quat", "joint_pos", "g_b")})
        env.close()
    d = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    d["category"] = category(d["g_b"][:, 2])
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(d["height"]))
    # a category enters the test set only if it has at least 2 x TEST_PER_CATEGORY poses: a limp
    # Go2 almost never rests on its side (2 of 12 101 in the first generation), so "side" poses
    # stay in the training set and the side category is tested on the captured real falls only.
    test = np.concatenate([idx[d["category"][idx] == c][:TEST_PER_CATEGORY] for c in CATEGORIES
                           if (d["category"] == c).sum() >= 2 * TEST_PER_CATEGORY])
    train = np.setdiff1d(idx, test)
    for name, ids in (("test", np.sort(test)), ("train", train)):
        np.savez_compressed(ROOT / "configs" / f"fallen_poses_{name}.npz", **{k: v[ids] for k, v in d.items()},
                            source=np.array("synthetic"), seed=np.array(SEED))
    counts = {c: int((d["category"] == c).sum()) for c in CATEGORIES}
    print(json.dumps(dict(kept=len(idx), per_category=counts, test=len(test), train=len(train))))


def cmd_settle(args):
    import numpy as np
    parts = [np.load(f) for f in args.raw]
    raw = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    n = len(raw["quat"])
    cfg = make_env("Getup-Go2-Settle", n, args)
    with launch_simulation(cfg, args):
        import gymnasium as gym
        import torch
        env = gym.make("Getup-Go2-Settle", cfg=cfg).unwrapped
        env.reset()
        rob = env.scene["robot"]
        h0 = float(rob.data.default_root_pose.torch[0, 2])
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=env.device)  # noqa: E731
        s = settle(env, t(raw["quat"]), t(raw["joint_pos"]), None, torch.full((n,), h0 + 0.05, device=env.device))
        env.close()
    keep = s["settled"]
    out = {k: s[k][keep] for k in ("height", "quat", "joint_pos", "g_b")}
    out["category"] = category(out["g_b"][:, 2])
    for k in raw:
        if k not in ("quat", "joint_pos") and len(raw[k]) == n:
            out[k] = raw[k][keep]
    np.savez_compressed(args.out, **out, source=np.array(" ".join(Path(f).name for f in args.raw)))
    print(json.dumps(dict(raw=n, settled=int(keep.sum()),
                          per_category={c: int((out["category"] == c).sum()) for c in CATEGORIES})))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stand", "synthetic", "settle"])
    ap.add_argument("--num_envs", type=int, default=4096)
    ap.add_argument("--batches", type=int, default=3)
    ap.add_argument("--raw", nargs="+")
    ap.add_argument("--out")
    add_launcher_args(ap)
    a = ap.parse_args()
    {"stand": cmd_stand, "synthetic": cmd_synthetic, "settle": cmd_settle}[a.cmd](a)
