"""Independent getup evaluator (not used by training).

    ./run.sh evaluation/evaluate.py --dataset test --condition nominal               # every run of results/runs.yaml
    ./run.sh evaluation/evaluate.py --dataset test --checkpoint logs/.../model_399.pt --variant priv --label pilot_v0

One environment = one test pose = one episode of configs/task.yaml:episode_s.  The evaluator writes
the pose itself (no random yaw, no random offset), so every policy starts from the same states.
Test environment: Getup-Go2-Eval (nominal mass and centre of mass, observation noise as in training).

Per episode (results/eval.csv):
  success            standing (configs/task.yaml) at every step of a hold_s window inside the episode
  time_to_stand_s    start of the first such window
  invalid            simulation left physical ranges (thrown / NaN): counted as failure
  peak_torque_frac   max over steps and joints of |applied torque| / effort limit
  peak_speed_ratio   max over steps and joints of |joint speed| / motor speed limit
  peak_trunk_force_N max contact force on base or head
  energy_J           sum over control steps of sum_j |tau_j * qd_j| * dt (sampled at 50 Hz)
Peaks are sampled once per control step (50 Hz), not at every physics step (200 Hz).
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import warp as wp

wp.config.enable_backward = False

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import getup  # noqa: E402,F401
from getup.success import first_success_step, load_task  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TASK = "Getup-Go2-Eval"
DATASETS = {"test": "configs/fallen_poses_test.npz", "p2": "configs/fallen_poses_p2.npz",
            "train": "configs/fallen_poses_train.npz"}


def version() -> str:
    def git(*a, cwd=ROOT):
        return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True).stdout.strip()
    il = Path.home() / "isaaclab_ws" / "IsaacLab"
    dirty = "+dirty" if git("status", "--porcelain", "--", "getup", "evaluation", "configs") else ""
    return f"{git('rev-parse', '--short', 'HEAD')}{dirty}/isaaclab-{git('describe', '--tags', cwd=il)}"


def load_conditions() -> dict:
    p = ROOT / "configs" / "benchmark.yaml"
    conds = {"nominal": dict(name="nominal", factor="nominal", level=0, overrides={})}
    if p.exists():
        b = yaml.safe_load(p.read_text())
        conds |= {c["name"]: c for c in b["conditions"] + b.get("stress_conditions", [])}
    return conds


def run_episodes(env, wrapped, policy, poses: dict, task: dict, delay: int = 0) -> dict:
    import torch
    from isaaclab.managers import SceneEntityCfg

    from evaluation.perturbations import ActionDelay
    from getup import mdp

    rob = env.scene["robot"]
    sens = env.scene["contact_forces"]
    feet = SceneEntityCfg("contact_forces", body_names=".*_foot")
    feet.resolve(env.scene)
    trunk = SceneEntityCfg("contact_forces", body_names=["base", "Head_upper", "Head_lower"])
    trunk.resolve(env.scene)
    N, dev = env.num_envs, env.device
    T = int(round(task["episode_s"] / env.step_dt))
    hold = int(round(task["hold_s"] / env.step_dt))

    env.reset()
    t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
    pos = env.scene.env_origins.clone()
    pos[:, 2] += t(poses["height"]) + 0.005
    rob.write_root_pose_to_sim_index(root_pose=torch.cat([pos, t(poses["quat"])], dim=1))
    rob.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev))
    rob.write_joint_position_to_sim_index(position=t(poses["joint_pos"]))
    rob.write_joint_velocity_to_sim_index(velocity=torch.zeros(N, 12, device=dev))
    env.action_manager.reset()
    env.obs_buf = env.observation_manager.compute()
    obs = wrapped.get_observations()
    policy.reset(torch.ones(N, dtype=torch.long, device=dev))

    standing = torch.zeros(T, N, dtype=torch.bool, device=dev)
    invalid = torch.zeros(N, dtype=torch.bool, device=dev)
    peak_tau = torch.zeros(N, device=dev)
    peak_qd = torch.zeros(N, device=dev)
    peak_trunk = torch.zeros(N, device=dev)
    energy = torch.zeros(N, device=dev)
    eff_lim, vel_lim = rob.data.joint_effort_limits.torch, rob.data.joint_vel_limits.torch
    delayed = ActionDelay(delay)
    with torch.inference_mode():
        for k in range(T):
            obs, _, dones, _ = wrapped.step(delayed(policy(obs)))
            invalid |= dones.bool() | mdp.thrown(env, task["invalid_base_height_m"])
            standing[k] = mdp.is_standing(env, feet) & ~invalid
            tau = rob.actuators.applied_effort.torch
            qd = rob.data.joint_vel.torch
            peak_tau = torch.maximum(peak_tau, (tau.abs() / eff_lim).max(dim=1).values)
            peak_qd = torch.maximum(peak_qd, (qd.abs() / vel_lim).max(dim=1).values)
            f = sens.data.net_forces_w.torch[:, trunk.body_ids].norm(dim=-1).max(dim=1).values
            peak_trunk = torch.maximum(peak_trunk, f)
            energy += (tau * qd).abs().sum(dim=1) * env.step_dt
        final_h = mdp.base_height_w(env)
    first = first_success_step(standing.cpu().numpy(), hold)
    inv = invalid.cpu().numpy()
    success = (first >= 0) & ~inv
    return dict(success=success.astype(int), time_to_stand_s=np.where(success, first * env.step_dt, np.nan),
                invalid=inv.astype(int), peak_torque_frac=peak_tau.cpu().numpy(),
                peak_speed_ratio=peak_qd.cpu().numpy(), peak_trunk_force_N=peak_trunk.cpu().numpy(),
                energy_J=energy.cpu().numpy(), final_height=final_h.cpu().numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DATASETS), default="test")
    ap.add_argument("--condition", default="nominal")
    ap.add_argument("--runs", default=str(ROOT / "results" / "runs.yaml"))
    ap.add_argument("--policies", nargs="*")
    ap.add_argument("--checkpoint", help="evaluate one checkpoint instead of results/runs.yaml")
    ap.add_argument("--variant", choices=["priv", "sym"], default="priv")
    ap.add_argument("--label", default="pilot")
    ap.add_argument("--max_poses", type=int)
    ap.add_argument("--out", default=str(ROOT / "results" / "eval.csv"))
    ap.add_argument("--repeat", type=int, default=0)
    add_launcher_args(ap)
    args = ap.parse_args()

    task = load_task()
    cond = load_conditions()[args.condition]
    ov = cond["overrides"]
    poses = dict(np.load(ROOT / DATASETS[args.dataset]))
    n = len(poses["height"]) if args.max_poses is None else min(args.max_poses, len(poses["height"]))
    poses = {k: v[:n] for k, v in poses.items() if np.ndim(v) and len(v) >= n}
    if args.checkpoint:
        runs = [dict(policy=args.label, variant=args.variant, seed=-1, checkpoint=args.checkpoint)]
    else:
        runs = [r for r in yaml.safe_load(Path(args.runs).read_text())["runs"]
                if not args.policies or r["policy"] in args.policies]
    out = Path(args.out)
    if out.exists():           # resumable: skip (policy, seed) already evaluated here
        prev = pd.read_csv(out)
        prev = prev[(prev.condition == cond["name"]) & (prev.dataset == args.dataset) & (prev.repeat == args.repeat)]
        done = {(p, s) for (p, s), g in prev.groupby(["policy", "seed"]) if len(g) >= n}
        runs = [r for r in runs if (r["policy"], r["seed"]) not in done]
    if not runs:
        print(f"[eval] {cond['name']} {args.dataset}: nothing to do")
        return

    from isaaclab_tasks.utils import resolve_task_config
    env_cfg, _ = resolve_task_config(TASK, None, overrides=[])
    env_cfg.scene.num_envs = n
    env_cfg.seed = 20261119
    rows = []
    with launch_simulation(env_cfg, args):
        import gymnasium as gym
        from isaaclab_rl.rsl_rl import (RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner,
                                        handle_deprecated_rsl_rl_cfg)
        from isaaclab.utils.seed import configure_seed

        from evaluation import perturbations as P
        from getup.agent_cfg import GetupPrivPPORunnerCfg, GetupSymPPORunnerCfg

        configure_seed(20261119)
        genv = gym.make(TASK, cfg=env_cfg)
        env = genv.unwrapped
        if "base_mass_add" in ov:
            P.add_base_mass(env, float(ov["base_mass_add"]))
        if "friction" in ov:
            P.set_friction(env, float(ov["friction"]))
        if "torque_scale" in ov:
            P.scale_torque_limit(env, float(ov["torque_scale"]))
        wrapped = RslRlVecEnvWrapper(genv, clip_actions=GetupPrivPPORunnerCfg().clip_actions)
        ver = version()
        for r in runs:
            t0 = time.time()
            cfg = {"priv": GetupPrivPPORunnerCfg, "sym": GetupSymPPORunnerCfg}[r["variant"]]()
            runner = create_rsl_rl_runner(wrapped, handle_deprecated_rsl_rl_cfg(cfg, check_rsl_rl_version()))
            runner.load(str(ROOT / r["checkpoint"]))
            policy = runner.get_inference_policy(device=env.device)
            m = run_episodes(env, wrapped, policy, poses, task, delay=int(ov.get("action_delay_steps", 0)))
            df = pd.DataFrame(dict(policy=r["policy"], variant=r["variant"], seed=r["seed"],
                                   condition=cond["name"], factor=cond["factor"], level=cond["level"],
                                   dataset=args.dataset, pose_id=np.arange(n), category=poses["category"], **m,
                                   repeat=args.repeat, checkpoint=r["checkpoint"], version=ver))
            rows.append(df)
            by = df.groupby("category").success.mean().round(3).to_dict()
            print(f"[eval] {r['policy']:>10s} seed={r['seed']} {cond['name']:<14s} {args.dataset}: success "
                  f"{df.success.mean():.3f} {by} invalid {df.invalid.sum()} "
                  f"time {df.time_to_stand_s.median():.2f}s ({time.time() - t0:.0f}s)", flush=True)
        genv.close()
    df = pd.concat(rows)
    df.to_csv(out, mode="a", header=not out.exists(), index=False)


if __name__ == "__main__":
    main()
