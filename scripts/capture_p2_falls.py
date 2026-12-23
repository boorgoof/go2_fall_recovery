"""P3.1: capture the real falls of Project 2's locomotion policies, as a second getup test set.

Runs INSIDE the Project 2 repository (it reuses its task, benchmark and evaluator code):

    ../isaac_project/run.sh $PWD/scripts/capture_p2_falls.py --condition friction_0.3

For every policy of isaac_project/results/runs.yaml, the benchmark episodes of the condition are
re-run exactly as in Project 2 (same terrain tiles, commands, push directions, perturbation).  When
an episode falls by TILT (base tilted > 60 deg), the robot's orientation and joint positions are
recorded 0.5 s later, if the episode has not been reset in between.  Falls by base contact cannot be
captured: the task resets the robot in the same step (31 of the 2176 falls of the benchmark).

Output: configs/p2_falls_raw_<condition>.npz (orientation, joints, and where the fall came from).
The poses are on rough terrain; scripts/make_fallen_poses.py settle re-settles them on flat ground.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import warp as wp

wp.config.enable_backward = False

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import quadruped_robustness  # noqa: E402,F401   (Project 2 package, on PYTHONPATH via its run.sh)
from evaluation.evaluate import ROOT as P2, TASK, assign_terrain, load_bench, set_commands  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "configs"
DELAY_STEPS = 25          # 0.5 s at 50 Hz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True)
    add_launcher_args(ap)
    args = ap.parse_args()
    bench = load_bench()
    cond = next(c for c in bench["conditions"] if c["name"] == args.condition)
    runs = yaml.safe_load((P2 / "results" / "runs.yaml").read_text())["runs"]
    n_envs = bench["episodes"]

    from isaaclab_tasks.utils import resolve_task_config
    env_cfg, agent_cfg = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=[])
    env_cfg.scene.num_envs = n_envs
    env_cfg.seed = bench["reset_seed"]
    rows = []
    with launch_simulation(env_cfg, args):
        import gymnasium as gym
        import torch
        from isaaclab.utils.seed import configure_seed
        from isaaclab_rl.rsl_rl import (RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner,
                                        handle_deprecated_rsl_rl_cfg)

        from evaluation import perturbations as P

        configure_seed(bench["reset_seed"])
        genv = gym.make(TASK, cfg=env_cfg)
        env = genv.unwrapped
        gen = env.cfg.scene.terrain.terrain_generator
        levels, types = assign_terrain(env, gen.num_rows, gen.num_cols)
        ov = cond["overrides"]
        if "base_mass_add" in ov:
            P.add_base_mass(env, float(ov["base_mass_add"]))
        if "friction" in ov:
            P.set_friction(env, float(ov["friction"]))
        cmds = np.load(P2 / "configs" / "eval_commands.npz")
        cmd = {k: torch.as_tensor(cmds[k][:n_envs], dtype=torch.float32, device=env.device)
               for k in ("vx", "vy", "heading")}
        ang = torch.as_tensor(cmds["push_angle"][:n_envs], dtype=torch.float32, device=env.device)
        push_dir = torch.stack([torch.cos(ang), torch.sin(ang)], dim=1)
        wrapped = RslRlVecEnvWrapper(genv, clip_actions=agent_cfg.clip_actions)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        runner = create_rsl_rl_runner(wrapped, agent_cfg)
        robot = env.scene["robot"]
        cos_tilt = float(np.cos(np.deg2rad(bench["fall_tilt_deg"])))
        push_step = int(round(bench["push_time_s"] / env.step_dt))
        dv = float(ov.get("push_dv", 0.0))
        N, dev = n_envs, env.device
        for r in runs:
            runner.load(str(P2 / r["checkpoint"]))
            policy = runner.get_inference_policy(device=dev)
            env.reset(seed=bench["reset_seed"])
            set_commands(env, cmd)
            env.obs_buf = env.observation_manager.compute()
            obs = wrapped.get_observations()
            policy.reset(torch.ones(N, dtype=torch.long, device=dev))
            fall_t = torch.full((N,), -1, dtype=torch.long, device=dev)
            was_reset = torch.zeros(N, dtype=torch.bool, device=dev)
            got = torch.zeros(N, dtype=torch.bool, device=dev)
            quat = torch.zeros(N, 4, device=dev)
            jp = torch.zeros(N, 12, device=dev)
            with torch.inference_mode():
                for t in range(int(env.max_episode_length)):
                    if t == push_step and dv > 0.0:
                        P.push(env, dv * push_dir)
                    obs, _, dones, _ = wrapped.step(policy(obs))
                    policy.reset(dones)
                    first = (fall_t < 0) & ~was_reset
                    was_reset |= dones.bool() & (fall_t < 0)          # base-contact fall or time-out
                    was_reset |= dones.bool() & (fall_t >= 0) & ~got  # reset before the capture
                    tilted = robot.data.projected_gravity_b.torch[:, 2] > -cos_tilt
                    fall_t[first & tilted & ~dones.bool()] = t
                    cap = (fall_t >= 0) & (t == fall_t + DELAY_STEPS) & ~was_reset & ~got
                    quat[cap] = robot.data.root_quat_w.torch[cap]
                    jp[cap] = robot.data.joint_pos.torch[cap]
                    got |= cap
                    if bool(dones.any()):
                        set_commands(env, cmd)
                        env.obs_buf = env.observation_manager.compute()
                        obs = wrapped.get_observations()
            ids = got.nonzero().flatten().cpu().numpy()
            print(f"[capture] {cond['name']} {r['policy']} seed {r['seed']}: {len(ids)} falls captured", flush=True)
            for i in ids:
                rows.append(dict(quat=quat[i].cpu().numpy(), joint_pos=jp[i].cpu().numpy(), policy=r["policy"],
                                 seed=r["seed"], condition=cond["name"], episode_id=int(i),
                                 fall_time_s=float(fall_t[i]) * env.step_dt,
                                 terrain_level=int(levels[i]), terrain_type=int(types[i])))
        genv.close()
    out = {k: np.stack([x[k] for x in rows]) if k in ("quat", "joint_pos") else np.array([x[k] for x in rows])
           for k in rows[0]}
    np.savez_compressed(OUT / f"p2_falls_raw_{cond['name']}.npz", **out)
    print(f"[capture] wrote {len(rows)} poses")


if __name__ == "__main__":
    main()
