"""Video clips of getup episodes, one robot at a time (needs an X display: run under xvfb-run).

    xvfb-run -a -s "-screen 0 1280x720x24" ./run.sh evaluation/make_videos.py \
        --checkpoint logs/.../model_999.pt --variant priv --label pilot_v1 --dataset test --pose_ids 0 1 200 201
    xvfb-run ... ./run.sh evaluation/make_videos.py --policies priv dr --seed 0 --condition delay_3 --pose_ids 0 1

The pose with that id is written exactly as the evaluator does (evaluation/evaluate.py), but in a
single-robot simulation, so a clip is a re-run of the episode, not a replay of a CSV row (the GPU
physics is not bit-reproducible).  The outcome of every clip is appended to media/videos.csv.
Rendering: Newton OpenGL viewer in window mode on a virtual display (its EGL mode draws no robot
in Isaac Lab v3.0.0, see Project 2).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

if not os.environ.get("DISPLAY"):
    raise SystemExit("make_videos.py needs an X display: run it under  xvfb-run -a -s '-screen 0 1280x720x24'")

import warp as wp  # noqa: E402

wp.config.enable_backward = False

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

import getup  # noqa: E402,F401
from getup.success import first_success_step, load_task  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "media"
CAM_OFFSET = np.array([1.1, -1.1, 0.7])
W, H = 960, 540
TASK = "Getup-Go2-Eval"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint")
    ap.add_argument("--variant", choices=["priv", "sym"], default="priv")
    ap.add_argument("--label", default="pilot")
    ap.add_argument("--runs", default=str(ROOT / "results" / "runs.yaml"))
    ap.add_argument("--seed", type=int, default=0, help="training seed to film when reading results/runs.yaml")
    ap.add_argument("--dataset", default="test")
    ap.add_argument("--pose_ids", type=int, nargs="+", required=True)
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--policies", nargs="*", help="only these policies of results/runs.yaml")
    ap.add_argument("--condition", default="nominal", help="a condition of configs/benchmark.yaml, applied as in evaluate.py")
    add_launcher_args(ap)
    args = ap.parse_args()

    from evaluation.evaluate import DATASETS, load_conditions
    cond = load_conditions()[args.condition]
    ov = cond["overrides"]
    task = load_task()
    poses = np.load(ROOT / DATASETS[args.dataset])
    if args.checkpoint:
        runs = [dict(policy=args.label, variant=args.variant, seed=-1, checkpoint=args.checkpoint)]
    else:
        runs = [r for r in yaml.safe_load(Path(args.runs).read_text())["runs"] if r["seed"] == args.seed
                and (not args.policies or r["policy"] in args.policies)]

    from isaaclab_tasks.utils import resolve_task_config
    from isaaclab_visualizers.newton import NewtonGLVisualizerCfg
    env_cfg, _ = resolve_task_config(TASK, None, overrides=[])
    env_cfg.scene.num_envs = 1
    env_cfg.sim.visualizer_cfgs = [NewtonGLVisualizerCfg(headless=False, window_width=W, window_height=H,
                                                         enable_markers=False)]
    rows = []
    with launch_simulation(env_cfg, args):
        import gymnasium as gym
        import imageio.v2 as imageio
        import torch
        from isaaclab.managers import SceneEntityCfg
        from isaaclab_rl.rsl_rl import (RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner,
                                        handle_deprecated_rsl_rl_cfg)

        from evaluation import perturbations as P
        from getup import mdp
        from getup.agent_cfg import GetupPrivPPORunnerCfg, GetupSymPPORunnerCfg

        genv = gym.make(TASK, cfg=env_cfg)
        env = genv.unwrapped
        rob = env.scene["robot"]
        if "base_mass_add" in ov:
            P.add_base_mass(env, float(ov["base_mass_add"]))
        if "friction" in ov:
            P.set_friction(env, float(ov["friction"]))
        if "torque_scale" in ov:
            P.scale_torque_limit(env, float(ov["torque_scale"]))
        viz = env.sim.visualizers[0]
        feet = SceneEntityCfg("contact_forces", body_names=".*_foot")
        feet.resolve(env.scene)
        wrapped = RslRlVecEnvWrapper(genv, clip_actions=GetupPrivPPORunnerCfg().clip_actions)
        T = int(round((args.seconds or task["episode_s"]) / env.step_dt))
        hold = int(round(task["hold_s"] / env.step_dt))
        for r in runs:
            cfg = {"priv": GetupPrivPPORunnerCfg, "sym": GetupSymPPORunnerCfg}[r["variant"]]()
            runner = create_rsl_rl_runner(wrapped, handle_deprecated_rsl_rl_cfg(cfg, check_rsl_rl_version()))
            runner.load(str(ROOT / r["checkpoint"]))
            policy = runner.get_inference_policy(device=env.device)
            for pid in args.pose_ids:
                env.reset()
                t = lambda a: torch.as_tensor(np.asarray(a)[None], dtype=torch.float32, device=env.device)  # noqa: E731
                pos = env.scene.env_origins.clone()
                pos[:, 2] += float(poses["height"][pid]) + 0.005
                rob.write_root_pose_to_sim_index(root_pose=torch.cat([pos, t(poses["quat"][pid])], dim=1))
                rob.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=env.device))
                rob.write_joint_position_to_sim_index(position=t(poses["joint_pos"][pid]))
                rob.write_joint_velocity_to_sim_index(velocity=torch.zeros(1, 12, device=env.device))
                env.action_manager.reset()
                env.obs_buf = env.observation_manager.compute()
                obs = wrapped.get_observations()
                policy.reset(torch.ones(1, dtype=torch.long, device=env.device))
                delayed = P.ActionDelay(int(ov.get("action_delay_steps", 0)))
                frames, standing = [], []
                with torch.inference_mode():
                    for k in range(T):
                        obs, _, _, _ = wrapped.step(delayed(policy(obs)))
                        standing.append(bool(mdp.is_standing(env, feet)[0]))
                        if k % 2 == 0:
                            p = rob.data.root_pos_w.torch[0].cpu().numpy()
                            viz.set_camera_view(eye=p + CAM_OFFSET, target=p)
                            frames.append(np.asarray(viz.render_rgb_array()).copy())
                first = int(first_success_step(np.array(standing)[:, None], hold)[0])
                cat = str(poses["category"][pid])
                tag = "" if cond["name"] == "nominal" else f"_{cond['name']}"
                name = f"{args.dataset}_pose{pid}_{cat}_{r['policy']}_seed{r['seed']}{tag}.mp4"
                imageio.mimsave(MEDIA / name, frames, fps=int(round(0.5 / env.step_dt)), macro_block_size=1)
                rows.append(dict(file=name, policy=r["policy"], seed=r["seed"], dataset=args.dataset, pose_id=pid,
                                 category=cat, condition=cond["name"], success=int(first >= 0),
                                 time_to_stand_s=round(first * env.step_dt, 2) if first >= 0 else "",
                                 checkpoint=r["checkpoint"]))
                print(rows[-1], flush=True)
        genv.close()
    out = MEDIA / "videos.csv"
    df = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out)
        df = pd.concat([old[~old.file.isin(df.file)], df])
    df.to_csv(out, index=False)


if __name__ == "__main__":
    main()
