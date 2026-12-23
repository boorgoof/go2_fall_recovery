"""P3.5: export getup policies to ONNX and TorchScript, and check both against PyTorch.

    ./run.sh scripts/export_policy.py [--policy priv --seed 0]      # default: every run of results/runs.yaml

1. loads the checkpoint with the same code path as the evaluator;
2. exports the actor (observation normalizer included, if any) to
   results/policies/<policy>_seed<k>/policy.onnx and policy.jit.pt (TorchScript, used by
   scripts/chain.py to run the getup policy inside Project 2's environment);
3. collects real observations: 64 test poses x 150 steps (3 s) of the getup episode, so the inputs
   are states the policy actually visits, including the fast rolling phase;
4. compares the deterministic actions of PyTorch (GPU, inference policy), ONNX Runtime (CPU) and
   TorchScript (CPU);
5. times single-observation CPU inference after a warm-up -> results/onnx_check.csv.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import warp as wp

wp.config.enable_backward = False

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

import getup  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[1]
TASK = "Getup-Go2-Eval"
N_POSES, N_STEPS = 64, 150


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy")
    ap.add_argument("--seed", type=int)
    add_launcher_args(ap)
    args = ap.parse_args()
    runs = [r for r in yaml.safe_load((ROOT / "results" / "runs.yaml").read_text())["runs"]
            if (args.policy is None or r["policy"] == args.policy) and (args.seed is None or r["seed"] == args.seed)]

    from isaaclab_tasks.utils import resolve_task_config
    env_cfg, _ = resolve_task_config(TASK, None, overrides=[])
    env_cfg.scene.num_envs = N_POSES
    env_cfg.seed = 0
    rows = []
    with launch_simulation(env_cfg, args):
        import gymnasium as gym
        import onnxruntime as ort
        import torch
        from isaaclab_rl.rsl_rl import (RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner,
                                        handle_deprecated_rsl_rl_cfg)

        from getup.agent_cfg import GetupPrivPPORunnerCfg, GetupSymPPORunnerCfg

        genv = gym.make(TASK, cfg=env_cfg)
        env = genv.unwrapped
        wrapped = RslRlVecEnvWrapper(genv, clip_actions=GetupPrivPPORunnerCfg().clip_actions)
        poses = dict(np.load(ROOT / "configs" / "fallen_poses_test.npz"))
        poses = {k: v[:N_POSES] for k, v in poses.items() if np.ndim(v) and len(v) >= N_POSES}
        rob = env.scene["robot"]
        for r in runs:
            cfg = {"priv": GetupPrivPPORunnerCfg, "sym": GetupSymPPORunnerCfg}[r["variant"]]()
            runner = create_rsl_rl_runner(wrapped, handle_deprecated_rsl_rl_cfg(cfg, check_rsl_rl_version()))
            ckpt = ROOT / r["checkpoint"]
            runner.load(str(ckpt))
            policy = runner.get_inference_policy(device=env.device)
            runner.export_policy_to_onnx(path=str(ckpt.parent), filename="policy.onnx")
            cpu_actor = runner.alg.get_policy().as_onnx(verbose=False).to("cpu").eval()

            # real observations from the test poses (written as in evaluation/evaluate.py)
            env.reset()
            t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=env.device)  # noqa: E731
            pos = env.scene.env_origins.clone()
            pos[:, 2] += t(poses["height"]) + 0.005
            rob.write_root_pose_to_sim_index(root_pose=torch.cat([pos, t(poses["quat"])], dim=1))
            rob.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N_POSES, 6, device=env.device))
            rob.write_joint_position_to_sim_index(position=t(poses["joint_pos"]))
            rob.write_joint_velocity_to_sim_index(velocity=torch.zeros(N_POSES, 12, device=env.device))
            env.action_manager.reset()
            env.obs_buf = env.observation_manager.compute()
            obs = wrapped.get_observations()
            X, Y = [], []
            with torch.inference_mode():
                for _ in range(N_STEPS):
                    a = policy(obs)
                    X.append(obs["policy"].cpu().numpy().copy())
                    Y.append(a.cpu().numpy().copy())
                    obs, _, _, _ = wrapped.step(a)
            X = np.concatenate(X).astype(np.float32)
            Y_gpu = np.concatenate(Y)

            with torch.inference_mode():
                jit = torch.jit.trace(cpu_actor, torch.from_numpy(X[:1]))
            jit_path = ckpt.parent / "policy.jit.pt"
            jit.save(str(jit_path))
            jit = torch.jit.load(str(jit_path)).eval()
            with torch.inference_mode():
                Y_cpu = cpu_actor(torch.from_numpy(X)).numpy()
                Y_jit = jit(torch.from_numpy(X)).numpy()
            sess = ort.InferenceSession(str(ckpt.parent / "policy.onnx"), providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0]
            Y_onnx = np.concatenate([sess.run(None, {inp.name: X[i:i + 1]})[0] for i in range(len(X))])

            def bench(fn, n=2000):
                for i in range(200):
                    fn(X[i:i + 1])
                ts = np.empty(n)
                for i in range(n):
                    t0 = time.perf_counter()
                    fn(X[i:i + 1])
                    ts[i] = time.perf_counter() - t0
                return np.percentile(ts * 1e6, [50, 95])

            torch.set_num_threads(1)
            with torch.inference_mode():
                t_torch = bench(lambda x: cpu_actor(torch.from_numpy(x)))
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            sess1 = ort.InferenceSession(str(ckpt.parent / "policy.onnx"), so, providers=["CPUExecutionProvider"])
            t_onnx = bench(lambda x: sess1.run(None, {inp.name: x}))
            rows.append(dict(policy=r["policy"], seed=r["seed"], checkpoint=r["checkpoint"],
                             onnx_input=f"{inp.name} {inp.shape}", observations=len(X), action_dim=Y_onnx.shape[1],
                             action_abs_max=float(np.abs(Y_gpu).max()),
                             max_abs_diff_onnx_vs_torch_gpu=float(np.abs(Y_onnx - Y_gpu).max()),
                             max_abs_diff_onnx_vs_torch_cpu=float(np.abs(Y_onnx - Y_cpu).max()),
                             max_abs_diff_jit_vs_torch_cpu=float(np.abs(Y_jit - Y_cpu).max()),
                             torch_cpu_p50_us=t_torch[0], torch_cpu_p95_us=t_torch[1],
                             onnxruntime_cpu_p50_us=t_onnx[0], onnxruntime_cpu_p95_us=t_onnx[1],
                             torch=torch.__version__, onnxruntime=ort.__version__))
            print({k: v for k, v in rows[-1].items() if k not in ("checkpoint",)}, flush=True)
        genv.close()
    out = ROOT / "results" / "onnx_check.csv"
    df = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out)
        df = pd.concat([old[~old.set_index(["policy", "seed"]).index.isin(df.set_index(["policy", "seed"]).index)], df])
    df.sort_values(["policy", "seed"]).to_csv(out, index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
