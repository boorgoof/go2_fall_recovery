"""P3.0 feasibility gate: is whole-body contact of the Go2 usable on Newton / MuJoCo-Warp?

    ./run.sh scripts/probe_contacts.py --num_envs 1024 --self_collision 1 --mode limp
    ./run.sh scripts/probe_contacts.py --num_envs 1024 --self_collision 1 --mode random

Starts from Isaac Lab's flat Go2 task, removes everything that is about walking (base-contact
termination, pushes, mass/CoM randomization), drops every robot from a random orientation and
then either
  limp   : holds the default pose with very low joint gains (how a fallen robot settles), or
  random : nominal gains, a new random joint target in [-1, 1] rad around default every 0.2 s
           (a stress test of contacts while the legs flail, like an untrained policy).

Reports, as one JSON line appended to results/env/probe_contacts.jsonl:
  - constraint count per world (nefc) max / p99 against njmax, contact buffer overflow flags;
  - bodies that touched the ground (contact force > 1 N at least once) and in what share of envs;
  - stability: NaN, max base speed, max joint speed, deepest contact penetration;
  - throughput (env steps/s, policy rate 50 Hz) and peak GPU memory.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import warp as wp

wp.config.enable_backward = False

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TASK = "Isaac-Velocity-Flat-UnitreeGo2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_envs", type=int, default=1024)
    ap.add_argument("--self_collision", type=int, default=1)
    ap.add_argument("--mode", choices=["limp", "random"], default="random")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--njmax", type=int, default=400)
    ap.add_argument("--nconmax", type=int, default=120)
    ap.add_argument("--per_joint", type=int, default=0, help="print per-joint speed and limit statistics")
    add_launcher_args(ap)
    args = ap.parse_args()

    from isaaclab.managers import EventTermCfg, SceneEntityCfg
    from isaaclab.envs import mdp
    from isaaclab_newton.sim.schemas import NewtonArticulationCfg
    from isaaclab_tasks.utils import resolve_task_config

    cfg, _ = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=[])
    cfg.scene.num_envs = args.num_envs
    cfg.seed = 0
    cfg.episode_length_s = 1e4
    solver = cfg.sim.physics.solver_cfg
    solver.njmax, solver.nconmax = args.njmax, args.nconmax
    robot = cfg.scene.robot
    robot.spawn.articulation_props = [
        NewtonArticulationCfg(self_collision_enabled=bool(args.self_collision)) if isinstance(p, NewtonArticulationCfg)
        else p for p in robot.spawn.articulation_props]
    if args.mode == "limp":
        robot.actuators["base_legs"].stiffness = 1.0
        robot.actuators["base_legs"].damping = 0.1
    cfg.terminations.base_contact = None
    for name in ("push_robot", "add_base_mass", "base_com", "base_external_force_torque"):
        setattr(cfg.events, name, None)
    cfg.events.reset_base = EventTermCfg(
        func=mdp.reset_root_state_with_random_orientation, mode="reset",
        params={"pose_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "z": (0.1, 0.4)},
                "velocity_range": {"roll": (-2, 2), "pitch": (-2, 2), "yaw": (-2, 2)},
                "asset_cfg": SceneEntityCfg("robot")})
    cfg.events.reset_robot_joints = EventTermCfg(
        func=mdp.reset_joints_by_offset, mode="reset",
        params={"position_range": (-0.8, 0.8), "velocity_range": (0.0, 0.0)})
    cfg.actions.joint_pos.scale = 1.0
    cfg.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/.*"

    with launch_simulation(cfg, args):
        import gymnasium as gym
        import torch
        from isaaclab_newton.physics import NewtonManager

        env = gym.make(TASK, cfg=cfg).unwrapped
        env.reset()
        rob, sens = env.scene["robot"], env.scene["contact_forces"]
        mjd = NewtonManager._solver.mjw_data
        n, steps = env.num_envs, int(round(args.seconds / env.step_dt))
        touched = torch.zeros(n, len(sens.body_names), dtype=torch.bool, device=env.device)
        nefc_hist, qd_step, dist_step, nan, gpu_used = [], [], [], False, 0
        qd_lim = rob.data.joint_vel_limits.torch[0] if hasattr(rob.data, 'joint_vel_limits') else None
        fast = 0
        qd_all, at_lim = [], []
        lo, hi = rob.data.joint_pos_limits_lower.torch, rob.data.joint_pos_limits_upper.torch
        act = torch.zeros(n, env.action_manager.total_action_dim, device=env.device)
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.inference_mode():
            for t in range(steps):
                if args.mode == "random" and t % 10 == 0:
                    act = torch.rand_like(act) * 2 - 1
                env.step(act)
                f = sens.data.net_forces_w.torch.norm(dim=-1)
                touched |= f > 1.0
                nefc_hist.append(wp.to_torch(mjd.nefc).max().item())
                v = rob.data.root_lin_vel_w.torch
                qd = rob.data.joint_vel.torch
                nan |= bool(torch.isnan(v).any() or torch.isnan(qd).any())
                qd_step.append(qd.abs().max().item())
                if args.per_joint:
                    q = rob.data.joint_pos.torch
                    qd_all.append(qd.abs().cpu())
                    at_lim.append(((q - lo) < 0.02) | ((hi - q) < 0.02))
                fast += int((qd.abs() > 30.1).any(dim=-1).sum())
                if t % 50 == 0:
                    free, total = torch.cuda.mem_get_info()
                    gpu_used = max(gpu_used, total - free)
                nacon = int(wp.to_torch(mjd.nacon)[0])
                if nacon:
                    dist_step.append(wp.to_torch(mjd.contact.dist)[:nacon].min().item())
        torch.cuda.synchronize()
        wall = time.time() - t0
        overflow = wp.to_torch(mjd.overflow)
        nefc = torch.tensor(nefc_hist, dtype=torch.float)
        out = dict(
            mode=args.mode, num_envs=n, self_collision=args.self_collision, njmax=args.njmax, nconmax=args.nconmax,
            seconds=args.seconds, nefc_max=int(nefc.max()), nefc_p99=float(nefc.quantile(0.99)),
            overflow_worlds=int((overflow != 0).sum()), overflow_bits=sorted({int(x) for x in overflow.unique().tolist()}),
            nan=nan,
            joint_speed_max_over_steps=round(max(qd_step), 1),
            joint_speed_p99_over_steps=round(float(torch.tensor(qd_step).quantile(0.99)), 1),
            joint_speed_median_over_steps=round(float(torch.tensor(qd_step).median()), 1),
            share_env_steps_any_joint_above_30rad_s=round(fast / (n * steps), 5),
            joint_vel_limits=None if qd_lim is None else sorted({round(float(x), 2) for x in qd_lim}),
            penetration_mm_max=round(-1000 * min(dist_step), 1),
            penetration_mm_p99_over_steps=round(-1000 * float(torch.tensor(dist_step).quantile(0.01)), 1),
            penetration_mm_median_over_steps=round(-1000 * float(torch.tensor(dist_step).median()), 1),
            bodies_touching_share={b: round(float(touched[:, i].float().mean()), 3) for i, b in enumerate(sens.body_names)},
            env_steps_per_s=round(n * steps / wall), gpu_used_peak_mib=round(gpu_used / 2**20))
        if args.per_joint:
            Q = torch.stack(qd_all).flatten(0, 1)
            L = torch.stack(at_lim).float().mean(dim=(0, 1)).cpu()
            for j, name in enumerate(rob.joint_names):
                print(f"{name:16s} |qd| median {Q[:, j].median():7.1f}  p99 {Q[:, j].quantile(0.99):7.1f}  "
                      f"vel limit {rob.data.joint_vel_limits.torch[0, j]:5.1f}  effort limit "
                      f"{rob.data.joint_effort_limits.torch[0, j]:5.1f}  at pos limit {L[j]:.3f}  "
                      f"range [{lo[0, j]:+.2f}, {hi[0, j]:+.2f}]", flush=True)
            return
        print(json.dumps(out), flush=True)
        with open(ROOT / "results" / "env" / "probe_contacts.jsonl", "a") as fh:
            fh.write(json.dumps(out) + "\n")
        env.close()


if __name__ == "__main__":
    main()
