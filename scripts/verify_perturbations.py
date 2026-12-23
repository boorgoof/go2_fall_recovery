"""P3.4 gate: check in the simulator that each benchmark perturbation does what it says.

    ./run.sh scripts/verify_perturbations.py        # PASS/FAIL lines -> results/env/verify_perturbations.txt

Test environment Getup-Go2-Eval, robots placed standing in the default pose, zero actions.
  1. no mass / centre-of-mass randomization left in the test environment;
  2. added mass: read back from the model, and the feet's normal force grows by (mass x g);
  3. friction: read back on robot and terrain shapes (that the maximum rule makes it the effective
     coefficient was verified physically in Project 2, same robot and backend);
  4. torque limit (DC-motor saturation parameters): read back, and PHYSICALLY effective: standing
     robots with weaker motors sag more, and with very weak motors they collapse.  A first version
     wrote the joint effort limit instead: read back fine, no physical effect (kept as a check).
Action delay is pure Python and is unit-tested (tests/test_success.py::test_action_delay).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import warp as wp

wp.config.enable_backward = False

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

import getup  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[1]
lines, ok_all = [], []


def check(name, ok, detail):
    ok_all.append(ok)
    lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    print(lines[-1], flush=True)


def stand(env, seconds=2.0):
    import torch
    rob = env.scene["robot"]
    env.reset()
    pos = env.scene.env_origins.clone()
    pos[:, 2] += 0.30
    quat = torch.zeros(env.num_envs, 4, device=env.device)
    quat[:, 3] = 1
    rob.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], 1))
    rob.write_root_velocity_to_sim_index(root_velocity=torch.zeros(env.num_envs, 6, device=env.device))
    rob.write_joint_position_to_sim_index(position=rob.data.default_joint_pos.torch.clone())
    rob.write_joint_velocity_to_sim_index(velocity=torch.zeros(env.num_envs, 12, device=env.device))
    act = torch.zeros(env.num_envs, 12, device=env.device)
    tau_max = torch.zeros(env.num_envs, 12, device=env.device)
    with torch.inference_mode():
        for _ in range(int(round(seconds / env.step_dt))):
            env.step(act)
            tau_max = torch.maximum(tau_max, rob.actuators.applied_effort.torch.abs())
    return rob.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2], tau_max


def main():
    ap = argparse.ArgumentParser()
    add_launcher_args(ap)
    args = ap.parse_args()
    from isaaclab_tasks.utils import resolve_task_config
    cfg, _ = resolve_task_config("Getup-Go2-Eval", None, overrides=[])
    cfg.scene.num_envs = 64
    with launch_simulation(cfg, args):
        import gymnasium as gym
        import torch

        from evaluation import perturbations as P

        env = gym.make("Getup-Go2-Eval", cfg=cfg).unwrapped
        rob = env.scene["robot"]
        sens = env.scene["contact_forces"]
        feet = [i for i, b in enumerate(sens.body_names) if b.endswith("_foot")]

        m = P.base_mass(env)
        com = rob.data.body_com_pos_b.torch[:, P.base_body_id(rob)]
        check("no mass / CoM randomization", float(m.max() - m.min()) < 1e-6 and float((com - com[0]).abs().max()) < 1e-6,
              f"base mass {float(m.min()):.4f}..{float(m.max()):.4f} kg")

        h1, tau1 = stand(env)
        fz0 = sens.data.net_forces_w.torch[:, feet, 2].sum(1).mean()
        P.add_base_mass(env, 5.0)
        check("added mass read back", abs(float(P.base_mass(env).mean() - m.mean()) - 5.0) < 1e-4,
              f"base mass {float(m.mean()):.3f} -> {float(P.base_mass(env).mean()):.3f} kg")
        stand(env)
        fz1 = sens.data.net_forces_w.torch[:, feet, 2].sum(1).mean()
        check("feet normal force grows by added mass x g", abs(float(fz1 - fz0) - 5 * 9.81) < 3.0,
              f"{float(fz0):.1f} -> {float(fz1):.1f} N (expected +49.1 N)")
        P.add_base_mass(env, -5.0)

        for mu in (0.3, 0.6):
            P.set_friction(env, mu)
            r = {k: (float(v.min()), float(v.max())) for k, v in P.friction_report(env).items()}
            check(f"friction {mu} read back", all(abs(a - mu) < 1e-6 and abs(b - mu) < 1e-6 for a, b in r.values()), str(r))
        P.set_friction(env, 1.0)

        from isaaclab.actuators.newton import write_group_parameter
        lim0 = rob.data.joint_effort_limits.torch.clone()
        scales = torch.tensor([1.0, 0.7, 0.4, 0.15], device=env.device)
        s_env = scales[torch.arange(env.num_envs, device=env.device) % 4]
        nominal = P.motor_effort_params(env)
        for attr, v in nominal.items():     # per-environment scale (the benchmark uses one scale for all)
            write_group_parameter(rob.actuators, "base_legs", "clamping", attr, v * s_env[:, None])
        back = P.motor_effort_params(env)
        check("motor effort parameters read back",
              all(float((back[a] - nominal[a] * s_env[:, None]).abs().max()) < 1e-4 for a in back),
              "saturation_effort, max_motor_effort = nominal x scale per environment; nominal max_motor_effort "
              + str(sorted({round(float(x), 2) for x in nominal["max_motor_effort"][0]})))
        P.add_base_mass(env, 5.0)          # load the legs so that the limit matters
        h, tau = stand(env, 3.0)
        hs = [float(h[torch.isclose(s_env, s)].mean()) for s in scales]
        frac = [float((tau / lim0)[torch.isclose(s_env, s)].max()) for s in scales]
        check("lower torque limit -> lower standing height (+5 kg)", all(a >= b - 1e-3 for a, b in zip(hs, hs[1:])) and hs[-1] < hs[0] - 0.05,
              "base height " + ", ".join(f"x{float(s):.2f}: {v:.3f} m" for s, v in zip(scales, hs)))
        check("applied torque within the scaled limit", all(f <= float(s) + 1e-3 for f, s in zip(frac, scales)),
              "max |tau| / nominal limit " + ", ".join(f"x{float(s):.2f}: {v:.3f}" for s, v in zip(scales, frac)))
        # the joint effort limit alone has no effect (documents why the motor parameters are used)
        for attr, v in nominal.items():
            write_group_parameter(rob.actuators, "base_legs", "clamping", attr, v)
        rob.write_joint_effort_limit_to_sim_index(limits=lim0 * 0.15)
        h_j, _ = stand(env, 3.0)
        check("joint effort limit alone has no effect (known, not used)", abs(float(h_j.mean()) - hs[0]) < 0.01,
              f"joint limit x0.15 -> base height {float(h_j.mean()):.3f} m vs {hs[0]:.3f} m nominal")
        env.close()
    lines.append(f"{sum(ok_all)}/{len(ok_all)} checks passed")
    print(lines[-1])
    (ROOT / "results" / "env" / "verify_perturbations.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
