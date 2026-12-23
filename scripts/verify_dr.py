"""P3.7 gate: check in the simulator that the training randomization of Getup-Go2-DR is applied.

    ./run.sh scripts/verify_dr.py        # PASS/FAIL lines -> results/env/verify_dr.txt

Read back after a reset of every environment (values from the simulator, not from the config):
  1. friction: one coefficient per robot, spread over the range; terrain at the range minimum
     (Newton takes the maximum of the two shapes, so the robot value is the effective one);
  2. base mass: nominal + uniform added mass in the range;
  3. motor strength: DC-motor saturation / max effort = nominal x per-robot factor in the range;
  4. action delay: per-robot delay in {0..3}; the joints receive the action of `delay` steps ago;
  5. a second reset of half of the environments resamples only those environments.
The mechanisms are the evaluator's (scripts/verify_perturbations.py checks them physically).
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
    ok_all.append(bool(ok))
    lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    print(lines[-1], flush=True)


def snapshot(env):
    import torch
    from isaaclab.actuators.newton import read_group_parameter
    rob = env.scene["robot"]
    model = env.sim.physics_manager.get_model()
    mu = wp.to_torch(rob._root_view.get_attribute("shape_material_mu", model)[:, 0]).float().clone()
    body = wp.to_torch(model.shape_body)
    terrain = wp.to_torch(model.shape_material_mu)[torch.nonzero(body < 0).squeeze(-1)].float().clone()
    b = rob.find_bodies("base")[0][0]
    mass = rob.data.body_mass.torch[:, b].clone()
    sat = read_group_parameter(rob.actuators, "base_legs", "clamping", "saturation_effort").float().clone()
    mx = read_group_parameter(rob.actuators, "base_legs", "clamping", "max_motor_effort").float().clone()
    delay = env.action_manager.get_term("joint_pos").delay.clone()
    return dict(mu=mu, terrain=terrain, mass=mass, sat=sat, mx=mx, delay=delay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_envs", type=int, default=1024)
    add_launcher_args(ap)
    args = ap.parse_args()

    from isaaclab_tasks.utils import resolve_task_config
    from getup.env_cfg import DR

    env_cfg, _ = resolve_task_config("Getup-Go2-DR", None, overrides=[])
    env_cfg.scene.num_envs = args.num_envs
    with launch_simulation(env_cfg, args):
        import gymnasium as gym
        import torch
        env = gym.make("Getup-Go2-DR", cfg=env_cfg).unwrapped
        env.reset()
        s = snapshot(env)
        N = env.num_envs
        lo, hi = DR["friction"]
        per_robot_const = (s["mu"].max(dim=1).values - s["mu"].min(dim=1).values).max().item()
        m = s["mu"][:, 0]
        check("friction per robot", per_robot_const < 1e-6 and m.min() >= lo - 1e-6 and m.max() <= hi + 1e-6
              and m.max() - m.min() > 0.8 * (hi - lo),
              f"range [{m.min():.3f}, {m.max():.3f}], mean {m.mean():.3f} (target U{DR['friction']}), "
              f"max spread inside one robot {per_robot_const:.1e}")
        check("terrain friction = range minimum", torch.allclose(s["terrain"], torch.tensor(lo)),
              f"terrain shapes {s['terrain'].unique().tolist()}")

        tau_scale = env._getup_torque_scale.clone()
        nom = env._getup_effort_nominal
        ratio = s["sat"] / nom["saturation_effort"].float()
        ratio_mx = s["mx"] / nom["max_motor_effort"].float()
        check("motor strength per robot", torch.allclose(ratio, tau_scale[:, None].expand_as(ratio), atol=1e-4)
              and torch.allclose(ratio_mx, ratio, atol=1e-4)
              and tau_scale.min() >= DR["torque_scale"][0] - 1e-6 and tau_scale.max() <= DR["torque_scale"][1] + 1e-6,
              f"read-back / nominal in [{ratio.min():.3f}, {ratio.max():.3f}] (target U{DR['torque_scale']}), "
              f"equal to the sampled factor on every joint")

        d = s["delay"]
        counts = torch.bincount(d, minlength=DR["delay_steps"][1] + 1).tolist()
        check("delay per robot", d.min() >= DR["delay_steps"][0] and d.max() <= DR["delay_steps"][1]
              and min(counts) > N / 8, f"robots per delay 0..{DR['delay_steps'][1]}: {counts}")
        # functional test: action k = k (constant over joints); the term must receive k - delay
        term = env.action_manager.get_term("joint_pos")
        good = True
        with torch.inference_mode():
            for k in range(1, 7):
                env.step(torch.full((N, 12), float(k) * 0.01, device=env.device))
                exp = torch.clamp(k - term.delay, min=0).float() * 0.01
                good &= bool(torch.allclose(term.raw_actions[:, 0], exp, atol=1e-6))
        check("delayed action reaches the joints", good,
              "after steps with actions 0.01*k, the joints receive 0.01*(k - delay) (zeros before)")

        # added base mass, relative to the nominal mass of the evaluation environment
        ev = env.event_manager.get_term_cfg("add_base_mass").func
        base_nom = ev.default_mass[:, env.scene["robot"].find_bodies("base")[0][0]]
        add = s["mass"] - base_nom
        mlo, mhi = DR["mass_add_kg"]
        check("added base mass", add.min() >= mlo - 1e-4 and add.max() <= mhi + 1e-4
              and add.max() - add.min() > 0.8 * (mhi - mlo),
              f"nominal {base_nom[0]:.3f} kg, added [{add.min():.2f}, {add.max():.2f}] kg, mean {add.mean():.2f} "
              f"(target U{DR['mass_add_kg']})")

        # partial reset: only half of the robots are resampled
        half = torch.arange(0, N, 2, device=env.device)
        env._reset_idx(half)
        s2 = snapshot(env)
        other = torch.arange(1, N, 2, device=env.device)
        changed = lambda k: (s2[k][half] != s[k][half]).float().mean().item()  # noqa: E731
        kept = all(torch.equal(s2[k][other], s[k][other]) for k in ("mu", "mass", "sat"))
        check("reset resamples only the reset robots", kept and changed("mass") > 0.9 and changed("mu") > 0.9,
              f"reset robots changed: friction {changed('mu'):.2f}, mass {changed('mass'):.2f}, "
              f"motors {changed('sat'):.2f}; other robots unchanged: {kept}")
        env.close()

    out = ROOT / "results" / "env" / "verify_dr.txt"
    out.write_text("\n".join(lines + [f"ALL {'PASS' if all(ok_all) else 'FAIL'}"]) + "\n")
    print(f"ALL {'PASS' if all(ok_all) else 'FAIL'} -> {out}")


if __name__ == "__main__":
    main()
