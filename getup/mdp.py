"""MDP terms written for the getup task (everything not already in isaaclab.envs.mdp).

All reward terms are per step and are multiplied by their weight and by the control period by
Isaac Lab's reward manager.  Shapes: (num_envs,).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_from_euler_xyz, quat_mul

from getup.success import load_task, standing_mask

ROOT = Path(__file__).resolve().parents[1]
_TASK = load_task()
_CRIT = _TASK["standing"]


# ----------------------------------------------------------------------------- helpers
def _robot(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    return env.scene[asset_cfg.name]


def base_height_w(env) -> torch.Tensor:
    """Base height above the (flat) ground of its environment."""
    return _robot(env).data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]


def feet_force_min(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    f = env.scene.sensors[sensor_cfg.name].data.net_forces_w.torch[:, sensor_cfg.body_ids].norm(dim=-1)
    return f.min(dim=1).values


def is_standing(env, feet_cfg: SceneEntityCfg) -> torch.Tensor:
    d = _robot(env).data
    return standing_mask(base_height_w(env), d.projected_gravity_b.torch[:, 2], feet_force_min(env, feet_cfg),
                         d.root_lin_vel_w.torch.norm(dim=1), d.root_ang_vel_w.torch.norm(dim=1), _CRIT)


# ----------------------------------------------------------------------------- reset
def reset_from_fallen_poses(env, env_ids: torch.Tensor, dataset: str, xy_range: float = 0.2,
                            asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Start each episode from a pose of the training dataset (configs/fallen_poses_train.npz):
    orientation (with a uniformly random extra yaw), joint positions, settled height; zero velocity."""
    cache = getattr(env, "_getup_poses", None)
    if cache is None or cache["path"] != dataset:
        d = np.load(ROOT / dataset)
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=env.device)  # noqa: E731
        cache = dict(path=dataset, quat=t(d["quat"]), joint_pos=t(d["joint_pos"]), height=t(d["height"]))
        env._getup_poses = cache
    rob = env.scene[asset_cfg.name]
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    n = len(env_ids)
    idx = torch.randint(0, len(cache["height"]), (n,), device=env.device)
    zeros = torch.zeros(n, device=env.device)
    yaw = quat_from_euler_xyz(zeros, zeros, (torch.rand(n, device=env.device) * 2 - 1) * np.pi)
    quat = quat_mul(yaw, cache["quat"][idx])
    pos = env.scene.env_origins[env_ids].clone()
    pos[:, :2] += (torch.rand(n, 2, device=env.device) * 2 - 1) * xy_range
    pos[:, 2] += cache["height"][idx] + 0.005          # 5 mm above the settled height
    rob.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=1), env_ids=env_ids)
    rob.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device), env_ids=env_ids)
    jp = cache["joint_pos"][idx]
    rob.write_joint_position_to_sim_index(position=jp, env_ids=env_ids)
    rob.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(jp), env_ids=env_ids)


def reset_mixed(env, env_ids: torch.Tensor, dataset: str, drop_share: float, drop_height: tuple[float, float],
                joint_offset: float = 0.8, spin: float = 2.0, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """A share `drop_share` of the episodes starts in mid-air instead of from a settled pose:
    orientation uniform on SO(3), base at a height in `drop_height`, joints default +- joint_offset
    (within the soft limits), random spin.  The rest starts from the training dataset.

    v2: pilots v0/v1 never learned to roll from the back or to get off a side-leaning pose; starting
    some episodes in the air makes the policy visit sideways and rolling states (docs/reward_log.md)."""
    from isaaclab.utils.math import random_orientation
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    reset_from_fallen_poses(env, env_ids, dataset, asset_cfg=asset_cfg)
    drop = env_ids[torch.rand(len(env_ids), device=env.device) < drop_share]
    n = len(drop)
    if n == 0:
        return
    rob = env.scene[asset_cfg.name]
    pos = env.scene.env_origins[drop].clone()
    pos[:, 2] += drop_height[0] + (drop_height[1] - drop_height[0]) * torch.rand(n, device=env.device)
    rob.write_root_pose_to_sim_index(root_pose=torch.cat([pos, random_orientation(n, env.device)], dim=1),
                                     env_ids=drop)
    vel = torch.zeros(n, 6, device=env.device)
    vel[:, 3:] = (torch.rand(n, 3, device=env.device) * 2 - 1) * spin
    rob.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=drop)
    lim = rob.data.soft_joint_pos_limits.torch[drop]
    jp = rob.data.default_joint_pos.torch[drop] + (torch.rand(n, 12, device=env.device) * 2 - 1) * joint_offset
    jp = torch.max(torch.min(jp, lim[..., 1]), lim[..., 0])
    rob.write_joint_position_to_sim_index(position=jp, env_ids=drop)
    rob.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(jp), env_ids=drop)


# ----------------------------------------------------------------------------- rewards
def upright(env) -> torch.Tensor:
    """1 when the base z axis points up, 0 when upside down: (1 - g_z) / 2."""
    return (1.0 - _robot(env).data.projected_gravity_b.torch[:, 2]) / 2.0


def height_progress(env, h_low: float, h_high: float) -> torch.Tensor:
    """Base height mapped linearly to [0, 1] between h_low (lying on the back) and h_high (standing),
    times how upright the base is (max(0, -g_z)): height gained upside down is worth nothing.

    v0 had no upright factor: pilot v0 learned to lift its base 5 cm while staying on its back
    (a "bridge" on the legs) instead of rolling over (docs/reward_log.md)."""
    up = (-_robot(env).data.projected_gravity_b.torch[:, 2]).clamp(min=0.0)
    return ((base_height_w(env) - h_low) / (h_high - h_low)).clamp(0.0, 1.0) * up


def posture_when_upright(env, std: float) -> torch.Tensor:
    """Closeness of the joints to the default standing posture, counted only once the base is
    upright (so it does not reward folding the legs while still on the back)."""
    d = _robot(env).data
    err = (d.joint_pos.torch - d.default_joint_pos.torch).square().sum(dim=1)
    up = (-d.projected_gravity_b.torch[:, 2]).clamp(min=0.0)
    return torch.exp(-err / std**2) * up


def standing_bonus(env, feet_cfg: SceneEntityCfg) -> torch.Tensor:
    """1 at every step at which the success criterion of configs/task.yaml (instantaneous part) holds."""
    return is_standing(env, feet_cfg).float()


def joint_speed_over_limit(env) -> torch.Tensor:
    """Sum over joints of the speed in excess of the motor's speed limit [rad/s].

    The DC-motor model limits torque at speed but impacts can drive a joint faster (P3.0)."""
    d = _robot(env).data
    return (d.joint_vel.torch.abs() - d.joint_vel_limits.torch).clamp(min=0.0).sum(dim=1)


def impact(env, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    """Contact force in excess of `threshold` [N] on the given bodies, summed, in units of body weight."""
    f = env.scene.sensors[sensor_cfg.name].data.net_forces_w.torch[:, sensor_cfg.body_ids].norm(dim=-1)
    return (f - threshold).clamp(min=0.0).sum(dim=1) / 150.0


# ----------------------------------------------------------------------------- observations
def base_height_obs(env) -> torch.Tensor:
    return base_height_w(env).unsqueeze(1)


def contact_force_obs(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """log(1 + |F|) per body: which parts of the robot touch the ground, and how hard."""
    f = env.scene.sensors[sensor_cfg.name].data.net_forces_w.torch[:, sensor_cfg.body_ids].norm(dim=-1)
    return torch.log1p(f)


# ----------------------------------------------------------------------------- terminations
def thrown(env, max_height: float) -> torch.Tensor:
    """Invalid state: base above `max_height`, or NaN in the base state."""
    p = _robot(env).data.root_pos_w.torch
    return (base_height_w(env) > max_height) | torch.isnan(p).any(dim=1)


# ----------------------------------------------------------------------------- domain randomization (P3.7)
# Training-only physics randomization of the dr / dr_gentle variants.  Ranges are in
# getup/env_cfg.py (Go2GetupDRCfg) and docs/dr_plan.md, written before any DR policy was trained.
# The perturbation mechanisms are the ones the evaluator uses (evaluation/perturbations.py), applied
# per environment and resampled at every reset.
def _ids(env, env_ids) -> torch.Tensor:
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)
    return env_ids


def set_terrain_friction(env, env_ids, mu: float):
    """Startup: terrain (static) shapes get the LOWEST friction of the training range.

    Newton uses the maximum of the two shapes' coefficients, so with the terrain at the minimum the
    per-robot value written by `randomize_friction` is the effective foot-ground coefficient."""
    import warp as wp
    from newton import ModelFlags
    model = env.sim.physics_manager.get_model()
    body = wp.to_torch(model.shape_body)
    wp.to_torch(model.shape_material_mu)[torch.nonzero(body < 0).squeeze(-1)] = mu
    env.sim.physics_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)


def randomize_friction(env, env_ids, mu_range: tuple[float, float]):
    """Reset: one friction coefficient per robot (all its shapes), uniform in `mu_range`."""
    import warp as wp
    from newton import ModelFlags
    ids = _ids(env, env_ids)
    model = env.sim.physics_manager.get_model()
    mu = wp.to_torch(env.scene["robot"]._root_view.get_attribute("shape_material_mu", model)[:, 0])
    mu[ids] = (mu_range[0] + (mu_range[1] - mu_range[0]) * torch.rand(len(ids), 1, device=mu.device)).to(mu.dtype)
    env.sim.physics_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)


_EFFORT_PARAMS = ("saturation_effort", "max_motor_effort")


def randomize_torque_scale(env, env_ids, scale_range: tuple[float, float], group: str = "base_legs"):
    """Reset: weaker motors, the DC-motor model's saturation and maximum effort times a per-robot
    factor uniform in `scale_range` (same parameters as evaluation/perturbations.scale_torque_limit)."""
    from isaaclab.actuators.newton import read_group_parameter, write_group_parameter
    act = env.scene["robot"].actuators
    nominal = getattr(env, "_getup_effort_nominal", None)
    if nominal is None:
        nominal = {a: read_group_parameter(act, group, "clamping", a).clone() for a in _EFFORT_PARAMS}
        env._getup_effort_nominal = nominal
    ids = _ids(env, env_ids)
    s = scale_range[0] + (scale_range[1] - scale_range[0]) * torch.rand(len(ids), 1, device=env.device)
    env._getup_torque_scale = getattr(env, "_getup_torque_scale", torch.ones(env.num_envs, device=env.device))
    env._getup_torque_scale[ids] = s.squeeze(1)
    for a, v in nominal.items():
        write_group_parameter(act, group, "clamping", a, (v[ids] * s.to(v.device)).to(v.dtype), env_ids=ids)


def last_applied_action(env, action_name: str = "joint_pos") -> torch.Tensor:
    """The action the joints actually received at the last step (after the action delay).  With no
    delay it equals `last_action`; it also equals what `last_action` shows in the evaluator, which
    delays actions before they enter the environment."""
    return env.action_manager.get_term(action_name).raw_actions
