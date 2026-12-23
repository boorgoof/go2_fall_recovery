"""Explicit, single-factor perturbations for the robustness benchmark (Newton backend).

Each function changes exactly one physical quantity in the running simulation and has a
matching read-back used by ``scripts/verify_perturbations.py``, so the benchmark does not rely
on the configuration saying a perturbation was applied.

Friction on Newton/MuJoCo-Warp.  A shape has ONE friction coefficient (no static/dynamic pair)
and the coefficient of a contact is the MAXIMUM of the two shapes
(``newton/_src/solvers/mujoco/kernels.py``: ``wp.max(geom_friction[g1], geom_friction[g2])``).
The terrain is created with friction 1.0, so lowering only the robot's friction would change
nothing.  ``set_friction`` therefore writes the same value on the robot shapes and on the
static (terrain) shapes; the effective foot-ground coefficient is then that value.
"""
from __future__ import annotations

import torch
import warp as wp


def base_body_id(robot) -> int:
    ids, _ = robot.find_bodies("base")
    assert len(ids) == 1, ids
    return int(ids[0])


# ----------------------------------------------------------------------------- friction
def _robot_mu(env) -> torch.Tensor:
    """(num_envs, num_robot_shapes) view of the robot shape friction, on the sim device."""
    robot = env.scene["robot"]
    model = env.sim.physics_manager.get_model()
    return wp.to_torch(robot._root_view.get_attribute("shape_material_mu", model)[:, 0])


def _static_shape_ids(env) -> torch.Tensor:
    """Indices of the shapes attached to no body (the terrain / ground)."""
    model = env.sim.physics_manager.get_model()
    body = wp.to_torch(model.shape_body)
    return torch.nonzero(body < 0, as_tuple=False).squeeze(-1)


def friction_report(env) -> dict[str, torch.Tensor]:
    model = env.sim.physics_manager.get_model()
    mu_all = wp.to_torch(model.shape_material_mu)
    return {"friction of robot shapes": _robot_mu(env).flatten().float().cpu(),
            "friction of static (terrain) shapes": mu_all[_static_shape_ids(env)].float().cpu()}


def set_friction(env, mu: float) -> None:
    """Set the foot-ground friction coefficient to ``mu`` in every environment."""
    from newton import ModelFlags

    model = env.sim.physics_manager.get_model()
    _robot_mu(env)[:] = mu
    wp.to_torch(model.shape_material_mu)[_static_shape_ids(env)] = mu
    env.sim.physics_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)


# --------------------------------------------------------------------------------- mass
def add_base_mass(env, kg: float) -> None:
    """Add ``kg`` to the base link of every robot (inertia scaled by the same ratio, as the
    stock ``randomize_rigid_body_mass`` term does).  Call once, on nominal masses."""
    if kg == 0.0:
        return
    robot = env.scene["robot"]
    b = base_body_id(robot)
    mass = robot.data.body_mass.torch[:, [b]].clone()
    inertia = robot.data.body_inertia.torch[:, [b]].clone()
    new_mass = mass + kg
    robot.set_masses_index(masses=new_mass, body_ids=[b])
    robot.set_inertias_index(inertias=inertia * (new_mass / mass)[..., None], body_ids=[b])


def base_mass(env) -> torch.Tensor:
    robot = env.scene["robot"]
    return robot.data.body_mass.torch[:, base_body_id(robot)].clone()


# --------------------------------------------------------------------------------- push
def push(env, dv_xy_w: torch.Tensor) -> None:
    """Impulsive push: add ``dv_xy_w`` (num_envs, 2) [m/s, world frame] to the base velocity.

    Same mechanism as the training event ``push_by_setting_velocity`` (which also adds to the
    current velocity), but with a magnitude and direction chosen by the benchmark."""
    robot = env.scene["robot"]
    vel = robot.data.root_vel_w.torch.clone()
    vel[:, :2] += dv_xy_w.to(vel.device, vel.dtype)
    robot.write_root_velocity_to_sim_index(root_velocity=vel)


# --------------------------------------------------------------------------------- torque
DC_MOTOR_EFFORT_PARAMS = ("saturation_effort", "max_motor_effort")


def scale_torque_limit(env, scale: float, group: str = "base_legs") -> None:
    """Weaker motors: multiply the DC-motor model's saturation effort and maximum motor effort by
    ``scale`` (call once, on nominal values).  The torque-speed envelope shrinks by the same factor.

    Writing the JOINT effort limit (``write_joint_effort_limit_to_sim_index``) is read back but has
    no physical effect with Newton's native DC-motor actuators (scripts/verify_perturbations.py,
    first version): the motor model's own clamping parameters must be changed."""
    if scale == 1.0:
        return
    from isaaclab.actuators.newton import read_group_parameter, write_group_parameter
    act = env.scene["robot"].actuators
    for attr in DC_MOTOR_EFFORT_PARAMS:
        v = read_group_parameter(act, group, "clamping", attr)
        write_group_parameter(act, group, "clamping", attr, v * scale)


def motor_effort_params(env, group: str = "base_legs") -> dict:
    from isaaclab.actuators.newton import read_group_parameter
    act = env.scene["robot"].actuators
    return {attr: read_group_parameter(act, group, "clamping", attr) for attr in DC_MOTOR_EFFORT_PARAMS}


class ActionDelay:
    """Applies the action computed `steps` control steps earlier (zeros at the start)."""

    def __init__(self, steps: int):
        self.steps, self.queue = steps, []

    def __call__(self, action):
        if self.steps == 0:
            return action
        if not self.queue:
            self.queue = [action * 0.0] * self.steps
        self.queue.append(action)
        return self.queue.pop(0)
