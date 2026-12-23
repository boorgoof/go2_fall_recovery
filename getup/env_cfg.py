"""Environment configurations of the Go2 getup study.

Everything derives from Isaac Lab's flat Go2 task (``Isaac-Velocity-Flat-UnitreeGo2``, v3.0.0);
the Isaac Lab package is never modified.  ``whole_body_contact`` holds the physics changes that a
getup task needs and a walking task does not (P3.0, results/env/probe_summary.md):

* self-collision on: a robot rolling over must not pass a leg through its own body;
* contact solver buffers sized for whole-body contact (measured max 52 constraints per world);
* the contact sensor covers every body, not only the feet and the base.
"""
from __future__ import annotations

import copy

from isaaclab.utils import configclass
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

from isaaclab_tasks.core.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg

# The trunk and legs can hit the ground together. Allow room for both
# contacts (NCONMAX) and constraints (NJMAX). Friction can generate
# several constraints at a single contact.
NJMAX = 200
NCONMAX = 120
WALKING_EVENTS = ("push_robot", "add_base_mass", "base_com", "base_external_force_torque")


def whole_body_contact(cfg) -> None:
    """Let the Go2 collide with itself and measure contact forces across its whole body."""
    solver = cfg.sim.physics.newton_mjwarp.solver_cfg
    solver.njmax, solver.nconmax = NJMAX, NCONMAX

    # The Go2 asset config is shared. Copy its nested objects too so changes
    # to collisions and motor gains stay local to this environment.
    robot = copy.deepcopy(cfg.scene.robot)

    # Replace only the Newton settings. Self-collision lets a leg hit
    # the trunk as the robot rolls over.
    robot.spawn.articulation_props = [
        NewtonArticulationCfg(self_collision_enabled=True) if isinstance(p, NewtonArticulationCfg) else p
        for p in robot.spawn.articulation_props]
    cfg.scene.robot = robot

    # Measure contact forces on all bodies (.*) in each parallel environment
    # ({ENV_REGEX_NS}). The settings above control the collisions themselves.
    cfg.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/.*"


#

@configclass
class Go2SettleCfg(UnitreeGo2FlatEnvCfg):
    """Let the Go2 fall and come to rest so we can save its pose for later recovery attempts."""

    # With limp=True, the joints yield easily under the robot's weight.
    limp: bool = True

    def __post_init__(self):
        super().__post_init__()
        whole_body_contact(self)

        # The script controls the rollout length (2.5 s for a synthetic fall).
        # A long timeout prevents automatic resets during measurement.
        self.episode_length_s = 1e4
        # The walking task ends when the trunk hits the ground. Keep simulating
        # after impact so the robot can settle.
        self.terminations.base_contact = None

        # The script sets the initial pose and velocity. Disable pushes, mass
        # and center-of-mass changes, and the walking task's reset events.
        # For example, setting 'reset_base' here means self.events.reset_base = None.
        for name in WALKING_EVENTS + ("reset_base", "reset_robot_joints"):
            setattr(self.events, name, None)

        if self.limp:
            # Stiffness (Kp) pulls the joint toward its target angle. Damping (Kd)
            # resists motion. Both gains stay low but nonzero, so the motors can
            # still exert some torque.
            self.scene.robot.actuators["base_legs"].stiffness = 1.0
            self.scene.robot.actuators["base_legs"].damping = 0.1


@configclass
class Go2StandCfg(Go2SettleCfg):
    """Keep the normal motor gains so we can measure how the Go2 stands on all four feet."""

    # Inherit Go2SettleCfg.__post_init__ but skip the gain reduction.
    # The script sets the initial standing pose.
    limp: bool = False


# =============================================================================== getup task
from isaaclab.envs import mdp as base_mdp  # noqa: E402
from isaaclab.managers import EventTermCfg as EventTerm  # noqa: E402
from isaaclab.managers import ObservationGroupCfg as ObsGroup  # noqa: E402
from isaaclab.managers import ObservationTermCfg as ObsTerm  # noqa: E402
from isaaclab.managers import RewardTermCfg as RewTerm  # noqa: E402
from isaaclab.managers import SceneEntityCfg  # noqa: E402
from isaaclab.managers import TerminationTermCfg as DoneTerm  # noqa: E402
from isaaclab.utils.noise import UniformNoiseCfg as Unoise  # noqa: E402

from getup import mdp  # noqa: E402
from getup.success import load_task  # noqa: E402

TASK = load_task()
FEET = SceneEntityCfg("contact_forces", body_names=".*_foot")
ALL_BODIES = SceneEntityCfg("contact_forces", body_names=".*")
TRUNK = SceneEntityCfg("contact_forces", body_names=["base", "Head_upper", "Head_lower"])
H_BACK, H_STAND = 0.057, 0.270      # median settled height on the back / standing reference (P3.1)


@configclass
class GetupObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """On-board sensors only (IMU angular rate and gravity, joint encoders), with the noise
        levels of Isaac Lab's Go2 walking task.  No base linear velocity, no height."""

        base_ang_vel = ObsTerm(func=base_mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=base_mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        joint_pos = ObsTerm(func=base_mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=base_mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=base_mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Privileged: the policy observations without noise, plus what the simulator knows and the
        robot does not: base linear velocity, base height, contact force on every body."""

        base_ang_vel = ObsTerm(func=base_mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=base_mdp.projected_gravity)
        joint_pos = ObsTerm(func=base_mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=base_mdp.joint_vel_rel)
        actions = ObsTerm(func=base_mdp.last_action)
        base_lin_vel = ObsTerm(func=base_mdp.base_lin_vel)
        base_height = ObsTerm(func=mdp.base_height_obs)
        contact_forces = ObsTerm(func=mdp.contact_force_obs, params={"sensor_cfg": ALL_BODIES})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class GetupRewardsCfg:
    # progress terms, each in [0, 1] per step
    upright = RewTerm(func=mdp.upright, weight=1.0)
    height = RewTerm(func=mdp.height_progress, weight=1.0, params={"h_low": H_BACK, "h_high": H_STAND})
    posture = RewTerm(func=mdp.posture_when_upright, weight=0.5, params={"std": 1.0})
    standing = RewTerm(func=mdp.standing_bonus, weight=2.0, params={"feet_cfg": FEET})
    # regularization
    torques = RewTerm(func=base_mdp.joint_torques_l2, weight=-2e-5)
    joint_acc = RewTerm(func=base_mdp.joint_acc_l2, weight=-2.5e-7)
    action_rate = RewTerm(func=base_mdp.action_rate_l2, weight=-0.01)
    joint_limits = RewTerm(func=base_mdp.joint_pos_limits, weight=-1.0)
    joint_overspeed = RewTerm(func=mdp.joint_speed_over_limit, weight=-0.1)
    trunk_impact = RewTerm(func=mdp.impact, weight=-0.5, params={"sensor_cfg": TRUNK, "threshold": 150.0})


@configclass
class GetupTerminationsCfg:
    time_out = DoneTerm(func=base_mdp.time_out, time_out=True)
    invalid = DoneTerm(func=mdp.thrown, params={"max_height": TASK["invalid_base_height_m"]})


@configclass
class NoCommandsCfg:
    pass


@configclass
class Go2GetupCfg(UnitreeGo2FlatEnvCfg):
    """Flat-ground recovery with the Go2 scene and DC motors from the walking task."""

    def __post_init__(self):
        # The parent configures walking-specific reward and observation terms.
        # Let it finish before replacing those managers with the getup versions.
        super().__post_init__()

        # Timing: four physics steps per action (200 Hz physics, 50 Hz control).
        self.sim.dt = 0.005
        self.decimation = 4
        self.sim.render_interval = self.decimation
        self.episode_length_s = TASK["episode_s"]

        # Scene: keep the flat terrain and enable contacts across the whole robot.
        whole_body_contact(self)
        self.scene.contact_forces.update_period = self.sim.dt

        # Actions: target angle = default angle + 0.5 * action.
        self.actions.joint_pos.scale = 0.5

        # Getup managers: no walking velocity command or terrain curriculum.
        self.observations = GetupObservationsCfg()
        self.rewards = GetupRewardsCfg()
        self.terminations = GetupTerminationsCfg()
        self.commands = NoCommandsCfg()
        self.curriculum = None

        # Events: keep mass and centre-of-mass randomization, replace walking resets.
        self.events.push_robot = None
        self.events.base_external_force_torque = None
        self.events.reset_base = None
        self.events.reset_robot_joints = None
        self.events.reset_pose = EventTerm(
            func=mdp.reset_mixed,
            mode="reset",
            params={
                "dataset": TASK["datasets"]["train"],
                "drop_share": 0.5,
                "drop_height": (0.35, 0.6),
            },
        )


@configclass
class Go2GetupEvalCfg(Go2GetupCfg):
    """Test environment shared by every policy (evaluation/evaluate.py):
    no mass / centre-of-mass randomization, no reset event (the evaluator writes the test pose of
    each environment), one long episode (the evaluator runs exactly episode_s); observation noise
    as in training."""

    def __post_init__(self):
        super().__post_init__()
        self.events.add_base_mass = None
        self.events.base_com = None
        self.events.reset_pose = None
        self.episode_length_s = 1e3


# =============================================================================== P3.7: domain randomization
# Written before any DR policy was trained (docs/dr_plan.md).  Every range covers the milder levels
# of the benchmark and leaves the harshest ones OUTSIDE training, so the benchmark also measures
# extrapolation: friction 0.1, +12 kg, torque 0.5 / 0.4, delay 4 steps are never seen in training.
DR = dict(friction=(0.15, 1.0), mass_add_kg=(-1.0, 8.0), torque_scale=(0.6, 1.0), delay_steps=(0, 3))


@configclass
class Go2GetupDRCfg(Go2GetupCfg):
    """Same task, reward and observations as Go2GetupCfg (reward v2), plus per-episode randomization of
    foot-ground friction, base mass, motor strength and action delay."""

    def __post_init__(self):

        super().__post_init__()
        from getup.actions import DelayedJointPositionActionCfg
        jp = self.actions.joint_pos
        self.actions.joint_pos = DelayedJointPositionActionCfg(
            asset_name=jp.asset_name, joint_names=jp.joint_names, scale=jp.scale,
            use_default_offset=jp.use_default_offset, delay_range=DR["delay_steps"])
        # the observed previous action is the one the joints received (as in the evaluator)
        for group in (self.observations.policy, self.observations.critic):
            group.actions = ObsTerm(func=mdp.last_applied_action)
        self.events.physics_material = EventTerm(func=mdp.set_terrain_friction, mode="startup",
                                                 params={"mu": DR["friction"][0]})
        self.events.robot_friction = EventTerm(func=mdp.randomize_friction, mode="reset",
                                               params={"mu_range": DR["friction"]})
        self.events.add_base_mass = EventTerm(
            func=base_mdp.randomize_rigid_body_mass, mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot", body_names="base"),
                    "mass_distribution_params": DR["mass_add_kg"], "operation": "add"})
        self.events.torque_scale = EventTerm(func=mdp.randomize_torque_scale, mode="reset",
                                             params={"scale_range": DR["torque_scale"]})


@configclass
class GetupGentleRewardsCfg(GetupRewardsCfg):
    """dr_gentle: the two penalties written for this task, 10x stronger (joint speed beyond the
    motor limit, trunk/head impacts above 150 N).  Everything else as reward v2."""

    def __post_init__(self):
        self.joint_overspeed.weight *= 10.0
        self.trunk_impact.weight *= 10.0


@configclass
class Go2GetupDRGentleCfg(Go2GetupDRCfg):
    def __post_init__(self):
        super().__post_init__()
        self.rewards = GetupGentleRewardsCfg()
