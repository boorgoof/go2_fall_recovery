"""PPO (rsl_rl) settings: Isaac Lab's flat Go2 runner as the starting point.

``priv``: the critic reads the privileged observation group; ``sym``: actor and critic read the
same on-board observations (the ablation)."""
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg import UnitreeGo2FlatPPORunnerCfg


@configclass
class GetupPrivPPORunnerCfg(UnitreeGo2FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "getup_go2_priv"
        self.max_iterations = 2500
        self.obs_groups = {"actor": ["policy"], "critic": ["critic"]}
        self.actor.hidden_dims = [256, 128, 128]
        self.critic.hidden_dims = [256, 128, 128]
        self.clip_actions = 6.0            # with action scale 0.5: targets within +-3 rad of default


@configclass
class GetupSymPPORunnerCfg(GetupPrivPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "getup_go2_sym"
        self.obs_groups = {"actor": ["policy"], "critic": ["policy"]}


@configclass
class GetupDRPPORunnerCfg(GetupPrivPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "getup_go2_dr"


@configclass
class GetupDRGentlePPORunnerCfg(GetupPrivPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "getup_go2_dr_gentle"
