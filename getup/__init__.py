"""Go2 getup tasks.  Importing this package registers them; for Isaac Lab's command-line tools
pass ``--external_callback getup.register``."""
import gymnasium as gym

TASKS = {
    # name               env config class   runner config class
    "Getup-Go2-Settle": ("Go2SettleCfg", None),
    "Getup-Go2-Stand": ("Go2StandCfg", None),
    "Getup-Go2-Priv": ("Go2GetupCfg", "GetupPrivPPORunnerCfg"),
    "Getup-Go2-Sym": ("Go2GetupCfg", "GetupSymPPORunnerCfg"),
    "Getup-Go2-DR": ("Go2GetupDRCfg", "GetupDRPPORunnerCfg"),
    "Getup-Go2-DRGentle": ("Go2GetupDRGentleCfg", "GetupDRGentlePPORunnerCfg"),
    "Getup-Go2-Eval": ("Go2GetupEvalCfg", "GetupPrivPPORunnerCfg"),
}


def register() -> None:
    for name, (env_cls, agent_cls) in TASKS.items():
        if name in gym.registry:
            continue
        kwargs = {"env_cfg_entry_point": f"{__name__}.env_cfg:{env_cls}"}
        if agent_cls:
            kwargs |= {"rsl_rl_cfg_entry_point": f"{__name__}.agent_cfg:{agent_cls}", "default_agent": "rsl_rl"}
        gym.register(id=name, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs=kwargs)


register()
