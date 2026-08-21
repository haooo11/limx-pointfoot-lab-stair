import gymnasium as gym

from bipedal_locomotion.tasks.locomotion.agents.limx_rsl_rl_ppo_cfg import (
    PF_TRON1AFlatPPORunnerCfg,
    PF_TRON1ARoughPPORunnerCfg,
    PF_TRON1AStairPPORunnerCfg,
)

from . import limx_pointfoot_env_cfg

limx_pf_blind_flat_runner_cfg = PF_TRON1AFlatPPORunnerCfg()
limx_pf_rough_runner_cfg = PF_TRON1ARoughPPORunnerCfg()
limx_pf_stair_runner_cfg = PF_TRON1AStairPPORunnerCfg()

############################
# PF Blind Flat Environment
############################
gym.register(
    id="Isaac-SLDASM-Blind-Flat-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": limx_pointfoot_env_cfg.PFBlindFlatEnvCfg,
        "rsl_rl_cfg_entry_point": limx_pf_blind_flat_runner_cfg,
    },
)

gym.register(
    id="Isaac-SLDASM-Blind-Flat-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": limx_pointfoot_env_cfg.PFBlindFlatEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": limx_pf_blind_flat_runner_cfg,
    },
)

#############################
# PF Blind Rough Terrain Environment
#############################
gym.register(
    id="Isaac-SLDASM-Blind-Rough-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": limx_pointfoot_env_cfg.PFRoughTerrainEnvCfg,
        "rsl_rl_cfg_entry_point": limx_pf_rough_runner_cfg,
    },
)

gym.register(
    id="Isaac-SLDASM-Blind-Rough-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": limx_pointfoot_env_cfg.PFRoughTerrainEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": limx_pf_rough_runner_cfg,
    },
)

#############################
# PF Stair Training Environment
#############################
gym.register(
    id="Isaac-SLDASM-Blind-Stair-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": limx_pointfoot_env_cfg.PFStairTrainingEnvCfg,
        "rsl_rl_cfg_entry_point": limx_pf_stair_runner_cfg,
    },
)

gym.register(
    id="Isaac-SLDASM-Blind-Stair-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": limx_pointfoot_env_cfg.PFStairTrainingEnvCfg_PLAY,
        "rsl_rl_cfg_entry_point": limx_pf_stair_runner_cfg,
    },
)
