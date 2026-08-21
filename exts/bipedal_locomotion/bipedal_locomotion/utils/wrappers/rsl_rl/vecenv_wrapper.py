# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""VecEnv wrapper compatible with the local rsl_rl 2.x OnPolicyRunner (MLP encoder)."""

from __future__ import annotations

import gymnasium as gym
import torch
from rsl_rl.env import VecEnv

from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv


class RslRlMlpVecEnvWrapper(VecEnv):
    """Wrap Isaac Lab env for the custom rsl_rl OnPolicyRunner with observation history."""

    def __init__(self, env: ManagerBasedRLEnv | DirectRLEnv, clip_actions: float | None = None):
        if not isinstance(env.unwrapped, ManagerBasedRLEnv) and not isinstance(env.unwrapped, DirectRLEnv):
            raise ValueError(
                "The environment must be inherited from ManagerBasedRLEnv or DirectRLEnv. Environment type:"
                f" {type(env)}"
            )

        self.env = env
        self.clip_actions = clip_actions

        self.num_envs = self.unwrapped.num_envs
        self.device = self.unwrapped.device
        self.max_episode_length = self.unwrapped.max_episode_length

        if hasattr(self.unwrapped, "action_manager"):
            self.num_actions = self.unwrapped.action_manager.total_action_dim
        else:
            self.num_actions = gym.spaces.flatdim(self.unwrapped.single_action_space)

        self._modify_action_space()
        self.env.reset()

    @property
    def unwrapped(self) -> ManagerBasedRLEnv | DirectRLEnv:
        return self.env.unwrapped

    @property
    def cfg(self) -> object:
        return self.unwrapped.cfg

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self.unwrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor):
        self.unwrapped.episode_length_buf = value

    def seed(self, seed: int = -1) -> int:
        return self.unwrapped.seed(seed)

    def get_observations(self) -> tuple[torch.Tensor, dict]:
        obs_dict = self._compute_observations()
        return obs_dict["policy"], self._build_extras(obs_dict)

    def reset(self) -> tuple[torch.Tensor, dict]:
        obs_dict, extras = self.env.reset()
        return obs_dict["policy"], self._build_extras(obs_dict, extras)

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)

        obs_dict, rew, terminated, truncated, extras = self.env.step(actions)
        dones = (terminated | truncated).to(dtype=torch.long)

        if not self.unwrapped.cfg.is_finite_horizon:
            extras["time_outs"] = truncated

        infos = dict(extras)
        infos["observations"] = self._extract_obs_groups(obs_dict)
        return obs_dict["policy"], rew, dones, infos

    def close(self):
        return self.env.close()

    def _compute_observations(self) -> dict[str, torch.Tensor]:
        if hasattr(self.unwrapped, "observation_manager"):
            return self.unwrapped.observation_manager.compute()
        return self.unwrapped._get_observations()

    @staticmethod
    def _extract_obs_groups(obs_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            "obsHistory": obs_dict["obsHistory"],
            "critic": obs_dict["critic"],
            "commands": obs_dict["commands"],
        }

    def _build_extras(self, obs_dict: dict[str, torch.Tensor], extras: dict | None = None) -> dict:
        result = dict(extras) if extras is not None else {}
        result["observations"] = self._extract_obs_groups(obs_dict)
        return result

    def _modify_action_space(self):
        if self.clip_actions is None:
            return

        self.env.unwrapped.single_action_space = gym.spaces.Box(
            low=-self.clip_actions, high=self.clip_actions, shape=(self.num_actions,)
        )
        self.env.unwrapped.action_space = gym.vector.utils.batch_space(
            self.env.unwrapped.single_action_space, self.num_envs
        )
