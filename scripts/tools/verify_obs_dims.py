"""Verify observation dimensions for pointfoot env with current USD."""

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _path in (_PROJECT_ROOT / "exts" / "bipedal_locomotion", _PROJECT_ROOT / "rsl_rl"):
    _path_str = str(_path)
    if _path_str in sys.path:
        sys.path.remove(_path_str)
    sys.path.insert(0, _path_str)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="Isaac-SLDASM-Blind-Flat-v0")
parser.add_argument("--num_envs", type=int, default=4)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import bipedal_locomotion.tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg


def print_obs_group(obs_mgr, group_name: str):
    group = obs_mgr._group_obs_term_cfgs[group_name]
    obs = obs_mgr.compute_group(group_name)
    print(f"\n=== {group_name} (total dim={obs.shape[-1]}) ===")
    offset = 0
    for term_name, term_cfg in zip(obs_mgr._group_obs_term_names[group_name], group):
        term_obs = obs_mgr._compute_term(group_name, term_name)
        dim = term_obs.shape[-1]
        scale = getattr(term_cfg, "scale", None)
        print(f"  {term_name:28s} dim={dim:4d}  scale={scale}")
        offset += dim
    print(f"  (sum check: {offset})")


def main():
    env_cfg = parse_env_cfg(args_cli.task, num_envs=args_cli.num_envs, use_fabric=True)
    env = gym.make(args_cli.task, cfg=env_cfg)

    robot = env.unwrapped.scene["robot"]
    contact = env.unwrapped.scene.sensors.get("contact_forces", None)

    print("\n" + "=" * 70)
    print("ROBOT ASSET")
    print("=" * 70)
    print(f"USD path: {robot.cfg.spawn.usd_path}")
    print(f"num_bodies: {robot.num_bodies}")
    print(f"body_names: {robot.body_names}")
    print(f"num_joints (DOF): {robot.num_joints}")
    print(f"joint_names: {robot.joint_names}")

    if contact is not None:
        print(f"\ncontact sensor bodies ({len(contact.body_names)}): {contact.body_names}")

    obs_mgr = env.unwrapped.observation_manager
    print("\n" + "=" * 70)
    print("OBSERVATION GROUPS")
    print("=" * 70)
    for group_name in obs_mgr.active_terms.keys():
        print_obs_group(obs_mgr, group_name)

    # privileged term breakdown for critic
    print("\n" + "=" * 70)
    print("EXPECTED DEPLOY POLICY OBS (30 if 6-DOF unchanged)")
    print("=" * 70)
    policy = obs_mgr.compute_group("policy")
    print(f"policy shape: {tuple(policy.shape)}")
    expected = 3 + 3 + 6 + 6 + 6 + 2 + 4
    print(f"expected single-step policy dim: {expected} (match={policy.shape[-1] == expected})")

    obs_history = obs_mgr.compute_group("obsHistory")
    print(f"obsHistory shape: {tuple(obs_history.shape)}")
    print(f"expected obsHistory per-env: (history={obs_history.shape[1]}, dim={obs_history.shape[2]})")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
