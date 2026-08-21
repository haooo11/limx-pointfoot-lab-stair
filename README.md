# TRON1 Pointfoot Locomotion (Isaac Lab)

基于 [Isaac Lab](https://github.com/isaac-sim/IsaacLab) 的点足双足机器人强化学习训练框架。  
支持 **平地 → 复杂地形 → 楼梯** 三阶段递进训练（盲视，无高度图）。

当前机器人模型：`PF_P441C2`（USD 位于 `exts/bipedal_locomotion/bipedal_locomotion/assets/usd/PF_P441C2/`）

---

## 环境准备

**依赖**：Isaac Lab（Isaac Sim 4.5+）、Python 3.10+、CUDA

```bash
conda activate isaaclab
cd tron1-rl-isaaclab-20.04

python -m pip install -e exts/bipedal_locomotion
cd rsl_rl && python -m pip install -e . && cd ..
```

---

## 可用任务

| 阶段 | 训练 Task | 演示 Task |
|------|-----------|-----------|
| 平地 | `Isaac-SLDASM-Blind-Flat-v0` | `Isaac-SLDASM-Blind-Flat-Play-v0` |
| 复杂地形 | `Isaac-SLDASM-Blind-Rough-v0` | `Isaac-SLDASM-Blind-Rough-Play-v0` |
| 楼梯 | `Isaac-SLDASM-Blind-Stair-v0` | `Isaac-SLDASM-Blind-Stair-Play-v0` |

---

## 训练流程

### 阶段 1：平地（从零）

```bash
python scripts/rsl_rl/train.py \
  --task Isaac-SLDASM-Blind-Flat-v0 \
  --headless --num_envs 2048
```

默认 5000 iter，日志目录：`logs/rsl_rl/PF_SLDASM_flat/`

### 阶段 2：复杂地形（续训平地 checkpoint）

```bash
python scripts/rsl_rl/train.py \
  --task Isaac-SLDASM-Blind-Rough-v0 \
  --headless --num_envs 2048 \
  --resume True \
  --checkpoint_path logs/rsl_rl/PF_SLDASM_flat/<run>/model_XXXX.pt
```

建议训练至 ~8500 iter。

### 阶段 3：楼梯（续训 rough checkpoint）

```bash
python scripts/rsl_rl/train.py \
  --task Isaac-SLDASM-Blind-Stair-v0 \
  --headless --num_envs 2048 \
  --max_iterations 8500 \
  --resume True \
  --checkpoint_path logs/rsl_rl/PF_SLDASM_rough/<run>/model_8500.pt
```

楼梯任务使用固定学习率 `3e-4`（见 `limx_rsl_rl_ppo_cfg.py`），避免续训时 LR 被 adaptive 压死。

---

## 演示 / 回放

```bash
python scripts/rsl_rl/play.py \
  --task Isaac-SLDASM-Blind-Stair-Play-v0 \
  --checkpoint logs/rsl_rl/PF_SLDASM_stair/<run>/model_XXXX.pt
```

去掉 `--headless` 可看到渲染；加 `--video` 可录制视频。

---

## 关键配置文件

| 文件 | 说明 |
|------|------|
| `exts/.../robots/limx_pointfoot_env_cfg.py` | 三阶段环境 + 奖励权重 |
| `exts/.../cfg/PF/terrains_cfg.py` | 地形生成（rough / stair） |
| `exts/.../mdp/curriculums.py` | 楼梯课程 `terrain_levels_stairs` |
| `exts/.../agents/limx_rsl_rl_ppo_cfg.py` | PPO 超参（LR、迭代数、网络） |
| `exts/.../assets/config/pointfoot_cfg.py` | 机器人 USD 与执行器参数 |
| `rsl_rl/rsl_rl/runner/on_policy_runner.py` | checkpoint 保存逻辑 |

平地奖励调参说明见：`exts/.../robots/PFBlindFlat_rewards.md`

---

## 可视化

```bash
tensorboard --logdir logs/rsl_rl
```

---

## 项目结构

```
├── exts/bipedal_locomotion/   # Isaac Lab 扩展（环境、奖励、地形）
├── rsl_rl/                      # 修改版 RSL-RL（含 MLP encoder）
├── scripts/rsl_rl/              # train.py / play.py
├── media/                       # 演示 GIF
└── logs/                        # 训练日志（gitignore，不入库）
```

---

## License

Apache License 2.0 — 见 [LICENCE](LICENCE)
