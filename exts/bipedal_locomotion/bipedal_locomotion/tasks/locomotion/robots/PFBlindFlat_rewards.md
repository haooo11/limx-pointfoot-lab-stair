# 平地地形专项训练说明

**流程**：平地（flat）→ 复杂地形（rough）→ 楼梯（stair）。平地从零训起，再 `--resume` 续到 rough / stair。

任务：`Isaac-SLDASM-Blind-Flat-v0`  
配置：`limx_pointfoot_env_cfg.py` → `PFBlindFlatEnvCfg`（继承 `PFBaseEnvCfg` → `RewardsCfg`）  
约定：惩罚越负越狠；奖励越大越想要。平地**没有** `pen_flight` / `rew_single_stance`（rough 才有）。

---

## 一、常见手感

| 现象 | 优先调 |
|---|---|
| 跟不住速 / 转向钝 | `rew_*_precise`（已 5.0，先查别的） |
| 死磕跟速、乱晃 | 略降 precise；或加 `pen_flat_orientation` |
| 砸地 | `foot_landing_vel` 更负 |
| 拖地 | `pen_feet_regulation` 更负 |
| 上下蹦 | `pen_lin_vel_z` 更负（真正反齐跳靠 rough 的 `pen_flight`） |
| 跪地蹭地 | `pen_undesired_contacts` |
| 蹲/飘 | `pen_base_height`（平地保持 -2.0） |
| 并腿内八 | `pen_feet_lateral` / `pen_feet_cross` |
| 慢走两脚前后挤 | `pen_feet_alignment_x` |
| 动作抖 | `pen_action_smoothness` / `pen_action_rate` |

---

## 二、flat 显式改的项（相对 RewardsCfg）

| 项 | 默认 | flat | 含义 |
|---|---:|---:|---|
| `rew_lin_vel_xy_precise` | 2.0 | **5.0** | 精确跟平面速度 |
| `rew_ang_vel_z_precise` | 1.5 | **5.0** | 精确跟转向 |
| `pen_action_smoothness` | -0.01 | **-0.05** | 动作别抖 |

意图：平地先把**跟指令 + 平滑**练稳，再进 rough。

---

## 三、从 PFBase 继承（flat 未再改）

| 项 | 权重 | 一句话 |
|---|---:|---|
| `pen_feet_distance` | -25.0 | 两脚 XY 间距别太近（min=0.19） |
| `pen_feet_lateral` | -5.0 | 左右开度别不够（min=0.20），专治并腿 |
| `pen_feet_cross` | -5.0 | 别交叉腿 |
| `pen_abad_pos` | 0.0 | 已关，宽度交给 lateral |
| `rew_leg_symmetry` | 0.5 | 左右脚对称 |
| `pen_base_height` | -2.0 | 锁站立高度 0.75 m（楼梯会关掉） |
| `pen_feet_alignment_x` | -2.0 | 慢走时两脚别前后挤一起 |

---

## 四、其余继承项（flat 生效权重）

| 项 | 权重 | 项 | 权重 |
|---|---:|---|---:|
| `keep_balance` | 1.0 | `pen_flat_orientation` | -2.0 |
| `rew_lin_vel_xy` | 1.0 | `pen_feet_regulation` | -0.1 |
| `rew_ang_vel_z` | 0.5 | `foot_landing_vel` | -0.5 |
| `rew_base_stability` | 0.0 | `pen_undesired_contacts` | -0.5 |
| `test_gait_reward` | 1.0 | `pen_action_rate` | -0.03 |
| `pen_lin_vel_z` | -0.5 | `pen_joint_pos_limits` | -1.0 |
| `pen_ang_vel_xy` | -0.05 | `pen_joint_*` 等极小项 | 一般不动 |

---

## 五、相对 rough 缺什么

| 项 | flat | rough |
|---|---|---:|
| `pen_flight` | 无 | -2.5 |
| `rew_single_stance` | 无 | 1.5 |
| `test_gait_reward` | 1.0 | 2.5 |
| `pen_lin_vel_z` | -0.5 | -1.5 |
| `pen_flat_orientation` | -2.0 | -10.0 |
| `pen_feet_regulation` | -0.1 | -1.0 |
| `foot_landing_vel` | -0.5 | -1.0 |
| `pen_undesired_contacts` | -0.5 | -1.5 |
