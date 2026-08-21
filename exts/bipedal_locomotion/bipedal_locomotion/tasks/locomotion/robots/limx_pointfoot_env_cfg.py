from isaaclab.utils import configclass

from bipedal_locomotion.assets.config.pointfoot_cfg import POINTFOOT_CFG
from bipedal_locomotion.tasks.locomotion.cfg.PF.limx_base_env_cfg import PFEnvCfg
from bipedal_locomotion.tasks.locomotion.cfg.PF.terrains_cfg import (
    BLIND_ROUGH_TERRAINS_CFG,
    BLIND_ROUGH_TERRAINS_PLAY_CFG,
    STAIRS_TERRAINS_CFG,
    STAIRS_TERRAINS_PLAY_CFG,
)
from bipedal_locomotion.tasks.locomotion import mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg


######################
# 双足机器人基础环境 / Pointfoot Base Environment
######################


@configclass
class PFBaseEnvCfg(PFEnvCfg):
    """双足机器人基础环境配置 - 所有变体的共同基础 / Base environment configuration for pointfoot robot - common foundation for all variants"""

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = POINTFOOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.init_state.joint_pos = {
            "abad_L_Joint": 0.0,
            "abad_R_Joint": 0.0,
            "hip_L_Joint": 0.0,
            "hip_R_Joint": 0.0,
            "knee_L_Joint": 0.0,
            "knee_R_Joint": 0.0,
        }
        # TRON1A zero-pose standing height ~0.81 m; slight crouch target.
        self.rewards.pen_base_height.params["target_height"] = 0.65
        self.rewards.pen_base_height.weight = -6.0
        # TRON1A zero-pose foot spacing ~0.21 m.
        # feet_distance is XY-norm (stride can satisfy it while still adducted).
        self.rewards.pen_feet_distance.params["min_feet_distance"] = 0.18
        self.rewards.pen_feet_distance.weight = -10.0
        # 真正防并脚/内收：机体坐标 y_L - y_R（不受前后步长影响）
        # min must be below natural ~0.21, otherwise standing is always punished.
        self.rewards.pen_feet_lateral.params["min_lateral_distance"] = 0.18
        self.rewards.pen_feet_lateral.weight = -5.0
        self.rewards.pen_feet_cross.weight = -5.0
        # abad→0 会惩罚外展，与开腿冲突；宽度交给 lateral，这里关掉。
        self.rewards.pen_abad_pos.weight = 0.0
        # Tighten reset joint scaling around nominal standing pose (base default: 0.5~1.5).
        self.events.reset_robot_joints.params["position_range"] = (0.85, 1.15)
        # Reward symmetric left/right foot lateral placement in body frame.
        self.rewards.rew_leg_symmetry = RewTerm(
            func=mdp.leg_symmetry,
            weight=0.5,
            params={
                "std": 0.05,
                "asset_cfg": SceneEntityCfg("robot", body_names=["foot_.*"]),
            },
        )
        self.events.add_base_mass.params["asset_cfg"].body_names = "base_Link"
        self.events.add_base_mass.params["mass_distribution_params"] = (-1.0, 2.0)
        self.terminations.base_contact.params["sensor_cfg"].body_names = "base_Link"
        self.viewer.origin_type = "env"

        # 盲视模式：不启用高度图，保持与原始 obs 一致
        self.scene.height_scanner = None
        self.observations.critic.heights = None


@configclass
class PFBaseEnvCfg_PLAY(PFBaseEnvCfg):
    """双足机器人基础测试环境配置 / Base play environment configuration for policy evaluation"""

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.add_base_mass = None


############################
# 盲视平地环境 / Blind Flat Environment
############################


@configclass
class PFBlindFlatEnvCfg(PFBaseEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.curriculum.terrain_levels = None

        # Softer tracking + stronger smoothness to reduce action jitter on flat.
        self.rewards.rew_lin_vel_xy_precise.weight = 3.5
        self.rewards.rew_ang_vel_z_precise.weight = 3.5
        self.rewards.pen_action_smoothness.weight = -0.1
        self.rewards.pen_action_rate.weight = -0.08

        # Anti-hop（与 Rough 同款）：罚双脚腾空、奖单脚支撑；平地 base 默认没有这两项。
        self.rewards.pen_lin_vel_z.weight = -1.5
        self.rewards.pen_flight = RewTerm(
            func=mdp.no_contact,
            weight=-2.5,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names="foot_.*"),
            },
        )
        self.rewards.rew_single_stance = RewTerm(
            func=mdp.no_fly,
            weight=1.5,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names="foot_.*"),
                "threshold": 1.0,
            },
        )
        self.rewards.test_gait_reward.weight = 2.5

        self.events.robot_physics_material.params["static_friction_range"] = (0.7, 1.2)
        self.events.robot_physics_material.params["dynamic_friction_range"] = (0.6, 0.9)

        # 防推：基类 probability=0.001 几乎不起作用；平地用温和外力练恢复。
        # ±40 N / ±5 N·m 约对 ~15–20 kg 机身，比旧 ±80 N 温和，避免僵蹲。
        self.events.push_robot = EventTerm(
            func=mdp.apply_external_force_torque_stochastic,
            mode="interval",
            interval_range_s=(6.0, 8.0),
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="base_Link"),
                "force_range": {"x": (-40.0, 40.0), "y": (-40.0, 40.0), "z": (0.0, 0.0)},
                "torque_range": {"x": (-5.0, 5.0), "y": (-5.0, 5.0), "z": (0.0, 0.0)},
                "probability": 1.0,
            },
        )


@configclass
class PFBlindFlatEnvCfg_PLAY(PFBaseEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()

        self.curriculum.terrain_levels = None
        self.commands.base_velocity.resampling_time_range = (5.0, 8.0)


#############################
# 复杂地形环境 / Blind Rough Terrain Environment
#############################


@configclass
class PFRoughTerrainEnvCfg(PFBaseEnvCfg):
    """复杂地形训练：波浪/格子/粗糙地面，不含楼梯。"""

    def __post_init__(self):
        super().__post_init__()

        self.scene.env_spacing = 3.0 #机器人间距
        self.scene.num_envs = 2048

        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = BLIND_ROUGH_TERRAINS_CFG
        self.curriculum.terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)
        self.rewards.rew_lin_vel_xy_precise.weight = 5.0
        self.rewards.rew_ang_vel_z_precise.weight = 5.0
        self.rewards.pen_action_smoothness.weight = -0.05
        # Must match succeed_in_sim (model_8500): forward-only. (0.5, 0.5) is NOT
        # a range — it forces constant vy/wz and makes any resumed policy tip over.
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.5, 0.5)

        # self.events.push_robot = EventTerm(
        #     func=mdp.apply_external_force_torque_stochastic,
        #     mode="interval",
        #     interval_range_s=(4.0, 8.0),
        #     params={
        #         "asset_cfg": SceneEntityCfg("robot", body_names="base_Link"),
        #         # ±80 N on ~19 kg is too violent and trains a stiff crouch.
        #         "force_range": {"x": (-40.0, 40.0), "y": (-40.0, 40.0), "z": (0.0, 0.0)},
        #         "torque_range": {"x": (-5.0, 5.0), "y": (-5.0, 5.0), "z": (0.0, 0.0)},
        #         "probability": 1.0,
        #     },
        # )
#ad
        self.rewards.rew_lin_vel_xy_precise.weight = 5.0
        self.rewards.rew_ang_vel_z_precise.weight = 3.2
        # flat_orientation_l2 is an error term: keep only the penalty, do not reward tilt.
        self.rewards.rew_base_stability.weight = 0.0
        self.rewards.keep_balance.weight = 1.0
        # Softer than -10: hard height/tilt lock trains stiff crouch then hop to move.
        self.rewards.pen_base_height.weight = 0.0
        self.rewards.pen_flat_orientation.weight = -10.0
        self.rewards.pen_feet_regulation.weight = -1.0
        self.rewards.foot_landing_vel.weight = -1.0  # was -2: less fear of swing foot
        self.rewards.pen_undesired_contacts.weight = -1.5
        self.rewards.pen_joint_torque.weight = -0.00008
        self.rewards.pen_action_smoothness.weight = -0.05  # was -0.1: allow faster lift
        self.rewards.pen_ang_vel_xy.weight = -0.1
        # Anti-hop: punish bounce + both-feet flight; reward single-stance transfer.
        self.rewards.pen_lin_vel_z.weight = -1.5
        self.rewards.pen_flight = RewTerm(
            func=mdp.no_contact,
            weight=-2.5,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names="foot_.*"),
            },
        )
        self.rewards.rew_single_stance = RewTerm(
            func=mdp.no_fly,
            weight=1.5,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names="foot_.*"),
                "threshold": 1.0,
            },
        )
        # Stronger gait force/vel matching so L/R phases matter more than a synchronized hop.
        self.rewards.test_gait_reward.weight = 2.5
        self.rewards.test_gait_reward.params["gait_vel_sigma"] = 0.2
        self.rewards.test_gait_reward.params["gait_force_sigma"] = 20.0


@configclass
class PFRoughTerrainEnvCfg_PLAY(PFRoughTerrainEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.add_base_mass = None
        self.scene.terrain.max_init_terrain_level = None
        self.scene.terrain.terrain_generator = BLIND_ROUGH_TERRAINS_PLAY_CFG


#############################
# 楼梯专项训练环境 / Stair Training Environment
#############################


@configclass
class PFStairTrainingEnvCfg(PFRoughTerrainEnvCfg):
    """从复杂地形续训爬楼梯：地形覆盖到 15 cm，并放宽抬腿相关项。"""

    def __post_init__(self):
        super().__post_init__() # super() 继承 rough 已经有了的参数，后续不必再写一遍

        # 地形切换（非奖励参数）；奖励项/params 全部继承 rough
        self.scene.num_envs = 256
        self.scene.terrain.terrain_generator = STAIRS_TERRAINS_CFG
        self.scene.terrain.terrain_generator.difficulty_range = (0.0, 1.0)
        self.curriculum.terrain_levels = CurrTerm(
            func=mdp.terrain_levels_stairs,
            # Slower promote: 15cm + μ=0.8 is hard; avoid rushing to top rows.
            params={"move_up_fraction": 0.18},
        )
        self.scene.terrain.physics_material.static_friction = 0.8
        self.scene.terrain.physics_material.dynamic_friction = 0.8
        # Chassis or hip hitting ground/stairs kills. Foot/ankle scrape OK.
        self.terminations.base_contact.params["sensor_cfg"].body_names = [
            "base_Link",
            "hip_.*",
        ]
        self.terminations.base_contact.params["threshold"] = 1.0
        # Keep command distro identical to rough checkpoint used for resume.
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.5, 0.5)
        # 15 cm step needs swing clearance > step height (deploy was 0.18, too tight).
        self.commands.gait_command.ranges.swing_height = (0.18, 0.28)

        # ---- 权重：少逼赶速，多允许抬腿跨 15 cm ----
        # Stair-only: lock base to zero-pose kinematic height (~0.65 m). Blind (no scanner) → absolute world z.
        self.rewards.pen_base_height.params["target_height"] = 0.65
        self.rewards.pen_base_height.weight = 0.0
        # 爬阶需要更多俯仰才能够到下一阶
        self.rewards.pen_flat_orientation.weight = -5.0
        # 放宽近地脚速惩罚，便于抬腿过阶
        self.rewards.pen_feet_regulation.weight = -0.2
        # 降低足间距惩罚强度（不改 min_feet_distance）
        self.rewards.pen_feet_distance.weight = -5.0
        # 爬阶时垂直速度更自然，略减
        self.rewards.pen_lin_vel_z.weight = -1.0
        # 步态与抬腿略有冲突，略降（不改 gait_sigma）
        self.rewards.test_gait_reward.weight = 1.5
        # Soften tracking so policy lifts clear before chasing speed on tall steps.
        self.rewards.rew_lin_vel_xy_precise.weight = 3.0
        self.rewards.rew_lin_vel_xy.weight = 0.0
        self.rewards.rew_ang_vel_z_precise.weight = 2.0
        self.rewards.pen_undesired_contacts.weight = -1.5
        self.rewards.foot_landing_vel.weight = -1.0
        # Soften vs NaN: tall/slippery stairs make action thrash → reward explode.
        self.rewards.pen_action_rate.weight = -0.01
        self.rewards.pen_action_smoothness.weight = -0.01
        # pen_flight / rew_single_stance / gait params：完全沿用 rough

        self.sim.physx.gpu_max_rigid_patch_count = 10 * 1024 * 1024
        self.sim.physx.gpu_found_lost_pairs_capacity = 10 * 1024 * 1024
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 10 * 1024 * 1024
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 10 * 1024 * 1024


@configclass
class PFStairTrainingEnvCfg_PLAY(PFStairTrainingEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 32
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.add_base_mass = None
        self.scene.terrain.max_init_terrain_level = None
        self.scene.terrain.terrain_generator = STAIRS_TERRAINS_PLAY_CFG
