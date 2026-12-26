"""Independent v1.4 task configuration; v1.3 entry points remain unchanged."""
import math
from pathlib import Path
import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.assets import AssetBaseCfg, ArticulationCfg
from x2_style_mimic.assets.x2_ultra_v140_cfg import X2_ULTRA_V140_CFG as X2_ULTRA_CFG
from x2_style_mimic.utils.command_gate import COMMAND_GATE_START, COMMAND_GATE_END
from .mdp.joint_dynamics import randomize_joint_dynamics
from .mdp.locomotion import locomotion as loco_mdp
from .mdp.locomotion.standing_push import standing_push_failure
from .mdp.getup import goal_mode as goal_mdp, specialist
from .mdp.getup.getup_progress import GetUpProgress

from isaaclab.utils.configclass import configclass
from isaaclab_physx.physics.physx_manager_cfg import PhysxCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.managers import (
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    TerminationTermCfg as DoneTerm,
    EventTermCfg as EventTerm,
    RewardTermCfg as RewTerm,
    SceneEntityCfg,
)
from isaaclab.envs import mdp as isaac_mdp
from isaaclab.utils.noise import UniformNoiseCfg

from . import mdp
from .mdp.rewards import (
    ActionSecondDifferencePenalty,
    joint_target_limit_penalty,
    joint_torque_limit_penalty,
)
from .mdp import getup as getup_mdp
from .mdp.amp import (
    AMP_KEY_BODY_NAMES,
    amp_observation,
    critic_body_geometry,
    critic_root_height,
)
from .mdp.actions_cfg import LimitedJointPositionActionCfg
from .joint_names import POLICY_JOINT_NAMES
from .mdp.self_contact_cfg import SelfContactSensorCfg

PROJECT_DIR = Path(__file__).resolve().parents[6]
# 普通起身出生使用 6 条。旧 139_17 和镜像以零权重保留倒地库索引。
MOTION_MANIFEST = (
    PROJECT_DIR / "data" / "motions" / "x2_v140_proxy" / "motions_birth.json"
)
# AMP 和 Walk 专项读取这份清单，含新版 CMU139_17。AMP 还按 amp_pools.json 分池。
AMP_MOTION_MANIFEST = (
    PROJECT_DIR / "data" / "motions" / "x2_v140_proxy" / "motions_locomotion.json"
)
_ROBOT_PATH = "{ENV_REGEX_NS}/Robot/Geometry/pelvis"
_TORSO_PATH = _ROBOT_PATH + "/waist_yaw_link/waist_pitch_link/torso_link"
_GROUND_PATH = "/World/ground/GroundPlane/CollisionPlane"


_DECIMATION = 10
# 最新三个控制采样点位于子步历史的 0、10、20。
_CONTROL_HISTORY = 2 * _DECIMATION + 1


def _ground_sensor(body_path, history=_CONTROL_HISTORY):
    return ContactSensorCfg(
        prim_path=body_path,
        update_period=0.0,
        history_length=history,
        filter_prim_paths_expr=[_GROUND_PATH],
    )


@configclass
class GetUpSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(
            size=(320.0, 320.0),
        ),
    )

    robot: ArticulationCfg = X2_ULTRA_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
    )

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        update_period=0.0,
        history_length=3,
        track_air_time=True,
        debug_vis=False,
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=1000.0,
            color=(0.9, 0.9, 0.9),
        ),
    )

    head_yaw_ground_contact = _ground_sensor(
        _TORSO_PATH + "/head_yaw_link"
    )

    head_pitch_ground_contact = _ground_sensor(
        _TORSO_PATH + "/head_yaw_link/head_pitch_link"
    )

    # 物理步 2ms，每次控制取最近 10 个子步的地面过滤力。
    torso_ground_contact = _ground_sensor(_TORSO_PATH, history=_DECIMATION)
    pelvis_ground_contact = _ground_sensor(_ROBOT_PATH, history=_DECIMATION)
    left_knee_ground_contact = _ground_sensor(
        _ROBOT_PATH + "/left_hip_pitch_link/left_hip_roll_link/left_hip_yaw_link/left_knee_link",
        history=_DECIMATION,
    )
    right_knee_ground_contact = _ground_sensor(
        _ROBOT_PATH + "/right_hip_pitch_link/right_hip_roll_link/right_hip_yaw_link/right_knee_link",
        history=_DECIMATION,
    )

    left_foot_ground_contact = _ground_sensor(
        _ROBOT_PATH
        + "/left_hip_pitch_link/left_hip_roll_link"
        + "/left_hip_yaw_link/left_knee_link"
        + "/left_ankle_pitch_link/left_ankle_roll_link"
    )

    right_foot_ground_contact = _ground_sensor(
        _ROBOT_PATH
        + "/right_hip_pitch_link/right_hip_roll_link"
        + "/right_hip_yaw_link/right_knee_link"
        + "/right_ankle_pitch_link/right_ankle_roll_link"
    )

    left_hand_ground_contact = _ground_sensor(
        _ROBOT_PATH + "/.*left_wrist_roll_link", history=_DECIMATION
    )

    right_hand_ground_contact = _ground_sensor(
        _ROBOT_PATH + "/.*right_wrist_roll_link", history=_DECIMATION
    )

    self_contact = SelfContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        update_period=0.0,
        debug_vis=False,
    )

def policy_joint_velocity(env, action_name: str = "joint_pos"):
    return env.action_manager.get_term(action_name).policy_velocity


def policy_last_action(env, action_name: str = "joint_pos"):
    return env.action_manager.get_term(action_name).policy_action


@configclass
class CommandsCfg:

    base_velocity = isaac_mdp.UniformVelocityCommandCfg(
        asset_name="robot",

        # 重采样间隔超过 24 秒的回合时长，每回合只采样一次。
        resampling_time_range=(25.0, 25.0),

        rel_standing_envs=0.0,
        rel_heading_envs=0.0,

        heading_command=False,

        debug_vis=False,

        ranges=isaac_mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.6, 1.2),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-0.2, 0.2),
        ),
    )


@configclass
class GetUpObservationsCfg:

    @configclass
    class VelocityCommandCfg(ObsGroup):

        velocity = ObsTerm(
            func=loco_mdp.velocity_command_observation,
        )

        def __post_init__(self):
            self.concatenate_terms = True
            self.enable_corruption = False
            self.history_length = 0

    velocity_command: VelocityCommandCfg = (
        VelocityCommandCfg()
    )

    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=POLICY_JOINT_NAMES,
                    preserve_order=True,
                ),
            },
        )

        joint_vel_rel = ObsTerm(
            func=policy_joint_velocity,
            params={"action_name": "joint_pos"},
        )

        last_action = ObsTerm(
            func=policy_last_action,
            params={"action_name": "joint_pos"},
        )

        def __post_init__(self):
            self.concatenate_terms = True
            self.history_length = 5
            self.flatten_history_dim = True
            self.enable_corruption = True
            self.base_ang_vel.noise = UniformNoiseCfg(n_min=-0.05, n_max=0.05)
            self.projected_gravity.noise = UniformNoiseCfg(n_min=-0.01, n_max=0.01)
            self.joint_pos_rel.noise = UniformNoiseCfg(n_min=-0.01, n_max=0.01)
            self.joint_vel_rel.noise = UniformNoiseCfg(n_min=-0.10, n_max=0.10)
            self.last_action.noise = None

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class PrivilegedCfg(ObsGroup):

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)

        root_height = ObsTerm(
            func=critic_root_height,
        )

        body_geometry = ObsTerm(
            func=critic_body_geometry,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=list(AMP_KEY_BODY_NAMES),
                    preserve_order=True,
                ),
            },
        )

        recovery_clock = ObsTerm(func=goal_mdp.recovery_clock_observation)

        def __post_init__(self):
            self.concatenate_terms = True
            self.enable_corruption = False
            self.history_length = 5
            self.flatten_history_dim = True

    privileged: PrivilegedCfg = PrivilegedCfg()

    @configclass
    class GoalCfg(ObsGroup):
        mode = ObsTerm(func=goal_mdp.goal_observation)
        def __post_init__(self):
            self.concatenate_terms = True
            self.enable_corruption = False
            self.history_length = 0

    goal: GoalCfg = GoalCfg()

    @configclass
    class SpecialistCfg(ObsGroup):
        context = ObsTerm(func=specialist.critic_context)

        def __post_init__(self):
            self.concatenate_terms = True
            self.enable_corruption = False

    specialist_context: SpecialistCfg = SpecialistCfg()

    @configclass
    class AmpCfg(ObsGroup):
        state = ObsTerm(
            func=amp_observation,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=POLICY_JOINT_NAMES,
                    body_names=list(AMP_KEY_BODY_NAMES),
                    preserve_order=True,
                ),
            },
        )

        def __post_init__(self):
            self.concatenate_terms = True
            self.enable_corruption = False

            # AMP 窗口由算法维护，ObservationManager 输出单帧。
            self.history_length = 0

    amp: AmpCfg = AmpCfg()

@configclass
class GetUpEventsCfg:
    reset_from_reference = EventTerm(
        func=getup_mdp.reset_from_motion_dataset,
        mode="reset",
        params={
            "manifest_file": str(MOTION_MANIFEST),
            "policy_joint_names": list(POLICY_JOINT_NAMES),
            "start_phase": 0.0,
            "end_phase": 0.0,
            "use_reference_velocity": True,
            "zero_initial_frame_velocity": True,
            "height_offset": 0.01,
            "perturb_state_bank": str(PROJECT_DIR / "data/fallen_states/x2_v140_proxy/bank.npz"),
            "recovery_state_bank": str(PROJECT_DIR / "data/fallen_states/x2_v140_proxy/train.npz"),
            "roll_failure_state_bank": str(PROJECT_DIR / "data/fallen_states/x2_v140_proxy/roll_failure.npz"),
            "real_state_bank": str(PROJECT_DIR / "data/fallen_states/x2_v140_proxy/real_rsi.npz"),
            "real_base_fraction": 0.20,  # 实机分支内 20% 无额外扰动，80% 随机化
            # 基础训练固定 Standing 20%、Walk 10%，其余 70% 在七类起身中重抽。
            # 独立 Push RSI 留到微调，普通起身后的自然推扰仍按原课程解锁。
            "birth_probabilities": {
                "reference_initial": 0.08,
                "real_rsi": 0.10,
                "perturbed_initial": 0.14,
                "reference_rsi": 0.20,
                "standing_rsi": 0.20,
                "simulated_fall": 0.12,
                "pre_entrapment": 0.02,
                "roll_failure_rsi": 0.04,
                "walk_rsi": 0.10,
                "push_rsi": 0.0,
            },
            "transition_frame_ranges": (
                (0, 350),  # x2_getup_139_16_umr_v1_50hz.npz
                (0, 516),  # x2_getup_139_17_umr_v1_50hz.npz
                (0, 339),  # x2_lafan_subject2_prone_getup_umr_50hz.npz
                (0, 230),  # x2_lafan_subject2_supine_roll_getup_umr_50hz.npz
                (0, 350),  # x2_getup_139_16_umr_v1_50hz_mirror.npz
                (0, 516),  # x2_getup_139_17_umr_v1_50hz_mirror.npz
                (0, 339),  # x2_lafan_subject2_prone_getup_umr_50hz_mirror.npz
                (0, 230),  # x2_lafan_subject2_supine_roll_getup_umr_50hz_mirror.npz
                (0, 350),  # 139_16 手臂 IK 版
                (0, 350),  # 139_16 手臂 IK 版镜像
                (0, 270),  # x2_lafan_fallAndGetUp2_subject2_f376_supine_roll_getup_50hz.npz
                (0, 270),  # x2_lafan_fallAndGetUp2_subject2_f376_supine_roll_getup_50hz_mirror.npz
                (0, 170),  # x2_lafan_fallAndGetUp1_subject1_f2097_supine_roll_getup_50hz.npz
                (0, 170),  # x2_lafan_fallAndGetUp1_subject1_f2097_supine_roll_getup_50hz_mirror.npz
            ),
        },
    )

    randomize_material = EventTerm(
        func=isaac_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.5, 1.0),
            "dynamic_friction_range": (0.4, 0.9),
            "restitution_range": (0.0, 0.05),    # 机器人碰撞材质的恢复系数
            "num_buckets": 65,                   # 预采样65组材质参数，再随机分配给碰撞形状
            "make_consistent": True,             # 保证动态摩擦系数不超过静态摩擦系数
        },
    )

    randomize_mass = EventTerm(
        func=isaac_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=["pelvis", "torso_link"],
            ),
            "mass_distribution_params": (0.90, 1.10),   # 质量分布范围，随机缩放质量。
            "operation": "scale",                       # 缩放质量，而不是直接设置质量。
            "distribution": "uniform",                  # 随机分布类型，均匀分布。
            "recompute_inertia": True,                  # 缩放质量后重新计算惯性张量。
        },
    )

    # Per-environment startup draw, fixed for the lifetime of the environment.
    randomize_dynamics = EventTerm(
        func=randomize_joint_dynamics, mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=POLICY_JOINT_NAMES, preserve_order=True),
            "armature_range": (0.003, 0.045),
            "friction_range": (0.03, 0.45),
            "low_probability": 0.20,
        },
    )

    randomize_gains = EventTerm(
        func=isaac_mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=POLICY_JOINT_NAMES,
                preserve_order=True,
            ),
            "stiffness_distribution_params": (0.90, 1.10),   # 随机缩放刚度。
            "damping_distribution_params": (0.90, 1.10),     # 随机缩放阻尼。
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    # 推扰只由独立课程调度，避免旧interval推扰叠加。
    standing_perturbation = None

@configclass
class GetUpRewardsCfg:
    recovery_tracking = RewTerm(
        func=getup_mdp.goal_recovery_tracking_reward,
        weight=1.0,
        params={"height_fraction": 0.0, "height_decay": 3.0},
    )

    # Balance 只使用 AMP、冲击惩罚和全局正则化，不计算直立姿态任务分。

    # 两个任务按执行动作时的指令平滑交接。外层权重在 AMP 配置中分别设置。
    standing_tracking = RewTerm(
        func=loco_mdp.standing_tracking_reward,
        weight=1.0,
        params={
            "linear_sigma": 0.25,
            "angular_sigma": 0.60,
            "contact_threshold": 5.0,
        },
    )

    walk_tracking = RewTerm(
        func=loco_mdp.walk_tracking_reward,
        weight=1.0,
        params={
            "linear_weight": 0.95, "speed_floor": 0.40,
            "angular_weight": 0.15, "angular_std": 0.50,
            "pose_weight": 0.15,
            "moving_contact_weight": 0.20,
            "contact_window_s": 0.20, "contact_threshold": 5.0,
            "progress_window_s": 0.40,
            "progress_start": 0.05, "progress_full": 0.60,
            "air_time_min_s": 0.10, "air_time_cap_s": 0.46,
            "air_time_bonus": 0.03,
        },
    )

    # 可选静站关节偏离正则项，当前权重为零。
    standing_joint_deviation = RewTerm(
        func=loco_mdp.standing_joint_deviation,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=POLICY_JOINT_NAMES, preserve_order=True,
            ),
        },
    )

    # 保留旧行走滑移系数 12 × 0.10，单独计入正则化。
    foot_slip = RewTerm(
        func=loco_mdp.foot_slip_penalty,
        weight=-1.2,
    )

    # 仅 Standing RSI 实际受推后、恢复窗口内跌倒，按次结算。
    standing_push_failure = RewTerm(
        func=standing_push_failure,
        weight=-5.0,
    )

    # 只对执行 Balance 动作的控制步计费，不进入 task 权重。
    balance_impact = RewTerm(
        func=getup_mdp.balance_impact_penalty,
        weight=-1.5,
        params={
            "threshold": 0.50,
            # 头、胸、骨盆、左膝、右膝
            "coefficients": (2.0, 1.0, 0.5, 0.25, 0.25),
        },
    )

    head_contact = RewTerm(
        func=getup_mdp.head_contact_penalty,
        weight=-2.0,
        params={
            "force_threshold": 10.0,
            "ground_sensor_cfgs": (
                SceneEntityCfg("head_yaw_ground_contact"),
                SceneEntityCfg("head_pitch_ground_contact"),
            ),
        },
    )

    action_rate = RewTerm(
        func=mdp.action_rate_l2,
        weight=-0.010,
    )

    action_second_difference = RewTerm(
        func=ActionSecondDifferencePenalty,
        weight=-0.002,
    )

    joint_target_limits = RewTerm(
        func=joint_target_limit_penalty,
        weight=-0.30,
        params={
            "action_name": "joint_pos",
        },
    )

    joint_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=POLICY_JOINT_NAMES,
                preserve_order=True,
            ),
        },
    )

    joint_torque_limits = RewTerm(
        func=joint_torque_limit_penalty,
        weight=-0.4,
        params={
            "soft_ratio": 0.90,
            "balance_multiplier": 2.0,
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=POLICY_JOINT_NAMES,
                preserve_order=True,
            ),
        },
    )

    joint_acc = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-1.0e-7,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=POLICY_JOINT_NAMES,
                preserve_order=True,
            ),
        },
    )

    self_contact = RewTerm(
        func=mdp.self_contact_penalty,
        weight=-0.1,
        params={"sensor_cfg": SceneEntityCfg("self_contact")},
    )

STANDING_HEIGHT = 0.58
SEVERE_HEIGHT = 0.50
SEVERE_TILT_DEG = 42.0


@configclass
class GetUpTerminationsCfg:
    # Must run before every other termination/reward; always returns False.
    goal_mode_update = DoneTerm(
        func=goal_mdp.update_goal_mode
    )

    time_out = DoneTerm(
        func=specialist.ordinary_timeout,
        time_out=True,
    )

    # GetUpProgress 更新成功统计，但成功不会结束回合。
    progress = DoneTerm(
        func=GetUpProgress,
        params={
            "minimum_height": STANDING_HEIGHT,
            "maximum_tilt": 0.35,
            "maximum_linear_speed": 0.20,
            "maximum_angular_speed": 0.50,
            "maximum_knee_angle": None,
            "hold_time": 3.00,
            "force_threshold": 5.0,
            "maximum_torso_tilt": math.radians(25.0),
            "torso_cfg": SceneEntityCfg(
                "robot",
                body_names=["torso_link"],
            ),
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "left_knee_joint",
                    "right_knee_joint",
                ],
                preserve_order=True,
            ),
            "ground_sensor_cfgs": (
                SceneEntityCfg("left_foot_ground_contact"),
                SceneEntityCfg("right_foot_ground_contact"),
            ),
        },
    )

    specialist_end = DoneTerm(func=specialist.specialist_end, time_out=False)

    # 普通起身仅在 Recovery 检查高度停滞。站立未达标时继续练习到回合结束。
    no_height_progress = DoneTerm(
        func=goal_mdp.no_height_progress_in_recovery,
        time_out=False,
    )

@configclass
class GetUpActionsCfg:
    joint_pos = LimitedJointPositionActionCfg(
        asset_name="robot",
        joint_names=POLICY_JOINT_NAMES,
        preserve_order=True,
        scale=0.25,
        use_default_offset=True,

        # 全部动作关节按速度上限限速，只有两侧腕 Roll 额外限制发送时的 PD 请求。
        target_velocity_fraction=1.50,
        average_policy_inputs=True,
        wrist_roll_torque_fraction=1.00,

        track_substep_torque=True,

        communication_delay_min_steps=0,
        communication_delay_max_steps=10,
        communication_delay_in_physics_steps=True,
    )


@configclass
class X2V140MultiMotionGetUpEnvCfg(ManagerBasedRLEnvCfg):
    migration_validation_mode: bool = False
    migration_report_file: str = str(PROJECT_DIR / "data/motions/x2_v140_proxy/migration_status.json")
    scene: GetUpSceneCfg = GetUpSceneCfg(
        num_envs=1,
        env_spacing=3.0,
        filter_collisions=True,
        # 每个物理子步推进地面力历史，防止仅在读取奖励时刷新一次。
        lazy_sensor_update=False,
    )
    # 物理子步与原有地面接触判据采样点的间隔。
    control_contact_stride: int = _DECIMATION
    commands: CommandsCfg = CommandsCfg()
    observations: GetUpObservationsCfg = GetUpObservationsCfg()
    rewards: GetUpRewardsCfg = GetUpRewardsCfg()
    terminations: GetUpTerminationsCfg = GetUpTerminationsCfg()
    events: GetUpEventsCfg = GetUpEventsCfg()
    actions: GetUpActionsCfg = GetUpActionsCfg()

    # 从零训练使用高度衰减辅助课程，保留 50% 零辅助回合。
    assist_force_levels: tuple = (100.0, 75.0, 50.0, 25.0, 0.0)
    assist_initial_stage: int = 0
    assist_zero_probability: float = 0.50
    assist_full_below_height: float = 0.20
    assist_zero_above_height: float = 0.50
    assist_curriculum_enabled: bool = True
    # 课程只考核无辅助首帧起身。正式成功仍由 progress 独立判定。
    assist_curriculum_hold_time: float = 0.50
    assist_curriculum_max_angular_speed: float = 0.80  # rad/s，仅用于辅助力晋级
    assist_curriculum_window: int = 32
    assist_curriculum_min_motion_episodes: int = 16
    assist_curriculum_min_total_episodes: int = 256
    assist_curriculum_threshold: float = 0.60
    assist_curriculum_motion_floor: float = 0.00

    push_curriculum_cfg: dict = {
        "enabled": True,

        # 开启条件：最终零辅助阶段的原始首帧回合。
        "enable_success_rate": 0.70,
        "enable_stable_rate": 0.60,
        "getup_window": 500,
        "gate_check_episodes": 100,
        "enable_checks": 3,

        # 起身后独立抽取推扰资格。
        "push_probability": 0.50,
        # 独立站姿出生恢复后可再次推扰，恢复超时则重置。各档为概率、最小和最大水平速度增量（m/s）。
        "rsi_manifest": str(AMP_MOTION_MANIFEST),
        "rsi_time_range": (0.5, 1.5),
        "rsi_bands": ((0.20, 0.3, 0.5), (0.40, 0.5, 0.8), (0.40, 0.8, 1.2)),
        # 仅针对自然起身后的推扰，独立抽样，不参与课程升降级。
        "strong_push_probability": 0.15,
        "strong_push_velocity_range": (0.8, 1.2),
        "tracking_tolerance": 0.35,

        # 水平速度增量，单位m/s；首版只做平移推扰。
        "velocity_levels": (
            (0.10, 0.20),
            (0.20, 0.30),
            (0.30, 0.40),
            (0.40, 0.55),
            (0.55, 0.70),
            (0.70, 0.85),
            (0.85, 1.00),
        ),

        # 恢复后间隔多久才允许下一次推扰。
        "push_interval": (2.0, 4.0),
        "recovery_timeout": 6.0,
        "recovery_hold": 1.0,

        "push_window": 200,
        "push_check_samples": 50,
        "min_direction_samples": 20,
        "raise_recovery_rate": 0.85,
        "lower_recovery_rate": 0.60,
    }

    # AMP 只使用每帧 175 维刚体特征。
    amp_joint_version: str | None = None

    # 只调整普通起身重置概率。倍率相对于原始出生类型 × 动作的联合概率。
    hard_sampling_cfg: dict = {
        "enabled": True,
        "activation_success_rate": 0.20,
        "window_size": 256,
        "min_episodes": 64,
        "zero_force_only": True,
        "birth_mix_ratio": 0.50,
        "motion_mix_ratio": 0.50,
        "difficulty_power": 1.0,
        "epsilon": 0.05,
        "min_weight_ratio": 0.5,
        "max_weight_ratio": 2.0,
        "update_interval": 100,  # PPO iterations
        "ema_alpha": 0.20,
    }

    # 专项是否启用由出生配额决定，普通起身仍沿用 24 秒。
    specialist_cfg: dict = {
        "walk_s": 10.0, "walk_stand_s": 1.0, "push_s": 16.0,
        "standing_s": 12.0,
        # 专项内按静站、普通起身交接快照、轻度前后失衡分配。
        "standing_mix": (0.30, 0.50, 0.20),
        "standing_speed_range": (0.05, 0.15),
    }

    # 只从 Standing RSI 回合中抽签，与自然起身推扰、独立 Push RSI 分开晋级。
    standing_push_cfg: dict = {
        "enabled": True,
        "enable_success_rate": 0.80,
        "gate_window": 500,
        "gate_interval": 100,
        "gate_checks": 3,
        "push_probability": 0.50,
        "delay_max_s": 1.50,        # 首次严格站稳后随机等待 0～1.5 秒
        "min_remaining_s": 4.0,
        "velocity_levels": (       # 按机器人朝向轮换前、左、后、右，单位 m/s
            (0.10, 0.20), (0.20, 0.30), (0.30, 0.40),
            (0.40, 0.55), (0.55, 0.70), (0.70, 0.85),
        ),
        "recovery_timeout": 3.0,
        "recovery_hold": 1.0,
        "push_window": 400,
        "min_direction_samples": 50,
        "raise_recovery_rate": 0.85,
        "raise_direction_floor": 0.70,
        "lower_recovery_rate": 0.60,
        "step_min_air_s": 0.06,    # 只用于统计迈步，不参与奖励或晋级
        "step_min_distance": 0.05,
    }

    walk_rsi_cfg: dict = {
        "manifest": str(AMP_MOTION_MANIFEST),
        "enabled": True,
        "command_noise": 0.10,
        # 对应原有课程的 0、1、2、3 四档。只影响专项出生。
        "speed_caps": (0.80, 1.00, 1.20, 1.20),
        # 动态出生以 40/30/30 为基础权重，筛选当前速度档可用的参考帧后重新归一化。
        "static_start_probability": 0.10,
        "static_hold_s": 0.50,
        # 两类出生分别滚动统计。晋级后只接收新阶段出生的回合。
        "curriculum_window": 500,
        "min_static_episodes": 100,
        # 动态成功率下限、动态跌倒率上限、静止成功率下限、下一阶段的静止出生概率。
        "promotions": (
            (0.40, 0.30, 0.00, 0.25),
            (0.55, 0.25, 0.15, 0.40),
            (0.65, 0.20, 0.30, 0.50),
        ),
    }

    # 状态切换阈值：高度 m，倾角 deg，线速度 m/s，角速度 rad/s，时间 s。
    # 倾角使用根部和躯干中较大的倾角；普通失稳仅由高度与倾角触发。
    goal_mode_cfg: dict = {
        # 站稳后分配一次速度任务，失稳只暂停指令。
        "walk_probability": 0.50,
        "walk_hold_s": 3.0,
        "walk_min_remaining_s": 7.1,  # 5 秒站立 + 1.1 秒启停 + 至少 1 秒巡航
        "walk_accel_s": 0.5,
        "walk_decel_s": 0.6,
        "walk_rsi_decel_s": 1.2,  # 专项 7.8～9.0 s 制动，末段留 1 s
        "walk_final_standing_s": 5.0,
        "walk_tracking_tolerance": 0.35,
        "command_gate_start": COMMAND_GATE_START,
        "command_gate_end": COMMAND_GATE_END,
        "enter_height": STANDING_HEIGHT,          # 根部高度下限
        "enter_tilt_deg": 25.0,        # 倾角上限
        "enter_speed": 0.50,           # 线速度上限
        "enter_spin": 0.80,            # 角速度上限
        "enter_duration_s": 0.20,  # 与 3 秒严格站稳计时并行，切换时不清零后者。

        # 首次成功前的直接回退。成功后和两类直接 Locomotion 出生则经过 Balance 保护。
        "severe_exit_height": SEVERE_HEIGHT,
        "severe_exit_tilt_deg": SEVERE_TILT_DEG,

        # 胸部与骨盆同时靠近地面，且胸部近水平（允许侧卧）。
        "fallen_root_height": 0.30,
        "fallen_torso_height": 0.30,
        "fallen_max_abs_up": 0.40,
        "fallen_duration_s": 0.06,

        # Balance 中持续低位也交还 Recovery，允许跪姿、手撑等非水平姿态。
        "balance_low_root_height": 0.45,
        "balance_low_torso_height": 0.45,
        "balance_low_duration_s": 0.50,

        "balance_low_pelvis_height": 0.35,  # 跪姿时胸部可能仍然较高
        "balance_max_duration_s": 3.0,

        # 未成功时仅累计 Recovery 时间，切到 Locomotion 或 Balance 时暂停。
        "min_progress": 0.02,
        "grace_time": 8.0,
        "patience": 6.0,

        # 零速和行走共用门槛。站立抗扰参考的有效帧最高倾角约 42°。
        "balance_enter_height": 0.54,
        "balance_enter_tilt_deg": 45.0,
        "balance_enter_duration_s": 0.04,

        # 姿态恢复后由 Locomotion 继续稳定速度，严格站稳统计仍独立判断。
        "balance_return_height": STANDING_HEIGHT,
        "balance_return_tilt_deg": 25.0,
        "balance_return_pose_only": True,
        "balance_return_duration_s": 0.20,

        # 仅用于旧二模式存档兼容；当前状态切换不读取这些字段。
        "exit_height": 0.45,
        "exit_tilt_deg": 55.0,
        "exit_duration_s": 0.30,
    }
    # 目标跟踪奖励：高度及其尺度为 m，倾角尺度为 rad，速度尺度为 m/s 或 rad/s。
    goal_tracking_cfg: dict = {
        # 零速站立使用部署版目标，行走单独保留姿态调整空间。
        "standing": {
            "target_root_height": 0.64,
            "height_sigma": 0.20,
            "root_tilt_sigma": 0.60,
            "torso_tilt_sigma": 0.70,
        },
        "locomotion": {
            "target_root_height": 0.66,
            "height_sigma": 0.25,
            "root_tilt_sigma": 0.75,
            "torso_tilt_sigma": 0.90,
        },

        # 默认目标姿态；sigma 越小，相同偏差造成的降分越大。
        "target_root_height": 0.64,
        "height_sigma": 0.20,
        "root_tilt_sigma": 0.60,
        "torso_tilt_sigma": 0.70,

    }

    def __post_init__(self):
        if not MOTION_MANIFEST.is_file():
            raise FileNotFoundError(MOTION_MANIFEST)

        if self.sim.physics is None:
            self.sim.physics = PhysxCfg(solver_type=0)
        else:
            self.sim.physics.solver_type = 0


        self.sim.dt = 0.002
        self.decimation = _DECIMATION
        self.sim.render_interval = self.decimation
        self.episode_length_s = 24.0
