"""Independent v1.4 task configuration; v1.3 entry points remain unchanged."""
import math
from pathlib import Path
import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.assets import AssetBaseCfg, ArticulationCfg
from x2_style_mimic.assets.x2_ultra_v140_cfg import X2_ULTRA_V140_CFG as X2_ULTRA_CFG
from .mdp.joint_dynamics import randomize_joint_dynamics
from .mdp.walk import walk as walk_mdp
from .mdp.getup import goal_mode as goal_mdp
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
# 环境重置只使用原有 8 条参考，保持已验证的出生分布。
MOTION_MANIFEST = (
    PROJECT_DIR / "data" / "motions" / "x2_v140_proxy" / "motions_birth.json"
)
# AMP 严格分池：Recovery 保留 75/25，Standing 静站，BalanceRecovery 受扰恢复，Walk 前行；不影响出生采样。
AMP_MOTION_MANIFEST = (
    PROJECT_DIR / "data" / "motions" / "x2_v140_proxy" / "motions_four_modes.json"
)
_ROBOT_PATH = "{ENV_REGEX_NS}/Robot/Geometry/pelvis"
_TORSO_PATH = _ROBOT_PATH + "/waist_yaw_link/waist_pitch_link/torso_link"
_GROUND_PATH = "/World/ground/GroundPlane/CollisionPlane"


def _ground_sensor(body_path):
    return ContactSensorCfg(
        prim_path=body_path,
        update_period=0.0,
        history_length=3,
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
        _ROBOT_PATH + "/.*left_wrist_roll_link"
    )

    right_hand_ground_contact = _ground_sensor(
        _ROBOT_PATH + "/.*right_wrist_roll_link"
    )

    self_contact = SelfContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        update_period=0.0,
        debug_vis=False,
    )

def last_sent_action(env, action_name: str = "joint_pos"):
    """读取发送目标，避免 Kit 启动前导入关节执行器。"""
    return env.action_manager.get_term(action_name).sent_action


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
            func=walk_mdp.velocity_command_observation,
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
            func=mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=POLICY_JOINT_NAMES,
                    preserve_order=True,
                ),
            },
        )
        last_action = ObsTerm(
            func=last_sent_action,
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
            # 首帧、近邻、RSI、仿真摔倒、动态恢复。
            "birth_probabilities": (0.30, 0.10, 0.50, 0.09, 0.01),
            "transition_frame_ranges": (
                (0, 350),  # x2_getup_139_16_umr_v1_50hz.npz
                (0, 516),  # x2_getup_139_17_umr_v1_50hz.npz
                (0, 339),  # x2_lafan_subject2_prone_getup_umr_50hz.npz
                (0, 230),  # x2_lafan_subject2_supine_roll_getup_umr_50hz.npz
                (0, 350),  # x2_getup_139_16_umr_v1_50hz_mirror.npz
                (0, 516),  # x2_getup_139_17_umr_v1_50hz_mirror.npz
                (0, 339),  # x2_lafan_subject2_prone_getup_umr_50hz_mirror.npz
                (0, 230),  # x2_lafan_subject2_supine_roll_getup_umr_50hz_mirror.npz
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
        weight=1.0
    )

    standing_tracking = RewTerm(
        func=getup_mdp.goal_standing_tracking_reward,
        weight=1.0
    )

    balance_tracking = RewTerm(
        func=getup_mdp.goal_balance_pose_reward,
        weight=1.0,
    )

    walk_tracking = RewTerm(
        func=walk_mdp.walk_velocity_tracking_reward,
        weight=1.0,
        params={
            "command_name": "base_velocity",
            "linear_std": 0.7,
            "contact_weight": 0.125,  # 12 × 0.125 = 1.5
            "contact_window_s": 0.20,
            "stand_threshold": 0.10,
            "angular_std": 0.5,
            "linear_weight": 0.65,
            "angular_weight": 0.15,
            "pose_weight": 0.20,
            "contact_threshold": 5.0,
            "slip_allowance": 0.08,
            "slip_sigma": 0.30,
            "slip_weight": 0.10,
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
        weight=-0.008,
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
        weight=-0.40,
        params={
            "soft_ratio": 0.90,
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
        func=mdp.time_out,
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

    # 一段时间内高度没有明显进展的早停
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
        target_velocity_fraction=0.5,
        track_substep_torque=True,

        communication_delay_min_steps=0,
        communication_delay_max_steps=1,
    )


@configclass
class X2V140MultiMotionGetUpEnvCfg(ManagerBasedRLEnvCfg):
    migration_validation_mode: bool = False
    migration_report_file: str = str(PROJECT_DIR / "data/motions/x2_v140_proxy/migration_status.json")
    scene: GetUpSceneCfg = GetUpSceneCfg(
        num_envs=1,
        env_spacing=3.0,
        filter_collisions=True,
    )
    commands: CommandsCfg = CommandsCfg()
    observations: GetUpObservationsCfg = GetUpObservationsCfg()
    rewards: GetUpRewardsCfg = GetUpRewardsCfg()
    terminations: GetUpTerminationsCfg = GetUpTerminationsCfg()
    events: GetUpEventsCfg = GetUpEventsCfg()
    actions: GetUpActionsCfg = GetUpActionsCfg()

    # 从零训练使用高度衰减辅助课程，保留 30% 零辅助回合。
    assist_force_levels: tuple = (100.0, 75.0, 50.0, 25.0, 0.0)
    assist_initial_stage: int = 0
    assist_zero_probability: float = 0.30
    assist_full_below_height: float = 0.20
    assist_zero_above_height: float = 0.50
    assist_curriculum_enabled: bool = True
    assist_curriculum_window: int = 64
    assist_curriculum_threshold: float = 0.80
    assist_curriculum_final_threshold: float = 0.70

    push_curriculum_cfg: dict = {
        "enabled": True,

        # 开启条件：最终零辅助阶段的原始首帧回合。
        "enable_success_rate": 0.70,
        "enable_stable_rate": 0.60,
        "getup_window": 500,
        "gate_check_episodes": 100,
        "enable_checks": 3,

        # 开启后，约20%的新回合改为站姿出生。
        "standing_probability": 0.20,
        "standing_motion_file": str(
            PROJECT_DIR
            / "data/motions/x2_v140_proxy/clips"
            / "c39fc34a94_x2_bml_standing_1_flat_50hz.npz"
        ),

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

    # 状态切换阈值：高度 m，倾角 deg，线速度 m/s，角速度 rad/s，时间 s。
    # 倾角使用根部和躯干中较大的倾角；普通失稳角速度排除绕重力轴的分量。
    goal_mode_cfg: dict = {
        # Standing -> Walk：站稳后按概率尝试行走。
        "walk_probability": 0.40,
        "natural_push_probability": 0.15,
        "walk_hold_s": 3.0,
        "walk_min_remaining_s": 6.0,
        "walk_accel_s": 0.5,
        "walk_decel_s": 0.6,
        "walk_stop_hold_s": 0.2,
        "walk_stop_timeout_s": 1.0,
        "walk_final_standing_s": 5.0,
        "walk_exit_height": 0.53,
        "walk_exit_tilt_deg": 36.0,
        "walk_exit_spin": 1.80,
        "walk_exit_duration_s": 0.12,

        # Recovery -> Standing：满足全部条件并持续指定时间，且双脚有支撑。
        "enter_height": STANDING_HEIGHT,          # 根部高度下限
        "enter_tilt_deg": 25.0,        # 倾角上限
        "enter_speed": 0.50,           # 线速度上限
        "enter_spin": 0.80,            # 角速度上限
        "enter_duration_s": 0.20,

        # 严重失稳：高度低于下限或倾角超过上限时，立即进入 Recovery。
        "severe_exit_height": SEVERE_HEIGHT,
        "severe_exit_tilt_deg": SEVERE_TILT_DEG,

        # Recovery 进度监测：宽限期后，长时间没有足够的高度进展则终止。
        "min_progress": 0.02,
        "grace_time": 8.0,
        "patience": 6.0,

        # Standing -> BalanceRecovery：任一阈值被突破并持续指定时间。
        "balance_enter_height": 0.56,
        "balance_enter_tilt_deg": 28.0,
        "balance_enter_speed": 0.65,
        "balance_enter_spin": 1.20,
        "balance_enter_duration_s": 0.04,

        # BalanceRecovery -> Standing：全部条件满足并持续指定时间，且双脚有支撑。
        "balance_return_height": STANDING_HEIGHT,
        "balance_return_tilt_deg": 25.0,
        "balance_return_speed": 0.20,
        "balance_return_spin": 0.40,
        "balance_return_duration_s": 0.50,

        # 仅用于旧二模式存档兼容；当前状态切换不读取这些字段。
        "exit_height": 0.45,
        "exit_tilt_deg": 55.0,
        "exit_duration_s": 0.30,
    }
    # 目标跟踪奖励：高度及其尺度为 m，倾角尺度为 rad，速度尺度为 m/s 或 rad/s。
    goal_tracking_cfg: dict = {
        # Walk 使用单独的目标姿态和误差尺度。
        "walk": {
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

        # Standing 稳定性奖励的线速度和角速度尺度。
        "linear_sigma": 0.25,
        "angular_sigma": 0.60,

    }

    def __post_init__(self):
        if not MOTION_MANIFEST.is_file():
            raise FileNotFoundError(MOTION_MANIFEST)

        if self.sim.physics is None:
            self.sim.physics = PhysxCfg(solver_type=0)
        else:
            self.sim.physics.solver_type = 0


        self.sim.dt = 0.002
        self.decimation = 10
        self.sim.render_interval = self.decimation
        self.episode_length_s = 24.0
