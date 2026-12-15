"""Independent v1.4 task configuration; v1.3 entry points remain unchanged."""
from pathlib import Path
import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.assets import AssetBaseCfg, ArticulationCfg
from x2_style_mimic.assets.x2_ultra_v140_cfg import X2_ULTRA_V140_CFG as X2_ULTRA_CFG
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
# AMP 严格分池：Recovery 保留 75/25，Standing 静站，BalanceRecovery 受扰恢复；不影响出生采样。
AMP_MOTION_MANIFEST = (
    PROJECT_DIR / "data" / "motions" / "x2_v140_proxy" / "motions_three_modes.json"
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
            size=(100.0, 100.0),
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
class GetUpObservationsCfg:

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
        func=getup_mdp.goal_balance_tracking_reward,
        weight=1.0,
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
        weight=-0.30,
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

    out_of_bounds = DoneTerm(
        func=getup_mdp.out_of_bounds,
        params={
            "max_distance": 3.0,
        },
    )

    # GetUpProgress 更新成功统计，但成功不会结束回合。
    progress = DoneTerm(
        func=GetUpProgress,
        params={
            "minimum_height": 0.50,
            "maximum_tilt": 0.35,
            "maximum_linear_speed": 0.20,
            "maximum_angular_speed": 0.50,
            "maximum_knee_angle": None,
            "hold_time": 3.00,
            "force_threshold": 5.0,
            "maximum_torso_tilt": 0.55,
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
    )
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
            (0.40, 0.50),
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

    # exit_height/exit_tilt_deg/exit_duration_s 为旧二模式存档兼容字段。
    # 当前三模式退出使用 severe_exit_* 和 balance_enter_*，不读取上述三项。
    goal_mode_cfg: dict = {
        "enter_height": 0.58, "exit_height": 0.45,
        "severe_exit_height": 0.50, "severe_exit_tilt_deg": 42.0,
        "enter_tilt_deg": 25.0, "exit_tilt_deg": 55.0,
        "enter_duration_s": 0.20, "exit_duration_s": 0.30,
        "enter_speed": 0.50, "enter_spin": 0.80,
        "min_progress": 0.02, "grace_time": 8.0, "patience": 6.0,

        # Standing -> BalanceRecovery：短暂确认轻中度失稳。
        "balance_enter_height": 0.56,
        "balance_enter_tilt_deg": 28.0,
        "balance_enter_speed": 0.55,
        "balance_enter_spin": 0.90,
        "balance_enter_duration_s": 0.06,

        # BalanceRecovery -> Standing：更严格且持续的稳定条件。
        "balance_return_height": 0.60,
        "balance_return_tilt_deg": 25.0,
        "balance_return_speed": 0.20,
        "balance_return_spin": 0.40,
        "balance_return_duration_s": 0.50,
    }
    goal_tracking_cfg: dict = {
        "target_root_height": 0.64, "height_sigma": 0.20,
        "root_tilt_sigma": 0.60, "torso_tilt_sigma": 0.70,
        "linear_sigma": 0.25, "angular_sigma": 0.60,

        # BalanceRecovery：允许恢复过程中存在必要运动。
        "balance_linear_allowance": 0.35,
        "balance_angular_allowance": 0.80,

        # 超过允许速度后的降分宽度。
        "balance_linear_sigma": 0.60,
        "balance_angular_sigma": 1.20,

        # 避免短暂离地或较大运动让整个任务信号归零。
        "balance_support_floor": 0.50,
        "balance_motion_floor": 0.50,
    }

    def __post_init__(self):
        if not MOTION_MANIFEST.is_file():
            raise FileNotFoundError(MOTION_MANIFEST)

        if self.sim.physics is None:
            self.sim.physics = PhysxCfg(solver_type=0)
        else:
            self.sim.physics.solver_type = 0

        self.commands = None

        self.sim.dt = 0.002
        self.decimation = 10
        self.sim.render_interval = self.decimation
        self.episode_length_s = 20.0
