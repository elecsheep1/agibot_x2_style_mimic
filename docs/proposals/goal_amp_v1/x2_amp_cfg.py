"""新版多动作、五帧 AMP 训练配置。"""

from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import RslRlPpoAlgorithmCfg

from .rsl_rl_ppo_cfg import PPORunnerCfg
from ..x2_getup_env_cfg import AMP_MOTION_MANIFEST
from ..x2_style_mimic_env_cfg import POLICY_JOINT_NAMES

@configclass
class MultiMotionAMPAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name = (
        "x2_style_mimic.algorithms.amp."
        "ppo_goal_window:GoalAMPWindowPPO"
    )

    amp_cfg: dict = {
        "manifest_file": str(AMP_MOTION_MANIFEST),

        # 完整关节集合用于重置数据检查。
        # MotionDataset 内部按名称映射，不依赖这里的排列。
        "robot_joint_names": list(POLICY_JOINT_NAMES) + [
            "head_yaw_joint",
            "head_pitch_joint",
        ],
        "joint_names": list(POLICY_JOINT_NAMES),

        "step_dt": 0.02,
        "num_steps": 5,
        # Convex task/style mixing after explicit [0,1] style calibration.
        "style_mix": (0.20, 0.20),
        "reward_scale": 10.0,
        "reference_phase": {
            "height": 0.58,
            "root_tilt_deg": 25.0,
            "torso_tilt_deg": 25.0,
        },

        "learning_rate": 5e-5,
        "gradient_penalty": 10.0,
        "trunk_weight_decay": 1.0e-3,
        "head_weight_decay": 1.0e-1,
        "normalization_clip": 10.0,

        "buffer_capacity_per_mode": 50_000,
        "updates_per_iteration": 20,
        "batch_size": 4096,
    }


@configclass
class X2MultiMotionAMPRunnerCfg(PPORunnerCfg):
    experiment_name = "x2_prone_multimotion"
    run_name = "goal_amp_v1"
    obs_groups = {
        "actor": ["policy", "goal"],
        "critic": ["policy", "privileged", "goal"],
    }
    resume = False

    algorithm: MultiMotionAMPAlgorithmCfg = (
        MultiMotionAMPAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.002,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        )
    )
