"""v1.3 任务 X2-Prone-MultiMotion-v0 的训练配置。V140 使用 x2_v140_amp_cfg.py。"""

from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg

from .rsl_rl_ppo_cfg import AMPAlgorithmCfg, PPORunnerCfg
from ..x2_getup_env_cfg import AMP_MOTION_MANIFEST
from ..joint_names import POLICY_JOINT_NAMES

@configclass
class MultiMotionAMPAlgorithmCfg(AMPAlgorithmCfg):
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
        # 顺序：Recovery、Standing。
        "task_reward_weights": (5.0, 15.0, 10.0),

        # 在风格课程权重基础上，分别调整两阶段强度。
        "style_reward_mode_scales": (1.0, 0.8, 0.8),
        "style_reward_mapping": "softplus",
        # 动态课程关闭时使用；启用后实际权重由课程维护。
        "style_reward_weight": 40.0,

        "weight_curriculum": {
            "enabled": False,
            "min_weight": 5.0,
            "max_weight": 30.0,
            "increment": 0.5,
            "check_interval": 100,
            "window_size": 2000,
            "min_episodes": 500,
            "raise_success_rate": 0.80,
            "raise_stable_rate": 0.75,
            "lower_success_rate": 0.60,
            "lower_stable_rate": 0.55,
        },

        "learning_rate": 5e-5,
        "gradient_penalty": 10.0,
        "trunk_weight_decay": 1.0e-3,
        "head_weight_decay": 1.0e-1,
        "normalization_clip": 10.0,

        "buffer_capacity_per_mode": 250_000,
        "updates_per_iteration": 20,
        "batch_size": 4096,
    }


@configclass
class X2MultiMotionAMPRunnerCfg(PPORunnerCfg):
    run_name = "goal_amp_v1"
    obs_groups = {
        "actor": ["policy", "goal"],
        "critic": ["policy", "privileged", "goal"],
    }
    actor = RslRlMLPModelCfg(
        class_name="x2_style_mimic.algorithms.amp.goal_model:GoalMLPModel",
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    algorithm: MultiMotionAMPAlgorithmCfg = MultiMotionAMPAlgorithmCfg()
