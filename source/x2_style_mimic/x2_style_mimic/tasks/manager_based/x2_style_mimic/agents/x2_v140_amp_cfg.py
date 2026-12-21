"""新版多动作、五帧 AMP 训练配置。"""

from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlPpoAlgorithmCfg
from isaaclab_rl.rsl_rl.symmetry_cfg import RslRlSymmetryCfg

from x2_style_mimic.utils.command_gate import COMMAND_GATE_START, COMMAND_GATE_END
from .rsl_rl_ppo_cfg import PPORunnerCfg
from .symmetry import mirror_actor
from ..x2_v140_getup_env_cfg import AMP_MOTION_MANIFEST
from ..joint_names import POLICY_JOINT_NAMES


@configclass
class X2ExpertGaussianCfg(RslRlMLPModelCfg.DistributionCfg):
    """三个专家的初始标准差，训练后由各专家逐关节学习。"""

    class_name = "x2_style_mimic.algorithms.moe.moe_actor:ExpertGaussianDistribution"
    init_std: tuple[float, float, float] = (
        1.0,  # Recovery / Balance
        0.6,  # Standing
        1.0,  # Walk
    )
    std_type: str = "log"


@configclass
class X2MoEActorCfg(RslRlMLPModelCfg):
    """前两层共享，第三层为各专家独立隐藏层。"""

    class_name = "x2_style_mimic.algorithms.moe.moe_actor:HierarchicalMoEActor"
    hidden_dims = [512, 256, 128]
    activation = "elu"
    obs_normalization = True
    distribution_cfg = X2ExpertGaussianCfg()
    gate_width: int = 64
    command_gate_start: float = COMMAND_GATE_START
    command_gate_end: float = COMMAND_GATE_END


@configclass
class V140MultiMotionAMPAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name = (
        "x2_style_mimic.algorithms.amp."
        "ppo_goal_window:GoalAMPWindowPPO"
    )

    amp_cfg: dict = {
        # 与环境一致，使用原始 175 维刚体特征，不附加关节位置和速度。
        "route_advantage_min_samples": 128,
        # 每次 PPO 小批次更新，另抽连续观测对，约束融合后动作均值对身体观测扰动的敏感度。
        "actor_smooth_coef": 0.01,          # 平滑损失在 PPO 优化中的权重。
        "actor_smooth_envs": 128,           # 每次 PPO 小批次更新时，用多少个环境的连续轨迹计算平滑损失。
        "actor_smooth_kind": "local_mean",  # 局部观测扰动平滑
        "actor_smooth_radius": 0.5,         # 每维扰动半径为相邻观测变化绝对值的一半
        # 监督当前动作所属的物理模式，不参与奖励和 GAE。
        "gate_loss_coef": 0.10,
        "gate_aux_detach_encoder": True,
        "manifest_file": str(AMP_MOTION_MANIFEST),
        # AMP 单独细分 Locomotion，状态机与任务权重仍为三项。
        "amp_pool_file": str(AMP_MOTION_MANIFEST.with_name("amp_pools.json")),

        # 完整关节集合用于重置数据检查。
        # MotionDataset 内部按名称映射，不依赖这里的排列。
        "robot_joint_names": list(POLICY_JOINT_NAMES) + [
            "head_yaw_joint",
            "head_pitch_joint",
        ],
        "joint_names": list(POLICY_JOINT_NAMES),

        "step_dt": 0.02,
        "num_steps": 5,
        # 四项任务独立加权，Standing 和 Walk 同属 Locomotion。
        "task_reward_weights": (
            8.0,  # Recovery
            12.0,  # Standing
            0.0,   # BalanceRecovery
            13.0,  # Walk
        ),

        # 在风格课程权重基础上，分别调整三阶段强度。
        "style_reward_mode_scales": (1.2, 1.25, 1.2),
        "style_reward_mapping": "lsgan",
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

        "multi_head": True,
        # 顺序为 Recovery、Standing、BalanceRecovery、Walk，总量保持 100 万。
        "buffer_capacity_per_mode": (250_000, 250_000, 250_000, 250_000),
        "updates_per_iteration": 5,
        "batch_size": 4096,
        # AMP 判别器训练时，各模式的采样预算分配。
        "mode_sampling": {
            # 权重中 20% 均分给有新窗口的模式，其余按参考窗口数与窗口供给量分配。
            "uniform": 0.20,
            # 新窗口数量的指数移动平均：90% 旧值 + 10% 本轮新窗口数。
            "ema": 0.90,
            # 每个模式本轮采样总数不超过该模式本轮新窗口数的 2 倍。
            "reuse_cap": 2.0,
        },
    }


@configclass
class X2V140MultiMotionAMPRunnerCfg(PPORunnerCfg):
    experiment_name = "x2_prone_multimotion"
    run_name = "goalamp_x2_v140"
    obs_groups = {
        "actor": ["policy", "velocity_command"],
        "critic": ["policy", "velocity_command", "privileged", "goal", "specialist_context"],
    }
    actor = X2MoEActorCfg()
    resume = False

    def __post_init__(self):
        # Critic 保留 goal，只归一化身体和 privileged 观测。
        self.critic.class_name = (
            "x2_style_mimic.algorithms.amp.goal_model:GoalMLPModel"
        )

        self.actor.obs_normalization = True
        self.critic.obs_normalization = True

    algorithm: V140MultiMotionAMPAlgorithmCfg = (
        V140MultiMotionAMPAlgorithmCfg(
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
            # 仅在训练时约束 Actor 左右对称，推理保持单次前向。
            symmetry_cfg=RslRlSymmetryCfg(
                use_data_augmentation=False,
                use_mirror_loss=True,
                data_augmentation_func=mirror_actor,
                mirror_loss_coeff=0.10,
            ),
        )
    )
