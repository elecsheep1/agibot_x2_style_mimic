# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class AMPAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """两个任务共用的 PPO 超参数。各任务单独配置 AMP 和对称损失。"""

    value_loss_coef = 1.0
    use_clipped_value_loss = True
    clip_param = 0.2
    entropy_coef = 0.002
    num_learning_epochs = 5
    num_mini_batches = 4
    learning_rate = 1.0e-3
    schedule = "adaptive"
    gamma = 0.99
    lam = 0.95
    desired_kl = 0.01
    max_grad_norm = 1.0


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """共用采样、保存和 Critic 配置。Actor、输入分组和算法由各任务指定。"""

    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "x2_prone_multimotion"
    resume = False
    critic = RslRlMLPModelCfg(
        class_name="x2_style_mimic.algorithms.amp.goal_model:GoalMLPModel",
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
