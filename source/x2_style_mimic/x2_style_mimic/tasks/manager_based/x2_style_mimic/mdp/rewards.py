# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def feet_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    force_threshold: float,
) -> torch.Tensor:
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    robot = env.scene[asset_cfg.name]

    # 接触力历史：[环境数, 历史长度, 脚数, 3]。
    contact_forces = contact_sensor.data.net_forces_w_history.torch[
        :, :, sensor_cfg.body_ids, :
    ]

    in_contact = (
        contact_forces.norm(dim=-1).amax(dim=1)
        >force_threshold
    )

    foot_velocity_xy = robot.data.body_lin_vel_w.torch[
        :, asset_cfg.body_ids, :2
    ]

    speed_squared = torch.sum(
        torch.square(foot_velocity_xy),
        dim=-1,
    )

    return torch.sum(speed_squared * in_contact, dim=1)


def self_contact_history_count(
    force_history: torch.Tensor,
    force_threshold: float = 10.0,
) -> torch.Tensor:
    """统计最近物理采样中出现自身接触的次数，每个采样最多计一次。

    force_history: [num_envs, history_length]，每个采样所有配对的最大力模长。
    不按接触对数量加倍，不使用持续时间门控，也不在此乘 dt 或负权重。
    """
    return (force_history > force_threshold).sum(dim=-1).float()


# def self_contact_penalty(
#     env: ManagerBasedRLEnv,
#     sensor_cfg: SceneEntityCfg,
# ) -> torch.Tensor:
#     """历史自身接触计数，读取缓存而不推进传感器。"""
#     sensor = env.scene.sensors[sensor_cfg.name]
#     return self_contact_history_count(
#         sensor.force_history, sensor.cfg.force_threshold
#     )

def self_contact_pressure_cost(
    pair_force: torch.Tensor,           # 每个刚体配对之间的接触力大小。
    strong_duration: torch.Tensor,
    force_threshold: float,
    force_scale: float,
    grace_seconds: float,               # 允许刚体短时间接触而不受惩罚的宽限时间。
    ramp_seconds: float,                # 超过宽限时间后，持续时间因子从 0 增加到 1 所需的时间。
) -> torch.Tensor:
    """每个配对的强接触力与持续时间共同决定代价。"""
    force_factor = (
        (pair_force - force_threshold) / force_scale
    ).clamp(0.0, 1.0)

    duration_factor = (
        (strong_duration - grace_seconds) / ramp_seconds
    ).clamp(0.0, 1.0)

    return (force_factor * duration_factor).sum(dim=-1)


def impact_force_cost(force, threshold, scale):
    """超过阈值后平滑增长，不在固定力值处提前饱和。"""
    excess = (force - threshold).clamp_min(0.0) / scale

    # 小超限平滑起步，大超限仍增长，但不会像平方项一样急剧放大。
    return torch.log1p(excess.square())


def self_contact_control_cost(sensor) -> torch.Tensor:
    """持续项取物理子步平均，冲击项取每个配对的周期峰值。"""
    persistent_cost = (
        sensor.pressure_cost_sum
        / sensor._updates.clamp_min(1).to(
            sensor.pressure_cost_sum.dtype
        )
    )

    impact_cost = impact_force_cost(
        sensor.peak_force,
        sensor.cfg.impact_force_threshold,
        sensor.cfg.impact_force_scale,
    ).sum(dim=-1)

    return persistent_cost + sensor.cfg.impact_weight * impact_cost


def self_contact_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """只读取缓存，不推进传感器或接触计时。"""
    return self_contact_control_cost(
        env.scene.sensors[sensor_cfg.name]
    )

class ActionSecondDifferencePenalty(ManagerTermBase):
    """原始动作的二阶差分平方和，屏蔽每个回合前两个动作步。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)

        action = env.action_manager.action

        self._previous_action = torch.zeros_like(action)
        self._older_action = torch.zeros_like(action)
        self._history_count = torch.zeros(
            env.num_envs,
            dtype=torch.long,
            device=env.device,
        )

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)

        self._previous_action[env_ids] = 0.0
        self._older_action[env_ids] = 0.0
        self._history_count[env_ids] = 0

    def __call__(self, env):
        action = env.action_manager.action

        second_difference = (
            action
            - 2.0 * self._previous_action
            + self._older_action
        )

        penalty = second_difference.square().sum(dim=-1)

        # 有两个历史动作后，当前步才构成有效的三步差分。
        penalty = torch.where(
            self._history_count >= 2,
            penalty,
            torch.zeros_like(penalty),
        )

        # 奖励每个控制步计算一次，随后推进动作历史。
        with torch.no_grad():
            self._older_action.copy_(self._previous_action)
            self._previous_action.copy_(action)
            self._history_count.add_(1).clamp_(max=2)

        return penalty


def joint_target_limit_penalty(
    env: ManagerBasedRLEnv,
    action_name: str = "joint_pos",
) -> torch.Tensor:
    """惩罚裁剪前位置目标超出硬限位的部分。

    返回每个环境的越界平方和。
    不在这里乘负权重或 dt。
    """
    action_term = env.action_manager.get_term(action_name)
    return action_term.target_limit_cost


def torque_window_cost(history, soft_ratio):
    excess = (history - soft_ratio).clamp_min(0.).square()
    return (0.7 * excess.mean(0) + 0.3 * excess.amax(0)).sum(-1)


def joint_torque_limit_penalty(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    soft_ratio: float = 0.90,
    balance_multiplier: float = 1.0,
) -> torch.Tensor:
    """惩罚超过软力矩上限的 PD 请求力矩。

    使用裁剪前的 PD 请求力矩，按照关节各自的
    模型力矩上限归一化。

    返回每个环境的超限平方和。
    不在这里乘负权重或 dt。
    """
    if not 0.0 < soft_ratio <= 1.0:
        raise ValueError("soft_ratio 必须在 (0, 1] 内")

    def scale(cost):
        if balance_multiplier == 1.0:
            env._torque_cost = cost
            return cost
        from .getup.goal_mode import goal_state, BALANCE_RECOVERY
        active = goal_state(env).reward_mode == BALANCE_RECOVERY
        env._torque_cost = torch.where(active, cost * balance_multiplier, cost)
        return env._torque_cost

    robot = env.scene[asset_cfg.name]
    data = robot.data
    joint_ids = asset_cfg.joint_ids

    action = env.action_manager.get_term("joint_pos")
    history = getattr(action, "torque_history", None)
    if history is not None:
        if action.torque_samples != history.shape[0]:
            raise RuntimeError("Incomplete torque window")
        if list(asset_cfg.joint_names) != list(action.cfg.joint_names):
            raise ValueError("Torque cost expects the controlled joints in policy order")
        return scale(torque_window_cost(history, soft_ratio))

    # 当前关节状态
    joint_pos = data.joint_pos.torch[:, joint_ids]
    joint_vel = data.joint_vel.torch[:, joint_ids]

    # 实际传递给执行器的目标
    target_pos = data.joint_pos_target.torch[:, joint_ids]
    target_vel = data.joint_vel_target.torch[:, joint_ids]

    # 当前仿真使用的 PD 参数
    stiffness = data.joint_stiffness.torch[:, joint_ids]
    damping = data.joint_damping.torch[:, joint_ids]

    # 裁剪前的 PD 请求力矩
    requested_torque = (
        stiffness * (target_pos - joint_pos)
        + damping * (target_vel - joint_vel)
    )

    # 各关节的模型力矩上限
    effort_limits = data.joint_effort_limits.torch[
        :, joint_ids
    ].clamp_min(1.0e-6)

    # 归一化力矩利用率
    torque_ratio = requested_torque.abs() / effort_limits

    # 只惩罚超过软阈值的部分
    excess = (torque_ratio - soft_ratio).clamp_min(0.0)

    return scale(excess.square().sum(dim=-1))
