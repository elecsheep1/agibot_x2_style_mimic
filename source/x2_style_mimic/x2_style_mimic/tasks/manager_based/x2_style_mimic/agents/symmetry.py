"""X2 策略左右镜像对称损失。"""

from functools import lru_cache

import torch
from tensordict import TensorDict

from ..joint_names import POLICY_JOINT_NAMES


# ============================================================
# 1. 构建左右关节镜像映射
# ============================================================

@lru_cache(maxsize=None)
def _joint_mirror_mapping(device):
    """根据关节名称生成镜像索引和符号。"""

    names = POLICY_JOINT_NAMES

    mirror_indices = []
    mirror_signs = []

    for name in names:

        # 左右关节名称交换。
        if name.startswith("left_"):
            mirror_name = name.replace(
                "left_", "right_", 1
            )

        elif name.startswith("right_"):
            mirror_name = name.replace(
                "right_", "left_", 1
            )

        else:
            # 腰部关节映射到自身。
            mirror_name = name

        if mirror_name not in names:
            raise ValueError(
                f"找不到镜像关节: {name} -> {mirror_name}"
            )

        mirror_indices.append(
            names.index(mirror_name)
        )

        # Roll 和 Yaw 镜像时反号。
        if "_roll_" in name or "_yaw_" in name:
            mirror_signs.append(-1.0)
        else:
            mirror_signs.append(1.0)

    indices = torch.tensor(
        mirror_indices,
        dtype=torch.long,
        device=device,
    )

    signs = torch.tensor(
        mirror_signs,
        dtype=torch.float32,
        device=device,
    )

    return indices, signs


# ============================================================
# 2. 关节镜像
# ============================================================

def mirror_joints(values: torch.Tensor) -> torch.Tensor:
    """镜像关节位置、关节速度或动作。

    支持：
        [batch, 29]
        [batch, history, 29]
    """

    if values.shape[-1] != len(POLICY_JOINT_NAMES):
        raise ValueError(
            f"关节维度错误: {values.shape}"
        )

    indices, signs = _joint_mirror_mapping(
        values.device
    )

    # 先交换左右，再处理符号。
    mirrored = values.index_select(
        dim=-1,
        index=indices,
    )

    return mirrored * signs.to(dtype=values.dtype)


# ============================================================
# 3. Actor 身体观测镜像
# ============================================================

def mirror_policy_observation(
    obs: torch.Tensor,
) -> torch.Tensor:
    """镜像当前 X2 的 465 维身体历史观测。"""

    num_joints = len(POLICY_JOINT_NAMES)
    history = 5

    expected_dim = (
        3 + 3 + 3 * num_joints
    ) * history

    if obs.ndim != 2 or obs.shape[-1] != expected_dim:
        raise ValueError(
            f"预期身体观测 [batch, {expected_dim}]，"
            f"实际为 {obs.shape}"
        )

    batch_size = obs.shape[0]

    # 按 IsaacLab 的观测项顺序拆分。
    (
        base_ang_vel,
        projected_gravity,
        joint_pos_rel,
        joint_vel_rel,
        last_action,
    ) = torch.split(
        obs,
        [
            3 * history,
            3 * history,
            num_joints * history,
            num_joints * history,
            num_joints * history,
        ],
        dim=-1,
    )

    # ==================== 根角速度 ====================

    base_ang_vel = base_ang_vel.reshape(
        batch_size, history, 3
    )

    base_ang_vel = (
        base_ang_vel
        * obs.new_tensor([-1.0, 1.0, -1.0])
    )

    # ==================== 投影重力 ====================

    projected_gravity = projected_gravity.reshape(
        batch_size, history, 3
    )

    projected_gravity = (
        projected_gravity
        * obs.new_tensor([1.0, -1.0, 1.0])
    )

    # ==================== 关节位置 ====================

    joint_pos_rel = mirror_joints(
        joint_pos_rel.reshape(
            batch_size, history, num_joints
        )
    )

    # ==================== 关节速度 ====================

    joint_vel_rel = mirror_joints(
        joint_vel_rel.reshape(
            batch_size, history, num_joints
        )
    )

    # ==================== 上一动作 ====================

    last_action = mirror_joints(
        last_action.reshape(
            batch_size, history, num_joints
        )
    )

    # 恢复原有的观测排列。
    return torch.cat(
        (
            base_ang_vel.flatten(1),
            projected_gravity.flatten(1),
            joint_pos_rel.flatten(1),
            joint_vel_rel.flatten(1),
            last_action.flatten(1),
        ),
        dim=-1,
    )


# ============================================================
# 4. 速度指令镜像
# ============================================================

def mirror_velocity_command(
    command: torch.Tensor,
) -> torch.Tensor:
    """镜像 [vx, vy, yaw_rate]。"""

    if command.shape[-1] != 3:
        raise ValueError(
            f"速度指令维度错误: {command.shape}"
        )

    return command * command.new_tensor(
        [1.0, -1.0, -1.0]
    )


# ============================================================
# 5. RSL-RL 镜像损失接口
# ============================================================

def mirror_actor(
    env,
    obs=None,
    actions=None,
):
    """供 RSL-RL PPO 的 Mirror Loss 调用。

    仅适用于：
        use_data_augmentation=False
        use_mirror_loss=True

    原始样本放在前半部分，
    镜像样本放在后半部分。
    """

    augmented_obs = None
    augmented_actions = None

    # ==================== 镜像 Actor 观测 ====================

    if obs is not None:

        policy_obs = obs["policy"]

        velocity_command = obs["velocity_command"]

        mirrored_policy = mirror_policy_observation(
            policy_obs
        )

        mirrored_command = mirror_velocity_command(
            velocity_command
        )

        batch_size = policy_obs.shape[0]

        # Mirror loss 只会重新调用 Actor。
        # 因此只构建 Actor 实际使用的两个观测组。
        augmented_obs = TensorDict(
            {
                "policy": torch.cat(
                    (policy_obs, mirrored_policy),
                    dim=0,
                ),

                "velocity_command": torch.cat(
                    (velocity_command, mirrored_command),
                    dim=0,
                ),
            },
            batch_size=[2 * batch_size],
            device=policy_obs.device,
        )

    # ==================== 镜像 Actor 动作 ====================

    if actions is not None:

        mirrored_actions = mirror_joints(actions)

        augmented_actions = torch.cat(
            (actions, mirrored_actions),
            dim=0,
        )

    return augmented_obs, augmented_actions
