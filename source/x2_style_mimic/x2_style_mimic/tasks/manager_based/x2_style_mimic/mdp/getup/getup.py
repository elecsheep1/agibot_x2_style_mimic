from __future__ import annotations

import math
from pathlib import Path

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from ..motion_dataset import MotionDataset
from .getup_births import (
    GETUP_BIRTH_NAMES,
    PUSH_RSI,
    ROLL_FAILURE_RSI,
    REAL_RSI,
    STANDING_RSI,
    WALK_RSI,
    FallenStateBank,
    RecoveryStateBank,
    resolve_birth_probabilities,
)
from .roll_rsi import RollFailureBank
from .real_rsi import RealStateBank


def _write_reference_state(
        env,
        env_ids,
        robot,
        root_pose,
        root_velocity,
        joint_pos,
        joint_vel,
    ):
    """把参考状态写入物理仿真。"""
    # 把根位姿、根速度和关节状态写入物理仿真。 [x, y, z, qx, qy, qz, qw]
    robot.write_root_link_pose_to_sim_index(
        root_pose=root_pose,
        env_ids=env_ids,
    )
    # [vx, vy, vz, wx, wy, wz]
    robot.write_root_link_velocity_to_sim_index(
        root_velocity=root_velocity,
        env_ids=env_ids,
    )
    # 兼容此前发现的根速度写入问题：
    # 保留根原点速度缓存，同时修正 PhysX 接收的质心速度。
    # 质心在刚体坐标系中的位姿。
    # 选择指定环境；
    # 选择第 0 个刚体，通常是根部刚体；
    # 取位置的前三个分量。
    offset_b = robot.data.body_com_pose_b.torch[
        env_ids, 0, :3
    ]
    quaternion = root_pose[:, 3:7]
    # 四元数旋转公式：v_rotated = v + w * t + q_vector × t    t = 2 * (q_vector × v)
    t = 2.0 * torch.cross(
        quaternion[:, :3],
        offset_b,
        dim=-1,
    )

    # 也就是把质心相对根部原点的局部偏移，转换成世界坐标系中的偏移。
    offset_w = (
        offset_b
        + quaternion[:, 3:4] * t
        + torch.cross(
            quaternion[:, :3],
            t,
            dim=-1,
        )
    )

    # 质心速度 v_com = v_origin + ω × r
    com_velocity = root_velocity.clone()
    com_velocity[:, :3] += torch.cross(
        root_velocity[:, 3:6],
        offset_w,
        dim=-1,
    )

    robot.write_root_com_velocity_to_sim_index(
        root_velocity=com_velocity,
        env_ids=env_ids,
    )
    robot.write_joint_state_to_sim_index(
        position=joint_pos,
        velocity=joint_vel,
        env_ids=env_ids,
    )

    # 防止重置后、首个动作到来前使用上个 episode 的目标。
    robot.set_joint_position_target_index(
        target=joint_pos,
        env_ids=env_ids,
    )

    # 当前 PhysX 后端写入根状态后，部分机身坐标系派生缓存
    # 可能仍保留本控制步重置前的值。
    # 使缓存失效，下次读取时根据新姿态和速度重新计算。
    # 遍历一组机器人数据缓存名称。
    for buffer_name in (
        "_projected_gravity_b",
        "_root_link_lin_vel_b",
        "_root_link_ang_vel_b",
        "_root_com_lin_vel_b",
        "_root_com_ang_vel_b",
        "_heading_w",
    ):
        buffer = getattr(robot.data, buffer_name, None)         # 动态获取属性，如果属性不存在，就返回 None
        if buffer is not None:
            buffer.timestamp = -1.0         # 把缓存时间戳设置为 -1.0，表示缓存已经失效。

def reset_from_motion_dataset(
    env,
    env_ids,
    manifest_file,                          # 动作数据集清单文件路径
    policy_joint_names,                     # 策略控制的关节名称列表
    start_phase=0.0,
    end_phase=0.0,
    use_reference_velocity=False,           # 是否使用参考速度
    zero_initial_frame_velocity=False,      # 是否将初始帧的速度置零
    height_offset=0.01,                     # 高度偏移
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    transition_frame_ranges=None,
    perturb_state_bank=None,                # 初始状态扰动库
    recovery_state_bank=None,               # 摔倒分支内部的替换状态库
    birth_probabilities=(1.0, 0.0, 0.0, 0.0, 0.0),
    real_state_bank=None,
    real_base_fraction=0.20,
    roll_failure_state_bank=None,           # 翻身失败时的动态快照
):
    """按权重选择动作，默认从首帧、零速度出生。"""
    course = getattr(env, "_walk_rsi", None)
    probabilities = resolve_birth_probabilities(
        birth_probabilities,
        training=getattr(env.cfg, "assist_curriculum_enabled", False),
    )
    # 显式禁用某个分支的诊断环境将该份额归还普通参考 RSI。
    for index, branch in ((WALK_RSI, course), (PUSH_RSI, getattr(env, "_push_curriculum", None))):
        if branch is None:
            probabilities[2] += probabilities[index]
            probabilities[index] = 0.
    if any(probabilities[i] > 0.0 for i in (1, 3, 4)) and perturb_state_bank is None:
        raise ValueError("状态库出生需要提供 perturb_state_bank")
    if probabilities[4] > 0.0 and recovery_state_bank is None:
        raise ValueError("动态恢复出生需要提供 recovery_state_bank")
    if probabilities[ROLL_FAILURE_RSI] > 0.0 and roll_failure_state_bank is None:
        raise ValueError("翻身失败出生需要提供 roll_failure_state_bank")
    if not math.isfinite(height_offset) or height_offset < 0.0:
        raise ValueError("height_offset 必须为非负有限数")

    robot = env.scene[asset_cfg.name]

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    else:
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)

    if env_ids.numel() == 0:
        return

    # 加载一次，后续重置复用。
    # 构造数据集缓存的键。
    key = (
        str(Path(manifest_file).resolve()),
        tuple(robot.joint_names),
        tuple(policy_joint_names),
        str(env.device),
        float(env.step_dt),
    )
    cache = getattr(env, "_getup_motion_dataset_cache", None)
    if cache is None or cache[0] != key:
        dataset = MotionDataset(
            manifest_file=manifest_file,
            robot_joint_names=robot.joint_names,
            policy_joint_names=policy_joint_names,
            device=env.device,
            step_dt=env.step_dt,
        )
        env._getup_motion_dataset_cache = (key, dataset)
    else:
        dataset = cache[1]          # 如果缓存存在且键匹配，则直接使用缓存中的数据集对象

    # 每个环境只抽一次出生类型。各状态库只在自己选中的行内采样具体姿态。
    from .specialist import sample_births
    birth_types = sample_births(env, env_ids, probabilities)
    cfg = getattr(env.cfg, "hard_sampling_cfg", None)
    initialize = (cfg and cfg["enabled"] and env.cfg.assist_curriculum_enabled
                  and not hasattr(env, "_recovery_sampler")
                  and any(probabilities[i] for i in GETUP_BIRTH_NAMES if i < len(probabilities)))
    sampler = getattr(env, "_recovery_sampler", None)
    selected = sampler.sample_motions(birth_types) if sampler is not None and sampler.active else None

    # 先为所有环境采样参考动作的首帧状态，作为默认初始状态。
    state = dataset.sample_reset_states(
        len(env_ids),
        start_phase=0.0,
        end_phase=0.0,
        transition_frame_ranges=None,
        motion_ids=selected,
    )

    # 找出采用 RSI 初始化的环境。RSI 环境不使用统一的首帧状态，而是从
    # 指定的参考动作时间区间中随机采样一个状态，增加训练初始状态的多样性。
    rsi = birth_types == 2
    if bool(rsi.any()):
        # 只为 RSI 环境采样所需数量的状态，避免为其他环境重复采样。
        # initial_frame_probability=0.0 表示不额外偏向动作首帧；
        # transition_frame_ranges 用于限制可采样的过渡帧范围。
        rsi_state = dataset.sample_reset_states(
            int(rsi.sum().item()),
            start_phase=start_phase,
            end_phase=end_phase,
            initial_frame_probability=0.0,
            transition_frame_ranges=transition_frame_ranges,
            motion_ids=selected[rsi] if selected is not None else None,
        )

        # state 的每个字段都形如 [len(env_ids), ...]。
        # rsi 布尔掩码选出所有 RSI 环境，并用新采样的 RSI 状态替换它们；
        for name in state:
            state[name][rsi] = rsi_state[name]

    # 保留旧变量名，供后面的高度偏移、姿态扰动和关节限位处理使用。
    # 这里 birth_types==1、3、4 的环境都被归为“需要扰动/特殊处理”的环境：
    #   1：近邻状态；
    #   3：仿真摔倒状态；
    #   4：动态恢复状态。
    perturbed = (
        (birth_types == 1)
        | (birth_types == 3)
        | (birth_types == 4)
    )

    root_pose = state["root_pose"].clone()
    root_velocity = state["root_velocity"].clone()
    joint_pos = state["joint_pos"].clone()
    joint_vel = state["joint_vel"].clone()

    motion_ids = state["motion_ids"].clone()
    frame_ids = state["frame_ids"].clone()
    bank_row_ids = torch.full_like(motion_ids, -1)
    recovery_row_ids = torch.full_like(motion_ids, -1)

    # 先处理参考状态速度。
    if not use_reference_velocity:
        root_velocity.zero_()
        joint_vel.zero_()
    elif zero_initial_frame_velocity:
        initial_mask = frame_ids == 0
        root_velocity[initial_mask] = 0.0
        joint_vel[initial_mask] = 0.0

    if (initialize and probabilities[1]) or bool(perturbed.any()):
        # 加载、抽样并替换已验证的扰动状态。
        bank_key = (
            str(Path(perturb_state_bank).resolve()),
            tuple(robot.joint_names),
            tuple(str(path) for path in dataset.bank_reference_paths),
            str(env.device),
        )
        cache = getattr(env, "_getup_fallen_bank_cache", None)
        if cache is None or cache[0] != bank_key:
            bank = FallenStateBank(
                path=perturb_state_bank,
                robot_joint_names=robot.joint_names,
                device=env.device,
                motion_paths=dataset.bank_reference_paths,
                asset_root=Path(robot.cfg.spawn.usd_path).resolve().parent,
            )
            env._getup_fallen_bank_cache = (bank_key, bank)
        else:
            bank = cache[1]

        static_bank = (birth_types == 1) | (birth_types == 3)
        if bool(static_bank.any()):
            source_types = (birth_types[static_bank] == 3).long()
            sampled = bank.sample(
                motion_ids[static_bank],
                source_types,
            )

            root_pose[static_bank] = sampled["root_pose"]
            root_velocity[static_bank] = sampled["root_velocity"]
            joint_pos[static_bank] = sampled["joint_pos"]
            joint_vel[static_bank] = sampled["joint_vel"]
            # 清除采集时的水平位置
            root_pose[static_bank, :2] = 0.0
            # 更新动作 ID
            motion_ids[static_bank] = sampled["motion_id"]
            # 表示当前状态不是普通参考动作数据集中的有效帧。
            frame_ids[static_bank] = -1
            # 保存状态库行号
            bank_row_ids[static_bank] = sampled["bank_row"]

    if initialize:
        from .hard_sampling import RecoverySampler
        sampler = RecoverySampler(cfg, probabilities, dataset, bank if probabilities[1] else None)
        env._recovery_sampler = sampler
    if sampler is not None:
        sampler.count_births(birth_types)

    recovery = birth_types == 4
    if bool(recovery.any()):
        # recovery 来自原仿真摔倒分支，所以此时 bank 已加载。
        recovery_key = (
            str(Path(recovery_state_bank).resolve()),
            str(Path(perturb_state_bank).resolve()),
            bank_key,
        )
        recovery_cache = getattr(env, "_getup_recovery_bank_cache", None)

        if (
            recovery_cache is None
            or recovery_cache[0] != recovery_key
        ):
            recovery_bank = RecoveryStateBank(
                path=recovery_state_bank,
                parent_path=perturb_state_bank,
                parent_bank=bank,
            )
            env._getup_recovery_bank_cache = (
                recovery_key,
                recovery_bank,
            )
        else:
            recovery_bank = recovery_cache[1]

        sampled_recovery = recovery_bank.sample(int(recovery.sum().item()))

        root_pose[recovery] = sampled_recovery["root_pose"]
        root_velocity[recovery] = sampled_recovery["root_velocity"]
        joint_pos[recovery] = sampled_recovery["joint_pos"]
        joint_vel[recovery] = sampled_recovery["joint_vel"]

        # 平地上移除采集时的水平位移，保留朝向和全部速度。
        root_pose[recovery, :2] = 0.0
        birth_types[recovery] = 4
        motion_ids[recovery] = -1
        frame_ids[recovery] = -1
        # 两个库的行号不能混用。
        bank_row_ids[recovery] = -1
        recovery_row_ids[recovery] = (
            sampled_recovery["recovery_row"]
        )

    if len(probabilities) > STANDING_RSI and probabilities[STANDING_RSI] > 0:
        if not hasattr(env, "_specialists"):
            raise ValueError("Standing RSI 需要固定的专项环境配额")
        from ..locomotion.standing_rsi import StandingRSI

        if not hasattr(env, "_standing_rsi"):
            with torch.inference_mode(False):
                env._standing_rsi = StandingRSI(env)
        standing = birth_types == STANDING_RSI
        env._standing_rsi.draw(env_ids, standing, root_pose, root_velocity, joint_pos, joint_vel)
        motion_ids[standing] = -1
        frame_ids[standing] = -1

    if probabilities[PUSH_RSI] > 0.0:
        push = birth_types == PUSH_RSI
        env._push_curriculum.draw_standing(push, root_pose, root_velocity, joint_pos, joint_vel)
        motion_ids[push] = -1
        frame_ids[push] = -1

    if probabilities[WALK_RSI] > 0.0:
        walk = birth_types == WALK_RSI
        course.draw(env, env_ids, walk, root_pose, root_velocity, joint_pos, joint_vel)
        motion_ids[walk] = -1
        frame_ids[walk] = -1

    if probabilities[ROLL_FAILURE_RSI] > 0.0:
        if not hasattr(env, "_roll_failure_bank"):
            env._roll_failure_bank = RollFailureBank(
                roll_failure_state_bank, robot.joint_names,
                Path(robot.cfg.spawn.usd_path).resolve().parent, env.step_dt, env.device,
            )
            env._getup_roll_row_ids = torch.full(
                (env.num_envs,), -1, dtype=torch.long, device=env.device,
            )
        roll = birth_types == ROLL_FAILURE_RSI
        env._getup_roll_row_ids[env_ids] = env._roll_failure_bank.draw(
            roll, root_pose, root_velocity, joint_pos, joint_vel,
        )
        motion_ids[roll] = -1
        frame_ids[roll] = -1
        perturbed |= roll  # 已复播的状态保留原高和关节角。
        recovery |= roll   # 两种动态库都必须保留真实速度。
    elif hasattr(env, "_getup_roll_row_ids"):
        env._getup_roll_row_ids[env_ids] = -1

    if len(probabilities) > REAL_RSI and probabilities[REAL_RSI] > 0:
        if real_state_bank is None:
            raise ValueError("实机 RSI 缺少 real_state_bank")
        if not hasattr(env, "_real_state_bank"):
            env._real_state_bank = RealStateBank(
                real_state_bank, robot.joint_names, Path(robot.cfg.spawn.usd_path).resolve().parent,
                env.step_dt, env.device, real_base_fraction,
            )
            env._getup_real_row_ids = torch.full(
                (env.num_envs,), -1, dtype=torch.long, device=env.device,
            )
        real = birth_types == REAL_RSI
        env._getup_real_row_ids[env_ids] = env._real_state_bank.draw(
            real, root_pose, root_velocity, joint_pos, joint_vel,
        )
        motion_ids[real] = -1
        frame_ids[real] = -1
        perturbed |= real
    elif hasattr(env, "_getup_real_row_ids"):
        env._getup_real_row_ids[env_ids] = -1

    # 库中姿态已按复播时的离地间隙验证，不再次加高。
    root_pose[~perturbed, 2] += height_offset
    root_pose[:, :3] += env.scene.env_origins[env_ids]

    # 与当前仿真模型的硬限位对齐，并记录裁剪数量。
    limits = robot.data.joint_pos_limits.torch[env_ids]
    clamped = joint_pos.clamp(
        min=limits[:, :, 0],
        max=limits[:, :, 1],
    )
    clamp_error = (clamped - joint_pos).abs().amax(dim=-1)
    # 允许小幅求解器限位偏差，明显越界仍拒绝。
    bank_limit_tolerance = 0.003
    if bool((perturbed & (clamp_error > bank_limit_tolerance)).any()):
        raise ValueError("状态库关节位置明显超限")
    # 计算每个环境中被裁剪的关节数量，判断裁剪前后关节位置的绝对差值是否大于 1e-6，然后对每个环境求和得到裁剪数量。
    clamp_count = ((clamped - joint_pos).abs() > 1e-6).sum(dim=-1)
    joint_pos = torch.where(
        perturbed[:, None],
        joint_pos,
        clamped,
    )

    velocity_limits = robot.data.joint_vel_limits.torch[env_ids]
    clipped_velocity = joint_vel.clamp(
        min=-velocity_limits,
        max=velocity_limits,
    )

    velocity_error = (clipped_velocity - joint_vel).abs().amax(dim=-1)

    if bool((recovery & (velocity_error > 1e-4)).any()):
        raise ValueError("动态恢复状态关节速度超限，需要重新验证")

    # 动态状态保持真实速度，不静默改变采集状态。
    joint_vel = torch.where(
        recovery[:, None],
        joint_vel,
        clipped_velocity,
    )

    # 保存每个环境的出生动作、帧号和裁剪数量。
    for name in (
        "_getup_reference_frame_ids",
        "_getup_reference_motion_ids",
        "_getup_reference_joint_clamp_counts",
        "_getup_birth_types",
        "_getup_bank_row_ids",
        "_getup_recovery_row_ids",
    ):
        if not hasattr(env, name):
            setattr(
                env,
                name,
                torch.zeros(
                    env.num_envs,
                    dtype=torch.long,
                    device=env.device,
                ),
            )

    # 保存每个环境的出生动作、帧号和裁剪数量。
    env._getup_reference_frame_ids[env_ids] = frame_ids
    env._getup_reference_motion_ids[env_ids] = motion_ids
    env._getup_reference_joint_clamp_counts[env_ids] = clamp_count
    env._getup_reference_motion_paths = [str(path) for path in dataset.paths]
    env._getup_birth_types[env_ids] = birth_types
    env._getup_bank_row_ids[env_ids] = bank_row_ids
    env._getup_recovery_row_ids[env_ids] = recovery_row_ids

    _write_reference_state(
        env,
        env_ids,
        robot,
        root_pose,
        root_velocity,
        joint_pos,
        joint_vel,
    )

# 接触力
def ground_contact_force(
    env,
    sensor_cfg: SceneEntityCfg,
    history_steps=None,
):
    """返回每个环境历史帧中的最大地面接触力，单位 N。"""
    sensor = env.scene.sensors[sensor_cfg.name]
    history = sensor.data.force_matrix_w_history

    if history is None:
        raise RuntimeError(f"{sensor_cfg.name} 缺少地面过滤接触力历史")

    # [环境, 历史帧, 传感刚体, 过滤对象, xyz]
    forces = history.torch

    # 每个传感器只匹配一个刚体和一个地面。
    if forces.shape[2:] != (1, 1, 3):
        raise RuntimeError(f"{sensor_cfg.name} 匹配数量不正确：{forces.shape}")

    if history_steps is not None:
        if not 1 <= history_steps <= forces.shape[1]:
            raise ValueError(f"{sensor_cfg.name} 地面接触历史长度不足")
        forces = forces[:, :history_steps]
    elif forces.shape[1] > 3 and getattr(env.cfg, "control_contact_stride", 1) > 1:
        # V140 逐物理子步刷新。原有全局头部和站稳足底仍取三个控制采样点。
        if sensor_cfg.name.startswith(("head_", "left_foot_", "right_foot_")):
            stride = env.cfg.control_contact_stride
            if forces.shape[1] < 2 * stride + 1:
                raise RuntimeError(f"{sensor_cfg.name} 控制步接触历史长度不足")
            forces = forces[:, :2 * stride + 1:stride]
    return forces.norm(dim=-1).amax(dim=(1, 2, 3))

def current_ground_contact_force(
    env,
    sensor_cfg: SceneEntityCfg,
):
    """返回当前采样的地面接触力大小，形状为 [num_envs]。"""
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.force_matrix_w.torch

    if forces.shape[1:] != (1, 1, 3):
        raise RuntimeError(f"{sensor_cfg.name} 必须只匹配一个刚体和一个地面")

    return forces[:, 0, 0, :].norm(dim=-1)

# 任务奖励与惩罚
def balance_impact_penalty(env, threshold: float, coefficients: tuple[float, ...]):
    """保护性落地只惩罚超过阈值的冲击。腕部记录接地，但不奖励触地。"""
    from .goal_mode import BALANCE_RECOVERY, goal_state

    if not hasattr(env, "_impact_weight_n"):
        # 质量只在 startup 随机化一次，避免每步读取 PhysX 的 CPU 质量表。
        mass = env.scene["robot"].data.body_mass.torch.to(env.device).sum(dim=1)
        env._impact_weight_n = (mass * math.hypot(*env.cfg.sim.gravity)).clamp_min(1e-6)
        env._impact_coeffs = mass.new_tensor(coefficients)
        env._impact_sensors = tuple(
            SceneEntityCfg(name + "_ground_contact")
            for name in ("head_yaw", "head_pitch", "torso", "pelvis",
                        "left_knee", "right_knee", "left_hand", "right_hand")
        )

    forces = torch.stack([
        ground_contact_force(env, sensor, env.cfg.decimation)
        for sensor in env._impact_sensors
    ], dim=1)
    # 两个头部刚体合并为一个峰值，左右膝分别计费。
    peaks = torch.cat((forces[:, :2].amax(1, keepdim=True), forces[:, 2:6]), dim=1)
    excess = (peaks / env._impact_weight_n[:, None] - threshold).clamp_min(0.0)
    cost = (env._impact_coeffs * excess.square()).sum(dim=1)
    active = goal_state(env).reward_mode == BALANCE_RECOVERY
    env._impact_peaks = torch.cat((peaks, forces[:, 6:].amax(1, keepdim=True)), dim=1)
    env._impact_cost = cost * active
    return env._impact_cost


def head_contact_penalty(
    env,
    force_threshold: float,
    ground_sensor_cfgs: tuple[SceneEntityCfg, ...],
):
    """任一头部刚体发生明显接触时返回 1。"""
    # ==================== 接触检测 ====================
    contact = torch.stack(
        [
            ground_contact_force(env, cfg) > force_threshold
            for cfg in ground_sensor_cfgs
        ],
        dim=-1,
    )

    # ==================== 最终惩罚 ====================
    # 两个头部刚体同时接触也只计一次。
    return contact.any(dim=-1).float()


# Goal-conditioned task tracking rewards.
def goal_pose_score(env, *, pose_cfg=None):
    from .goal_mode import read_goal_geometry
    h, ru, tu = read_goal_geometry(env)
    cfg = env.cfg.goal_tracking_cfg if pose_cfg is None else pose_cfg
    return _pose_score(h, ru, tu, cfg)


def _pose_score(h, ru, tu, cfg):
    # Bidirectional height error, yaw-free tilt. Long-tail is deliberate and must be audited.
    e = ((h - cfg['target_root_height']) / cfg['height_sigma']).square()
    er = (ru.clamp(-1, 1).acos() / cfg['root_tilt_sigma']).square()
    et = (tu.clamp(-1, 1).acos() / cfg['torso_tilt_sigma']).square()
    return 1. / (1. + .50 * e + .25 * er + .25 * et)


def goal_recovery_tracking_reward(env, height_fraction=0.0, height_decay=3.0):
    """仅在起身阶段混合姿态和独立高度评分，默认保持原评分。"""
    from .goal_mode import goal_state, read_goal_geometry, RECOVERY
    s = goal_state(env)
    cfg = env.cfg.goal_tracking_cfg
    h, ru, tu = read_goal_geometry(env)
    quality = _pose_score(h, ru, tu, cfg)
    if height_fraction:
        # 撑地前倾时，骨盆接近目标高度仍可独立得分。
        height_error = (h - cfg["target_root_height"]).abs()
        height_score = torch.exp(-height_decay * height_error)
        quality = (1.0 - height_fraction) * quality + height_fraction * height_score
    value = quality * (s.reward_mode == RECOVERY)
    s.recovery_reward.copy_(value)
    return value


class GetUpSuccess(ManagerTermBase):
    """站立条件连续满足指定时长后，才判定起身成功。

    该管理器项返回一个形状为 ``[num_envs]`` 的布尔张量：每个元素对应
    一个并行环境是否已经成功起身。成功不是某一帧瞬间满足条件，而是要求
    机器人在连续多个仿真步内同时满足高度、姿态、速度、膝关节和足部接触
    等条件（膝角仅在配置启用时检查）。这样可以避免机器人短暂弹起、倾倒过程中经过直立姿态，或尚未
    稳定时被误判为起身成功。
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)

        # 记录每个并行环境已连续满足站立条件的仿真步数。
        self._hold_steps = torch.zeros(
            env.num_envs,
            dtype=torch.long,
            device=env.device,
        )
        # 记录每个环境上次执行判定时的 episode 步数，防止同一步重复计数。
        self._last_step = torch.full_like(
            self._hold_steps,
            -1,
        )

    def reset(self, env_ids=None):
        # env_ids=None 时重置全部环境，否则只重置指定环境。
        ids = slice(None) if env_ids is None else env_ids

        self._hold_steps[ids] = 0
        self._last_step[ids] = -1

    def __call__(
        self,
        env,
        minimum_height: float,
        maximum_tilt: float,
        maximum_linear_speed: float,
        maximum_angular_speed: float,
        maximum_knee_angle: float | None,
        hold_time: float,
        force_threshold: float,
        asset_cfg: SceneEntityCfg,
        ground_sensor_cfgs: tuple[SceneEntityCfg, ...],
        maximum_torso_tilt: float = 0.55,
        torso_cfg: SceneEntityCfg | None = None,
    ):
        robot = env.scene[asset_cfg.name]

        # 每个机器人根节点相对于所属环境原点的高度，形状为 [num_envs]。
        height = (
            robot.data.root_pos_w.torch[:, 2]
            - env.scene.env_origins[:, 2]
        )

        # 机身竖直方向与世界竖直方向夹角小于 maximum_tilt 时视为直立。
        # 两个单位方向向量的点积等于夹角余弦；这里该点积为 -projected_gravity_z。
        upright = (
            -robot.data.projected_gravity_b.torch[:, 2]
            > math.cos(maximum_tilt)
        )

        # 根节点直立不代表胸部也回正，因此单独检查躯干。
        torso_upright = torch.ones_like(upright)

        if torso_cfg is not None:
            torso_quat = robot.data.body_link_pose_w.torch[
                :, torso_cfg.body_ids, 3:7
            ]
            torso_up_cosine = (
                1.0
                - 2.0 * (
                    torso_quat[..., 0].square()
                    + torso_quat[..., 1].square()
                )
            )
            torso_upright = (
                torso_up_cosine > math.cos(maximum_torso_tilt)
            ).all(dim=-1)

        # 根节点三维线速度和三维角速度的 L2 范数，形状均为 [num_envs]。
        linear_speed = torch.linalg.vector_norm(
            robot.data.root_lin_vel_w.torch,
            dim=-1,
        )

        angular_speed = torch.linalg.vector_norm(
            robot.data.root_ang_vel_w.torch,
            dim=-1,
        )

        if maximum_knee_angle is None:
            # 膝角只作诊断，不参与成功判定。
            knees_straight = torch.ones_like(
                height,
                dtype=torch.bool,
            )
        else:
            if (
                not math.isfinite(float(maximum_knee_angle))
                or maximum_knee_angle <= 0.0
            ):
                raise ValueError(
                    "maximum_knee_angle 必须为正有限数或 None"
                )

            knee_angles = robot.data.joint_pos.torch[
                :, asset_cfg.joint_ids
            ]
            knees_straight = (
                knee_angles.abs().amax(dim=-1)
                < maximum_knee_angle
            )

        feet_contact = torch.stack(
            [
                ground_contact_force(env, cfg) > force_threshold
                for cfg in ground_sensor_cfgs
            ],
            dim=-1,
        ).all(dim=-1)

        # 启用的条件必须同时成立，当前仿真步才算“有效站立”：
        # 1. 根节点高度超过 minimum_height；
        # 2. 机器人整体倾斜角小于 maximum_tilt；
        # 3. 躯干倾斜角小于 maximum_torso_tilt（未配置 torso_cfg 时默认通过）；
        # 4. 根节点线速度小于 maximum_linear_speed；
        # 5. 根节点角速度小于 maximum_angular_speed；
        # 6. 仅当 maximum_knee_angle 非 None 时，检查左右膝关节角度；
        # 7. 所有配置的足部接触传感器都检测到足够大的接触力。
        #
        # 只有 valid 连续保持 hold_time 秒，最终才会判定为起身成功。
        common_valid = (
            (height >= minimum_height)
            & upright
            & torso_upright
            & (linear_speed < maximum_linear_speed)
            & knees_straight
            & feet_contact
        )

        if "walk_probability" in getattr(env.cfg, "goal_mode_cfg", {}):
            from .goal_mode import standing_hold_mask
            common_valid &= standing_hold_mask(env)
        valid = common_valid & (angular_speed < maximum_angular_speed)

        # 同一环境步被重复查询时，不重复累计。
        new_step = (
            env.episode_length_buf != self._last_step
        )

        # 只有辅助课程放宽角速度。正式计时、状态机和末态统计仍使用 valid。
        assist = getattr(env, "_getup_assist", None)
        if getattr(assist, "curriculum_angular_limit", None) is not None:
            assist.observe_curriculum(common_valid, angular_speed, new_step)

        # 有效时计数加一，无效时清零，从而要求站立状态必须连续保持。
        updated = torch.where(
            valid,
            self._hold_steps + 1,
            torch.zeros_like(self._hold_steps),
        )

        # 只在进入新的环境步时写回计数结果：
        # - new_step=True：采用 updated，使有效环境加一、无效环境归零；
        # - new_step=False：保留原计数，避免同一仿真步被多次查询时重复累加。
        # [:] 表示原地更新已有张量，保持管理器内部状态张量本身不变。
        self._hold_steps[:] = torch.where(
            new_step,
            updated,
            self._hold_steps,
        )

        # 保存本次查询对应的 episode 步数。
        self._last_step.copy_(env.episode_length_buf)

        # 将要求保持的秒数换算成仿真步数，向上取整保证时长不少于 hold_time。
        required_steps = math.ceil(
            hold_time / env.step_dt
        )

        # 每个环境独立返回是否已经连续站稳足够长时间。
        return self._hold_steps >= required_steps


# 以下函数保留原模块路径，供 v1.3 任务和历史配置解析。
# V140 的站立、行走见 locomotion/locomotion.py，早停见 getup/goal_mode.py。
def goal_standing_tracking_reward(env):
    from .goal_mode import goal_state, STANDING
    s = goal_state(env)
    cfg = env.cfg.goal_tracking_cfg
    vel = env.scene['robot'].data.root_link_vel_w.torch
    stable = torch.exp(-vel[:, :3].square().sum(-1) / cfg['linear_sigma']**2
                    - vel[:, 3:].square().sum(-1) / cfg['angular_sigma']**2)
    feet = torch.stack([ground_contact_force(env, SceneEntityCfg(side + '_foot_ground_contact')) > 5.
                        for side in ('left', 'right')], -1).all(-1).float()
    # Still one [0,1] task score, not a second old-style standing bonus.
    quality = (
        goal_pose_score(env)
        * (.25 + .75 * stable)
        * (.25 + .75 * feet)
    )
    value = quality * (s.reward_mode == STANDING)
    s.standing_reward.copy_(value)
    return value


def goal_balance_pose_reward(env):
    """V140 受扰恢复只跟踪与起身相同的根高、根部和胸部直立度。"""
    from .goal_mode import goal_state, BALANCE_RECOVERY
    s = goal_state(env)
    value = goal_pose_score(env) * (s.reward_mode == BALANCE_RECOVERY)
    s.balance_reward.copy_(value)
    return value


def goal_balance_tracking_reward(env):
    """受扰平衡恢复：保持高度与直立，允许摆臂、迈步。"""
    from .goal_mode import goal_state, BALANCE_RECOVERY
    s = goal_state(env)
    cfg = env.cfg.goal_tracking_cfg
    robot = env.scene["robot"]
    vel = robot.data.root_link_vel_w.torch
    # 恢复阶段允许一定运动，只对过大的速度逐渐降分。
    linear_speed = vel[:, :3].norm(dim=-1)
    angular_speed = vel[:, 3:].norm(dim=-1)
    linear_excess = (linear_speed - cfg["balance_linear_allowance"]).clamp_min(0.0)
    angular_excess = (angular_speed - cfg["balance_angular_allowance"]).clamp_min(0.0)
    motion_quality = torch.exp(
        -(linear_excess / cfg["balance_linear_sigma"]).square()
        -(angular_excess / cfg["balance_angular_sigma"]).square()
    )
    # 单脚与双脚支撑同等处理，允许迈步时转换支撑脚。
    foot_contact = torch.stack(
        [ground_contact_force(env, SceneEntityCfg(side + "_foot_ground_contact"),) > 5.0 for side in ("left", "right")],
        dim=-1,
    )
    any_foot = foot_contact.any(dim=-1).float()
    support_floor = cfg["balance_support_floor"]
    support_quality = (support_floor + (1.0 - support_floor) * any_foot)
    motion_floor = cfg["balance_motion_floor"]
    quality = (
        goal_pose_score(env)
        * (
            motion_floor
            + (1.0 - motion_floor) * motion_quality
        )
        * support_quality
    )
    value = quality * (
        s.reward_mode == BALANCE_RECOVERY
    )
    s.balance_reward.copy_(value)
    return value


# 扰动
def perturb_standing_velocity(
    env,
    env_ids,
    probability: float = 0.35,
    min_delta_v: float = 0.15,
    max_delta_v: float = 0.35,
    ground_sensor_cfgs: tuple[SceneEntityCfg, SceneEntityCfg] = (),
):
    """只推扰已接近站稳的机器人；保留原有竖直和角速度。"""
    robot = env.scene["robot"]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)

    height = robot.data.root_pos_w.torch[env_ids, 2] - env.scene.env_origins[env_ids, 2]
    root_up = -robot.data.projected_gravity_b.torch[env_ids, 2]
    velocity = robot.data.root_link_vel_w.torch[env_ids]

    feet_grounded = torch.stack(
        [
            current_ground_contact_force(env, cfg)[env_ids] > 5.0
            for cfg in ground_sensor_cfgs
        ],
        dim=-1,
    ).all(dim=-1)

    eligible = (
        (height > 0.60)
        & (root_up > math.cos(math.radians(15.0)))
        & (velocity[:, :2].norm(dim=-1) < 0.20)
        & (torch.rand(len(env_ids), device=env.device) < probability)
        & feet_grounded
    )
    selected = env_ids[eligible]
    if selected.numel() == 0:
        return

    new_velocity = robot.data.root_link_vel_w.torch[selected].clone()
    previous_velocity = new_velocity.clone()
    angle = 2.0 * math.pi * torch.rand(len(selected), device=env.device)
    magnitude = min_delta_v + (max_delta_v - min_delta_v) * torch.rand(
        len(selected), device=env.device
    )
    new_velocity[:, 0] += magnitude * angle.cos()
    new_velocity[:, 1] += magnitude * angle.sin()
    robot.write_root_link_velocity_to_sim_index(
        root_velocity=new_velocity,
        env_ids=selected,
    )
    # 仅在 SuperMimic 正在采集转移时记录。
    # 不改变普通 PPO 环境的行为。
    if getattr(env, "_wm_capture_active", False):
        env._wm_interval_delta_velocity[selected] += (
            new_velocity - previous_velocity
        )
        env._wm_interval_push_mask[selected] = True

# 终止与成功条件
def out_of_bounds(
    env,
    max_distance: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """机器人离开自己的实验区域时结束 episode。"""
    robot = env.scene[asset_cfg.name]

    # 根位置减去所属环境原点，得到机器人相对于自己出生区域的位置。
    relative_position = robot.data.root_pos_w.torch - env.scene.env_origins

    # 只计算水平面 xy 距离；超过允许半径时返回 True。
    return (
        torch.linalg.vector_norm(
            relative_position[:, :2],
            dim=-1,
        )
        > max_distance
    )

# ET
class NoHeightProgress(ManagerTermBase):
    """首次成功之前，骨盆高度长期无新进展则终止。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        for name, default in (("min_progress", 0.02), ("grace_time", 8.0), ("patience", 4.0)):
            value = float(cfg.params.get(name, default))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须为正的有限数")
        self._best_height = torch.full((env.num_envs,), -torch.inf, device=env.device)
        self._last_improvement = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._best_height[ids] = -torch.inf
        self._last_improvement[ids] = 0.0

    def __call__(self, env, min_progress=0.02, grace_time=8.0, patience=4.0):
        height = env.scene["robot"].data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
        elapsed = env.episode_length_buf * env.step_dt
        improved = height >= self._best_height + min_progress
        self._best_height[improved] = height[improved]
        self._last_improvement[improved] = elapsed[improved]
        return (
            ~env._getup_progress_snapshot["succeeded"]
            & (elapsed >= grace_time)
            & (elapsed - self._last_improvement >= patience)
        )
