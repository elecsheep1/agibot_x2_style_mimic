"""站立和行走共用速度跟踪，分配结果保留至回合结束。"""
import math

import torch
from isaaclab.managers import SceneEntityCfg

from ..getup.getup import current_ground_contact_force, goal_pose_score
from ..getup.getup_births import WALK_RSI
from ..getup.goal_mode import LOCOMOTION, RECOVERY, goal_state


def smoothstep(x):
    x = x.clamp(0.0, 1.0)
    return x.square() * (3.0 - 2.0 * x)


def command_gain(state, cfg, dt):
    """加速从每次恢复开始计时，减速使用距绝对截止点的剩余步数。"""
    acceleration = smoothstep((state.walk_steps + 1) * dt / cfg["walk_accel_s"])
    braking = smoothstep(state.walk_end * dt / cfg["walk_decel_s"])
    return acceleration * braking * state.walk_active


def velocity_command_observation(env, command_name="base_velocity"):
    gain = command_gain(goal_state(env), env.cfg.goal_mode_cfg, env.step_dt)
    return env.command_manager.get_command(command_name) * gain[:, None]


def update_locomotion(env, state, height, min_up, supported, speed, spin):
    """站稳后仅分配一次任务。重摔需重新站稳，轻度失稳等 Balance 返回。"""
    cfg = env.cfg.goal_mode_cfg
    dt = env.step_dt
    assist = env._getup_assist
    remaining = env.max_episode_length - env.episode_length_buf
    # 用整数控制步计时，完整保留启停、有效巡航和末段站立时间。
    def steps(seconds):
        return math.ceil(seconds / dt - 1e-8)

    left = remaining - steps(cfg["walk_final_standing_s"])
    slots = getattr(env, "_specialists", None)
    # 落地时状态机已清除行走资格，但本回合的专项身份保持至 reset。
    dedicated_walk = state.walk_rsi if slots is None else slots.branch == WALK_RSI
    if slots is not None:
        left = torch.where(dedicated_walk, slots.remaining - slots.reserve, left)
    ramps = steps(cfg["walk_accel_s"]) + steps(cfg["walk_decel_s"])
    snapshot = getattr(env, "_getup_progress_snapshot", None)
    hold = snapshot["hold_seconds"] if snapshot is not None else torch.zeros_like(height)

    ready = (state.mode == LOCOMOTION) & (state.succeeded | state.walk_rsi)
    eligible = (
        ready & ~state.walk_decided & (state.reward_mode == LOCOMOTION)
        & (assist.episode_stage == len(assist.levels) - 1)
        & (assist.episode_force == 0.0)
        & (hold + 1e-6 >= cfg["walk_hold_s"])
        & supported & (height >= cfg["enter_height"])
        & (min_up >= math.cos(math.radians(cfg["enter_tilt_deg"])))
        & (speed <= cfg["enter_speed"]) & (spin <= cfg["enter_spin"])
        & (state.exit_s == 0)
        & (remaining >= steps(cfg["walk_min_remaining_s"]))
        & (left >= ramps + steps(1.0))
    )

    # 两个独立随机数在 reset 时预采样，任务解锁前不对 Actor 暴露。
    state.walk_decided |= eligible
    state.walk_started |= eligible & (state.walk_draw < cfg["walk_probability"])
    course = getattr(env, "_push_curriculum", None)
    if course is not None and course.active:
        state.natural_push |= eligible & (state.push_draw < course.cfg["push_probability"])

    # 暂停期间截止时间照常推进，剩余时间不足时不再从零启动。
    state.walk_end.copy_(torch.where(state.walk_started, left.clamp_min(0), 0))
    pending = state.walk_end > 0
    state.walk_interrupted |= state.walk_active & ~ready
    state.walk_fell |= (pending | dedicated_walk) & (state.mode == RECOVERY)
    # 首次分配遵守 walk_min_remaining_s，恢复时至少要容纳完整加减速。
    enough = left >= ramps
    active = ready & pending & (state.walk_active | enough)
    state.walk_resumed |= state.walk_interrupted & active
    state.walk_steps.copy_(torch.where(active & state.walk_active, state.walk_steps + 1, 0))
    state.walk_active.copy_(active)


_FEET = tuple(SceneEntityCfg(side + "_foot_ground_contact") for side in ("left", "right"))


def sole_slip_speed(quat, velocity):
    """World horizontal speed at an estimated support point on each V140 sole."""
    # xyzw. Third row of R gives the vertical slope along each sole axis.
    x, y, z, w = quat.unbind(-1)
    slope_x = 2 * (x*z - w*y)
    slope_y = 2 * (y*z + w*x)
    # V140 contact boxes span x=[-0.0705, 0.1502], y=±0.065 m.
    # Blend toward the loaded edge without jumping corners near flat contact.
    offset = torch.stack((
        0.03985 - 0.11035 * torch.tanh(slope_x / 0.05),
        -0.065 * torch.tanh(slope_y / 0.05),
        torch.full_like(x, -0.074),
    ), dim=-1)
    xyz = quat[..., :3]
    twice_cross = 2 * torch.linalg.cross(xyz, offset)
    r = offset + w[..., None] * twice_cross + torch.linalg.cross(xyz, twice_cross)
    point_vel = velocity[..., :3] + torch.linalg.cross(velocity[..., 3:], r)
    return point_vel[..., :2].norm(dim=-1)


def swing_touchdown(steps, feet, moving, dt, minimum, cap):
    """仅结算行走中完整的支撑、摆腿、首次落地序列，返回每脚时长和归一化得分。"""
    if not 0.0 <= minimum < cap or not math.isfinite(cap):
        raise ValueError("Expected 0 <= air_time_min_s < air_time_cap_s < infinity")

    # -1 未见支撑，0 正在支撑，正数为连续离地步数。RSI 半步不算完整摆腿。
    valid = moving[:, None] & feet.any(dim=1, keepdim=True)
    landed = valid & feet & (steps > 0)
    duration = torch.where(landed, steps, 0).float() * dt
    score = ((duration - minimum) / (cap - minimum)).clamp(0.0, 1.0)

    # 双脚腾空、停车或切出行走后，必须先重新接触地面才能开始计时。
    airborne = torch.where(steps >= 0, steps + 1, -1)
    steps.copy_(torch.where(valid, torch.where(feet, 0, airborne), -1))
    return duration, score


def locomotion_tracking_reward(
    env,
    linear_sigma_min: float = 0.25,
    linear_sigma_max: float = 0.50,
    contact_weight: float = 0.10,
    contact_window_s: float = 0.20,
    stand_threshold: float = 0.10,
    angular_std: float = 0.50,
    linear_weight: float = 0.65,
    angular_weight: float = 0.15,
    pose_weight: float = 0.30,
    contact_threshold: float = 5.0,
    moving_contact_weight: float = 0.45,
    air_time_min_s: float = 0.10,
    air_time_cap_s: float = 0.46,
    air_time_bonus: float = 0.03,
):
    """以零速度指令表示站立。速度、姿态和支撑评分共用同一个任务权重。"""
    state = goal_state(env)
    active = state.reward_mode == LOCOMOTION
    data = env.scene["robot"].data
    command = state.reward_command

    # ==================== 机身坐标系速度跟踪 ====================
    target_speed = command[:, :2].norm(dim=1)
    sigma = linear_sigma_min + (linear_sigma_max - linear_sigma_min) * smoothstep(target_speed / 0.6)
    velocity = data.root_lin_vel_b.torch[:, :2]
    error = (velocity - command[:, :2]).norm(dim=1)
    yaw_error = (data.root_ang_vel_b.torch[:, 2] - command[:, 2]).abs()
    linear = torch.exp(-(error / sigma).square())
    angular = torch.exp(-(yaw_error / angular_std).square())
    moving = active & (command.norm(dim=1) >= stand_threshold)
    tracking = env.cfg.goal_tracking_cfg
    pose = torch.where(
        moving,
        goal_pose_score(env, pose_cfg=tracking["locomotion"]),
        goal_pose_score(env, pose_cfg=tracking["standing"]),
    )

    # ==================== CReF 单支撑历史 ====================
    forces = [current_ground_contact_force(env, cfg) for cfg in _FEET]
    feet = torch.stack(forces, dim=1) > contact_threshold
    single = feet[:, 0] ^ feet[:, 1]
    window = max(1, math.ceil(contact_window_s / env.step_dt - 1e-8))
    left = state.single_contact_left
    left.copy_(torch.where(moving, torch.where(single, window, (left - 1).clamp_min(0)), 0))
    contact = ~moving | (left > 0)

    # ==================== 落脚事件 ====================
    # 与速度跟踪使用同一步的模式和指令。仅对事件项抵消 RewardManager 的 dt。
    duration, score = swing_touchdown(
        state.swing_steps, feet, moving, env.step_dt, air_time_min_s, air_time_cap_s
    )
    touchdown = air_time_bonus * score.sum(dim=1)

    reward = active * (
        linear_weight * linear
        + angular_weight * angular
        + pose_weight * pose
        # 零指令保留常量项，理想站立总分仍为 1.20。
        + torch.where(moving, moving_contact_weight * contact.float(), contact_weight)
        + touchdown / env.step_dt
    )
    state.locomotion_reward.copy_(reward)

    # ==================== 终止前采样，按有效控制步加权 ====================
    tolerance = env.cfg.goal_mode_cfg["walk_tracking_tolerance"]
    state.moving_steps.add_(moving.long())
    state.tracked_steps.add_((moving & single.logical_or(left > 0) & (error < tolerance)).long())
    state.walk_distance.add_(moving * velocity[:, 0] * env.step_dt)
    env._walk_sample = torch.stack((
        moving.float(), command[:, 0], velocity[:, 0], error, yaw_error,
        single.float(), contact.float(), feet.all(dim=1).float(),
        (duration > 0).sum(dim=1).float(), duration.sum(dim=1), touchdown,
    ), dim=1).detach()
    env._stand_sample = torch.stack(((active & ~moving).float(), velocity.norm(dim=1)), dim=1)
    return reward


def standing_joint_deviation(env, asset_cfg: SceneEntityCfg):
    """零速 Locomotion 的关节角误差平方和，使用执行动作时的指令。"""
    from .walk_rsi import standing_first_frame

    state = goal_state(env)
    robot = env.scene[asset_cfg.name]
    if not hasattr(env, "_standing_target_q"):
        frame = standing_first_frame(env.cfg.walk_rsi_cfg["manifest"], robot.joint_names, env.device)
        env._standing_target_q = frame[7:][asset_cfg.joint_ids]
    threshold = env.cfg.rewards.locomotion_tracking.params["stand_threshold"]
    standing = (state.reward_mode == LOCOMOTION) & (state.reward_command.norm(dim=1) < threshold)
    error = robot.data.joint_pos.torch[:, asset_cfg.joint_ids] - env._standing_target_q
    return standing.float() * error.square().sum(dim=1)


def foot_slip_penalty(env, slip_allowance: float = 0.08, slip_sigma: float = 0.30):
    """仅计入接触脚的滑移，使用脚底点速度而非踝关节中心速度。"""
    robot = env.scene["robot"]
    feet = [robot.body_names.index(side + "_ankle_roll_link") for side in ("left", "right")]
    quat = robot.data.body_link_pose_w.torch[:, feet, 3:7]
    slip = sole_slip_speed(quat, robot.data.body_link_vel_w.torch[:, feet])
    contact = torch.stack([current_ground_contact_force(env, cfg) for cfg in _FEET], dim=1) > 5.0
    count = contact.sum(dim=1).clamp_min(1)
    active = goal_state(env).reward_mode == LOCOMOTION
    excess = (slip - slip_allowance).clamp_min(0.0)
    cost = 1.0 - torch.exp(-(excess / slip_sigma).square())
    env._slip_sample = torch.stack((
        (active & contact.any(dim=1)).float(), (slip * contact).sum(dim=1) / count,
    ), dim=1)
    return active * (cost * contact).sum(dim=1) / count
