"""Walk 速度跟踪任务。"""

import math
import torch

from isaaclab.managers import SceneEntityCfg

from ..getup.getup import current_ground_contact_force, goal_pose_score

from ..getup.goal_mode import (
    STANDING, BALANCE_RECOVERY,
    WALK,
    goal_state,
)


def command_gain(state, cfg, dt):
    """The first action receives a small nonzero command, with zero at the stop."""
    def ramp(x):
        x = x.clamp(0., 1.)
        return x.square() * (3. - 2. * x)

    sample = state.walk_steps + 1
    gain = ramp(sample * dt / cfg["walk_accel_s"])
    gain *= ramp((state.walk_end - sample) * dt / cfg["walk_decel_s"])
    return gain * (state.mode == WALK)


def velocity_command_observation(env, command_name: str = "base_velocity"):
    gain = command_gain(goal_state(env), env.cfg.goal_mode_cfg, env.step_dt)
    return env.command_manager.get_command(command_name) * gain[:, None]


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


def walk_velocity_tracking_reward(
    env,
    command_name: str = "base_velocity",
    linear_std: float = 0.7,
    contact_weight: float = 0.125,
    contact_window_s: float = 0.20,
    stand_threshold: float = 0.10,
    angular_std: float = 0.5,
    linear_weight: float = 0.65,
    angular_weight: float = 0.15,
    pose_weight: float = 0.20,
    contact_threshold: float = 5.0,
    slip_allowance: float = 0.08,
    slip_sigma: float = 0.30,
    slip_weight: float = 0.10,
):
    """行走阶段的速度跟踪奖励。"""

    state = goal_state(env)

    # The action was selected before update_walk advanced the clock.
    robot = env.scene["robot"]
    command = env.command_manager.get_command(command_name) * state.walk_reward_gain[:, None]
    xy = command[:, :2] - robot.data.root_lin_vel_b.torch[:, :2]
    yaw = command[:, 2] - robot.data.root_ang_vel_b.torch[:, 2]
    linear_reward = torch.exp(-xy.square().sum(-1) / linear_std**2)
    angular_reward = torch.exp(-yaw.square() / angular_std**2)

    pose_quality = goal_pose_score(env, pose_cfg=env.cfg.goal_tracking_cfg["walk"])

    pose = robot.data.body_link_pose_w.torch
    feet = [robot.body_names.index(side + "_ankle_roll_link") for side in ("left", "right")]
    slip = sole_slip_speed(pose[:, feet, 3:7], robot.data.body_link_vel_w.torch[:, feet])
    contact = torch.stack([current_ground_contact_force(env, cfg) for cfg in _FEET], -1) > contact_threshold
    slip_excess = (slip - slip_allowance).clamp_min(0.)
    per_foot = 1.0 - torch.exp(-(slip_excess / slip_sigma).square())
    slip_cost = (per_foot * contact).sum(-1) / contact.sum(-1).clamp_min(1)

    # CReF Table I: any single support in the trailing window, including this tick.
    active = state.reward_mode == WALK
    single = contact[:, 0] ^ contact[:, 1]
    window = max(1, math.ceil(contact_window_s / env.step_dt - 1e-8))
    left = state.single_contact_left
    left.copy_(torch.where(active, torch.where(single, window, (left - 1).clamp_min(0)), 0))
    stand = command.norm(dim=1) < stand_threshold
    contact_reward = stand | (left > 0)

    # Accumulate before automatic reset. Count moving Walk samples only.
    moving = active & ~stand
    vx = robot.data.root_lin_vel_b.torch[:, 0]
    env._walk_sample = torch.stack((
        moving.float(), command[:, 0], vx, xy.norm(dim=1), yaw.abs(),
        single.float(), contact_reward.float(), contact.all(dim=1).float(),
    ), dim=1).detach()

    reward = (
        contact_weight * contact_reward.float()
        + linear_weight * linear_reward
        + angular_weight * angular_reward
        + pose_weight * pose_quality
        - slip_weight * slip_cost
    )

    # 仅在 Walk 阶段生效。
    reward = reward * (
        state.reward_mode == WALK
    )

    state.walk_reward.copy_(reward)

    return reward


def update_walk(env, state, height, min_up, supported, speed, spin, tilt_rate=None):
    """Extend the base state machine before rewards and observations are read."""
    cfg = env.cfg.goal_mode_cfg
    assist = env._getup_assist
    remaining = env.max_episode_length - env.episode_length_buf
    # Progress runs after the mode update. Use the previous hold plus current stability.
    snapshot = getattr(env, "_getup_progress_snapshot", None)
    hold = snapshot["hold_seconds"] if snapshot is not None else torch.zeros_like(height)
    eligible = (
        (state.reward_mode == STANDING) & (state.mode == STANDING)
        & state.succeeded & ~state.walk_decided
        & (env._getup_birth_types != 5)
        & (assist.episode_stage == len(assist.levels) - 1)
        & (assist.episode_force == 0.0)
        & (hold + 1e-6 >= cfg["walk_hold_s"])
        & supported & (height >= cfg["enter_height"])
        & (min_up >= math.cos(math.radians(cfg["enter_tilt_deg"])))
        & (speed <= cfg["enter_speed"]) & (spin <= cfg["enter_spin"])
        & (state.exit_s == 0)
        & ((env.max_episode_length - env.episode_length_buf) * env.step_dt >= cfg["walk_min_remaining_s"])

    )
    # One draw per qualified episode. Before push unlock, its share stays quiet.
    p_walk = cfg["walk_probability"]
    p_push = cfg["natural_push_probability"]
    if not (0 <= p_walk <= 1 and 0 <= p_push <= 1 - p_walk):
        raise ValueError("Invalid walk/push probabilities")
    start = eligible & (state.walk_draw < p_walk)
    if getattr(getattr(env, "_push_curriculum", None), "active", False):
        state.natural_push |= eligible & (state.walk_draw >= p_walk) & (state.walk_draw < p_walk + p_push)
    state.walk_decided |= eligible
    state.walk_started |= start
    dt = env.step_dt
    state.walk_end[start] = remaining[start] - math.ceil(cfg["walk_final_standing_s"] / dt)
    # Use the pre-action clock even on the last transition and severe falls.
    state.walk_reward_gain.copy_(command_gain(state, cfg, dt))
    active = (state.reward_mode == WALK) & (state.mode == WALK)
    state.walk_steps.add_(active.long())
    unstable = ((height < cfg["walk_exit_height"])
                | (min_up < math.cos(math.radians(cfg["walk_exit_tilt_deg"])))
                | ((spin if tilt_rate is None else tilt_rate) > cfg["walk_exit_spin"]))
    state.exit_s.copy_(torch.where(active, torch.where(unstable, state.exit_s + dt, 0.), state.exit_s))
    lost = active & unstable & (state.exit_s + 1e-6 >= cfg["walk_exit_duration_s"])
    stopped = active & (state.walk_steps >= state.walk_end)
    settled = stopped & ~unstable & supported & (speed <= cfg["balance_return_speed"]) & (spin <= cfg["balance_return_spin"])
    state.walk_stable.copy_(torch.where(settled, state.walk_stable + dt, 0.))
    stop = settled & (state.walk_stable + 1e-6 >= cfg["walk_stop_hold_s"])
    timeout = stopped & ((state.walk_steps - state.walk_end) * dt >= cfg["walk_stop_timeout_s"])
    lost |= timeout & ~stop
    state.mode[start] = WALK
    state.mode[stop] = STANDING
    state.mode[lost] = BALANCE_RECOVERY
    state.exit_s[start | stop | lost] = 0.
    state.next_mode.copy_(state.mode)
