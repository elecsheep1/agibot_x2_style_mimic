"""Recovery, Locomotion and BalanceRecovery. Update before rewards."""
import math
import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from .getup import ground_contact_force

RECOVERY, LOCOMOTION, BALANCE_RECOVERY = 0, 1, 2
STANDING = LOCOMOTION  # 旧环境兼容名称

class GoalModeState:
    def __init__(self, n, device):
        with torch.inference_mode(False):
            self.mode = torch.zeros(n, dtype=torch.long, device=device)
            self.succeeded = torch.zeros(n, dtype=torch.bool, device=device)
            self.enter_s = torch.zeros(n, device=device)
            self.exit_s = torch.zeros(n, device=device)
            # Snapshots survive automatic reset; used by this transition's rewards/AMP.
            self.reward_mode = self.mode.clone()
            self.next_mode = self.mode.clone()
            self.recovery_reward = torch.zeros(n, device=device)
            self.standing_reward = torch.zeros(n, device=device)
            self.balance_reward = torch.zeros(n, device=device)
            self.locomotion_reward = torch.zeros_like(self.balance_reward)
            self.single_contact_left = torch.zeros_like(self.mode)
            self.walk_rsi = torch.zeros_like(self.succeeded)
            self.walk_steps = torch.zeros_like(self.mode)
            self.natural_push = torch.zeros_like(self.succeeded)
            self.push_sent = torch.zeros_like(self.succeeded)
            self.push_draw = torch.ones_like(self.enter_s)
            self.reward_command = torch.zeros((n, 3), device=device)
            self.walk_end = torch.zeros_like(self.mode)
            self.walk_interrupted = torch.zeros_like(self.succeeded)
            self.walk_resumed = torch.zeros_like(self.succeeded)
            self.walk_fell = torch.zeros_like(self.succeeded)
            self.walk_distance = torch.zeros_like(self.enter_s)
            self.moving_steps = torch.zeros_like(self.mode)
            self.tracked_steps = torch.zeros_like(self.mode)
            self.walk_active = torch.zeros_like(self.succeeded)
            self.walk_draw = torch.ones_like(self.enter_s)
            self.walk_started = torch.zeros_like(self.succeeded)
            self.walk_decided = torch.zeros_like(self.succeeded)
            self.recovery_age = torch.zeros(n, device=device)
            self.best_height = torch.full((n,), -torch.inf, device=device)
            self.idle_s = torch.zeros(n, device=device)

    @torch.no_grad()
    def update(self, height, root_up, torso_up, supported, speed, spin, dt, cfg):
        old = self.mode.clone()

        min_up = torch.minimum(root_up, torso_up)

        # 基本站稳：Recovery -> Standing。
        enter = (
            (height >= cfg["enter_height"])
            & (min_up >= math.cos(math.radians(cfg["enter_tilt_deg"])))
            & supported
            & (speed <= cfg["enter_speed"])
            & (spin <= cfg["enter_spin"])
        )

        # 严重失稳优先级最高。
        severe = (
            (height < cfg["severe_exit_height"])
            | (
                min_up
                < math.cos(math.radians(cfg["severe_exit_tilt_deg"]))
            )
        )

        # 移动时允许起步前倾，静止时保持原门槛。严重失稳始终优先。
        tilt_limit = math.cos(math.radians(cfg["balance_enter_tilt_deg"]))
        if "moving_tilt_deg" in cfg:
            tilt_limit = torch.where(
                self.walk_active,
                math.cos(math.radians(cfg["moving_tilt_deg"])),
                tilt_limit,
            )

        # V140 仅由几何状态触发，速度仍用于确认恢复稳定。
        disturbed = (height < cfg["balance_enter_height"]) | (min_up < tilt_limit)
        if "balance_enter_speed" in cfg:
            # 保留旧三模式任务的原始速度判据。
            disturbed |= (speed > cfg["balance_enter_speed"]) | (spin > cfg["balance_enter_spin"])

        # 受扰后恢复稳定：BalanceRecovery -> Standing。
        balanced = (
            (height >= cfg["balance_return_height"])
            & (
                min_up
                >= math.cos(math.radians(cfg["balance_return_tilt_deg"]))
            )
            & supported
            & (speed <= cfg["balance_return_speed"])
            & (spin <= cfg["balance_return_spin"])
        )

        # enter_s：Recovery 的站立确认计时，
        #          或 BalanceRecovery 的恢复稳定计时。
        accumulating = (
            ((old == RECOVERY) & enter)
            | ((old == BALANCE_RECOVERY) & balanced)
        )
        self.enter_s.copy_(
            torch.where(accumulating, self.enter_s + dt, 0.0)
        )

        balance_ready = self.succeeded | self.walk_rsi
        # exit_s：Standing 的轻中度失稳确认计时。
        self.exit_s.copy_(
            torch.where(
                (old == STANDING) & balance_ready & disturbed,
                self.exit_s + dt,
                0.0,
            )
        )

        new = old.clone()

        recovered = (
            (old == RECOVERY)
            & enter
            & (self.enter_s + 1e-6 >= cfg["enter_duration_s"])
        )
        new[recovered] = STANDING

        lost_balance = (
            (old == STANDING)
            & balance_ready
            & disturbed
            & (
                self.exit_s + 1e-6
                >= cfg["balance_enter_duration_s"]
            )
        )
        new[lost_balance] = BALANCE_RECOVERY

        regained_balance = (
            (old == BALANCE_RECOVERY)
            & balanced
            & (
                self.enter_s + 1e-6
                >= cfg["balance_return_duration_s"]
            )
        )
        new[regained_balance] = STANDING

        # 最后覆盖，保证严重失稳具有最高优先级。
        new[severe] = RECOVERY

        changed = new != old
        self.mode.copy_(new)
        self.enter_s[changed] = 0.0
        self.exit_s[changed] = 0.0

        # 当前动作按执行前的模式计算奖励；
        # 下一次观测使用切换后的模式。
        self.reward_mode.copy_(old)
        self.next_mode.copy_(new)

        self.recovery_reward.zero_()
        self.standing_reward.zero_()
        self.balance_reward.zero_()
        self.locomotion_reward.zero_()

        rec = old == RECOVERY
        self.recovery_age.copy_(torch.where(rec, self.recovery_age + dt, 0.))
        improved = rec & (height >= self.best_height + cfg['min_progress'])
        self.best_height.copy_(torch.where(improved, height, self.best_height))
        self.idle_s.copy_(torch.where(rec & ~improved, self.idle_s + dt, 0.))
        # Begin a fresh recovery budget on STANDING -> RECOVERY.
        fresh = changed & (new == RECOVERY)
        if "walk_probability" in cfg:
            self.succeeded[fresh] = False
            self.walk_rsi[fresh] = False
        self.recovery_age[fresh] = 0.
        self.best_height[fresh] = height[fresh]
        self.idle_s[fresh] = 0.

    def reset(self, ids, height, standing):
        self.natural_push[ids] = False
        self.push_sent[ids] = False
        self.single_contact_left[ids] = 0
        self.walk_end[ids] = 0
        self.walk_interrupted[ids] = 0
        self.walk_resumed[ids] = 0
        self.walk_fell[ids] = 0
        self.walk_distance[ids] = 0
        self.moving_steps[ids] = 0
        self.tracked_steps[ids] = 0
        self.walk_rsi[ids] = False
        self.walk_active[ids] = 0
        self.walk_started[ids] = False
        self.walk_decided[ids] = False
        self.walk_steps[ids] = 0
        self.mode[ids] = standing.long()
        self.succeeded[ids] = False
        self.enter_s[ids] = 0.
        self.exit_s[ids] = 0.
        self.recovery_age[ids] = 0.
        self.best_height[ids] = height
        self.idle_s[ids] = 0.
        # Do NOT clear reward_mode/next_mode/reward snapshots here.


def read_goal_geometry(env):
    robot = env.scene['robot']
    h = robot.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    root_up = -robot.data.projected_gravity_b.torch[:, 2]
    torso = robot.data.body_link_pose_w.torch[:, robot.body_names.index('torso_link'), 3:7]
    torso = torso / torso.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    torso_up = 1. - 2. * torso[:, :2].square().sum(-1)
    return h, root_up, torso_up


def goal_state(env):
    if not hasattr(env, '_goal_state'):
        env._goal_state = GoalModeState(env.num_envs, env.device)
    return env._goal_state


def standing_hold_mask(env):
    """基本站稳确认期间即可累计严格站稳时间，Balance 恢复计时独立。"""
    state = goal_state(env)
    confirming = (state.mode == RECOVERY) & (state.enter_s > 0)
    return confirming | (state.mode == LOCOMOTION)


def goal_observation(env):
    s = goal_state(env)
    c = env.cfg.goal_mode_cfg

    enter_duration = torch.where(
        s.mode == BALANCE_RECOVERY,
        torch.full_like(
            s.enter_s,
            c["balance_return_duration_s"],
        ),
        torch.full_like(
            s.enter_s,
            c["enter_duration_s"],
        ),
    )

    features = torch.cat(
        (
            torch.nn.functional.one_hot(
                s.mode, num_classes=3
            ).float(),
            (
                s.enter_s / enter_duration
            ).clamp(0.0, 1.0)[:, None],
            (
                s.exit_s / c["balance_enter_duration_s"]
            ).clamp(0.0, 1.0)[:, None],
            s.succeeded.float()[:, None],
        ),
        dim=-1,
    )


    if "walk_probability" in c:
        # 仅供 Critic 区分待分配、暂停、已结束及静止任务。
        pending = s.walk_started & (s.walk_end > 0)
        flags = torch.stack((s.walk_decided, s.walk_started, pending), dim=-1)
        features = torch.cat((features, flags.float()), dim=-1)
    return features


def recovery_clock_observation(env):
    s = goal_state(env); c = env.cfg.goal_mode_cfg
    h, _, _ = read_goal_geometry(env)
    return torch.stack(((s.recovery_age / c['grace_time']).clamp(0, 2),
                        (s.idle_s / c['patience']).clamp(0, 2),
                        (s.best_height - h).nan_to_num().clamp(-1, 1)), -1)


def update_goal_mode(env):
    s = goal_state(env); c = env.cfg.goal_mode_cfg
    h, ru, tu = read_goal_geometry(env)
    feet = torch.stack([ground_contact_force(env, SceneEntityCfg(side + '_foot_ground_contact')) > 5.
                        for side in ('left', 'right')], -1).all(-1)
    vel = env.scene['robot'].data.root_link_vel_w.torch
    speed, spin = vel[:, :3].norm(dim=-1), vel[:, 3:].norm(dim=-1)
    if "walk_probability" in c:
        from ..locomotion.locomotion import update_locomotion, velocity_command_observation

        # 切换前保存本步指令，避免使用下一步指令计算当前奖励。
        s.reward_command.copy_(velocity_command_observation(env))

    s.update(h, ru, tu, feet, speed, spin, env.step_dt, c)
    if "walk_probability" in c:
        update_locomotion(env, s, h, torch.minimum(ru, tu), feet, speed, spin)
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def reset_goal_mode(env, ids):
    s = goal_state(env); c = env.cfg.goal_mode_cfg
    h, ru, tu = read_goal_geometry(env)
    # Preserve the original RSI initialization: upright reference births train
    # Standing immediately instead of first executing the Recovery policy.
    # Use geometry only: reset contact reports still belong to the old pose.
    upright = ((h[ids] >= c['enter_height'])
            & (ru[ids] >= math.cos(math.radians(c['enter_tilt_deg'])))
            & (tu[ids] >= math.cos(math.radians(c['enter_tilt_deg']))))
    s.reset(ids, h[ids], upright)
    if "walk_probability" in c:
        s.walk_draw[ids] = torch.rand_like(h[ids])
        s.push_draw[ids] = torch.rand_like(h[ids])



def no_height_progress_in_recovery(env):
    s = goal_state(env); c = env.cfg.goal_mode_cfg
    # Once a hold towards STANDING is progressing, don't terminate one step early.
    return ((s.mode == RECOVERY) & (s.recovery_age >= c['grace_time'])
            & (s.idle_s >= c['patience']) & (s.enter_s <= 0.))

