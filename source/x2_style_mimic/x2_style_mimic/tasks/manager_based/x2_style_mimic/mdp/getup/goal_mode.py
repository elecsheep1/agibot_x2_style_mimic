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
            # 回合资格永久锁存；当前任务就绪标志在摔倒时单独清空。
            self.ever_succeeded = torch.zeros_like(self.succeeded)
            self.fallen_s = torch.zeros(n, device=device)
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
            self.push_rsi = torch.zeros_like(self.succeeded)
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
    def update(self, height, root_up, torso_up, supported, speed, spin, dt, cfg, *, torso_height=None):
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

        # 首次站稳之前仍按旧高度或倾角立即回到起身。
        severe = (
            (height < cfg["severe_exit_height"])
            | (
                min_up
                < math.cos(math.radians(cfg["severe_exit_tilt_deg"]))
            )
        )

        # 仅旧配置为移动单独设置倾角门槛。
        tilt_limit = math.cos(math.radians(cfg["balance_enter_tilt_deg"]))
        if "moving_tilt_deg" in cfg:
            tilt_limit = torch.where(
                self.walk_active,
                math.cos(math.radians(cfg["moving_tilt_deg"])),
                tilt_limit,
            )

        # V140 仅由几何状态触发。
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
        )
        if not cfg.get("balance_return_pose_only", False):
            # 旧任务仍需双脚支撑、线速度和角速度全部达标。
            balanced &= (
                supported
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

        protection = "fallen_root_height" in cfg
        balance_ready = self.succeeded | self.walk_rsi | self.push_rsi
        if protection:
            if torso_height is None:
                raise ValueError("V140 fall detection requires ground-relative torso height")
            self.ever_succeeded |= self.succeeded
            balance_ready |= self.ever_succeeded
            # 从首次满足三项条件的物理状态开始计时，跨 Locomotion -> Balance 连续累计。
            fallen = (
                balance_ready & (old != RECOVERY)
                & (height < cfg["fallen_root_height"])
                & (torso_height < cfg["fallen_torso_height"])
                & (torso_up.abs() < cfg["fallen_max_abs_up"])
            )
            self.fallen_s.copy_(torch.where(fallen, self.fallen_s + dt, 0.0))
            severe = (severe & ~balance_ready) | (
                (old == BALANCE_RECOVERY)
                & (self.fallen_s + 1e-6 >= cfg["fallen_duration_s"])
            )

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

        if protection:
            self._update_progress(old, new, height, min_up, dt, cfg)
            return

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
            self.push_rsi[fresh] = False
        self.recovery_age[fresh] = 0.
        self.best_height[fresh] = height[fresh]
        self.idle_s[fresh] = 0.

    def _update_progress(self, old, new, height, min_up, dt, cfg):
        """两种恢复模式共享宽限期，只有高度和姿态同时达标才豁免停滞判定。"""
        active = new != LOCOMOTION
        # 头撑地倒置时也能抬高骨盆。根和胸均接近直立才允许清空高度纪录。
        near_standing = height >= cfg["stagnation_height"]
        if "stagnation_tilt_deg" in cfg:
            near_standing &= min_up >= math.cos(math.radians(cfg["stagnation_tilt_deg"]))
        low = active & ~near_standing
        self.recovery_age.copy_(torch.where(active, self.recovery_age + dt, 0.0))
        # 跌落过程中不把站姿高度当作下一次起身目标。
        first_low = low & ~torch.isfinite(self.best_height)
        improved = low & (height >= self.best_height + cfg["min_progress"])
        self.best_height.copy_(torch.where(first_low | improved, height, self.best_height))
        self.best_height.masked_fill_(~low, -torch.inf)
        self.idle_s.copy_(torch.where(low & ~first_low & ~improved, self.idle_s + dt, 0.0))

        # 二次落地只校准高度，不重复赠送宽限期、不清空停滞时间。
        landed = (new == RECOVERY) & (old != RECOVERY)
        self.best_height[landed] = height[landed]
        self.succeeded[landed] = False
        self.walk_rsi[landed] = False
        self.push_rsi[landed] = False
        self.fallen_s[landed] = 0.0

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
        self.push_rsi[ids] = False
        self.walk_active[ids] = 0
        self.walk_started[ids] = False
        self.walk_decided[ids] = False
        self.walk_steps[ids] = 0
        self.mode[ids] = standing.long()
        self.succeeded[ids] = False
        self.ever_succeeded[ids] = False
        self.fallen_s[ids] = 0.0
        self.enter_s[ids] = 0.
        self.exit_s[ids] = 0.
        self.recovery_age[ids] = 0.
        self.best_height[ids] = height
        self.idle_s[ids] = 0.
        # Do NOT clear reward_mode/next_mode/reward snapshots here.


def read_goal_geometry(env, *, include_torso_height=False):
    robot = env.scene['robot']
    h = robot.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    root_up = -robot.data.projected_gravity_b.torch[:, 2]
    pose = robot.data.body_link_pose_w.torch[:, robot.body_names.index("torso_link")]
    torso = pose[:, 3:7]
    torso = torso / torso.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    torso_up = 1. - 2. * torso[:, :2].square().sum(-1)
    if include_torso_height:
        return h, root_up, torso_up, pose[:, 2] - env.scene.env_origins[:, 2]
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
                        (s.best_height - h).nan_to_num(neginf=0.).clamp(-1, 1)), -1)


def update_goal_mode(env):
    s = goal_state(env); c = env.cfg.goal_mode_cfg
    h, ru, tu, chest = read_goal_geometry(env, include_torso_height=True)
    feet = torch.stack([ground_contact_force(env, SceneEntityCfg(side + '_foot_ground_contact')) > 5.
                        for side in ('left', 'right')], -1).all(-1)
    vel = env.scene['robot'].data.root_link_vel_w.torch
    speed, spin = vel[:, :3].norm(dim=-1), vel[:, 3:].norm(dim=-1)
    if "walk_probability" in c:
        from ..locomotion.locomotion import update_locomotion, velocity_command_observation

        # 切换前保存本步指令，避免使用下一步指令计算当前奖励。
        s.reward_command.copy_(velocity_command_observation(env))

    s.update(h, ru, tu, feet, speed, spin, env.step_dt, c, torso_height=chest)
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
    if "stagnation_height" in c:
        return (
            (s.mode != LOCOMOTION) & torch.isfinite(s.best_height)
            & (s.recovery_age + 1e-5 >= c["grace_time"])
            & (s.idle_s + 1e-5 >= c["patience"]) & (s.enter_s <= 0.)
        )
    # Once a hold towards STANDING is progressing, don't terminate one step early.
    return ((s.mode == RECOVERY) & (s.recovery_age >= c['grace_time'])
            & (s.idle_s >= c['patience']) & (s.enter_s <= 0.))

