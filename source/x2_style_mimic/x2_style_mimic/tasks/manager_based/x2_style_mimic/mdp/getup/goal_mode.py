"""Recovery/standing modes. Stage update is a first termination term, not a reward."""
import math
import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from .getup import ground_contact_force

RECOVERY, STANDING = 0, 1

class GoalModeState:
    def __init__(self, n, device):
        with torch.inference_mode(False):
            self.mode = torch.zeros(n, dtype=torch.long, device=device)
            self.enter_s = torch.zeros(n, device=device)
            self.exit_s = torch.zeros(n, device=device)
            # Snapshots survive automatic reset; used by this transition's rewards/AMP.
            self.reward_mode = self.mode.clone()
            self.next_mode = self.mode.clone()
            self.recovery_reward = torch.zeros(n, device=device)
            self.standing_reward = torch.zeros(n, device=device)
            self.recovery_age = torch.zeros(n, device=device)
            self.best_height = torch.full((n,), -torch.inf, device=device)
            self.idle_s = torch.zeros(n, device=device)

    @torch.no_grad()
    def update(self, height, root_up, torso_up, supported, speed, spin, dt, cfg):
        old = self.mode.clone()
        enter = ((height >= cfg['enter_height'])
                & (root_up >= math.cos(math.radians(cfg['enter_tilt_deg'])))
                & (torso_up >= math.cos(math.radians(cfg['enter_tilt_deg'])))
                & supported & (speed <= cfg['enter_speed']) & (spin <= cfg['enter_spin']))
        leave = ((height < cfg['exit_height'])
                | (root_up < math.cos(math.radians(cfg['exit_tilt_deg'])))
                | (torso_up < math.cos(math.radians(cfg['exit_tilt_deg']))))
        # Severe instability bypasses the exit debounce timer.
        # Missing keys retain the previous behavior for legacy configurations.
        severe_leave = ((height < cfg.get('severe_exit_height', -math.inf))
                | (root_up < math.cos(math.radians(cfg.get('severe_exit_tilt_deg', 180.0))))
                | (torso_up < math.cos(math.radians(cfg.get('severe_exit_tilt_deg', 180.0)))))
        self.enter_s.copy_(torch.where((old == RECOVERY) & enter, self.enter_s + dt, 0.))
        self.exit_s.copy_(torch.where((old == STANDING) & leave, self.exit_s + dt, 0.))
        new = torch.where((old == RECOVERY) & (self.enter_s + 1e-6 >= cfg['enter_duration_s']), STANDING, old)
        new = torch.where((old == STANDING) & ((self.exit_s + 1e-6 >= cfg['exit_duration_s']) | severe_leave), RECOVERY, new)
        changed = new != old
        self.mode.copy_(new)
        self.enter_s[changed] = 0.
        self.exit_s[changed] = 0.
        self.reward_mode.copy_(old)  # The action was selected with this goal.
        self.next_mode.copy_(new)
        self.recovery_reward.zero_()
        self.standing_reward.zero_()
        rec = old == RECOVERY
        self.recovery_age.copy_(torch.where(rec, self.recovery_age + dt, 0.))
        improved = rec & (height >= self.best_height + cfg['min_progress'])
        self.best_height.copy_(torch.where(improved, height, self.best_height))
        self.idle_s.copy_(torch.where(rec & ~improved, self.idle_s + dt, 0.))
        # Begin a fresh recovery budget on STANDING -> RECOVERY.
        fresh = changed & (new == RECOVERY)
        self.recovery_age[fresh] = 0.
        self.best_height[fresh] = height[fresh]
        self.idle_s[fresh] = 0.

    def reset(self, ids, height, standing):
        self.mode[ids] = standing.long()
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


def goal_observation(env):
    s = goal_state(env)
    c = env.cfg.goal_mode_cfg
    # Goal + switch timers. Both actor and critic see the automaton state.
    return torch.cat((torch.nn.functional.one_hot(s.mode, 2).float(),
                    (s.enter_s / c['enter_duration_s']).clamp(0, 1)[:, None],
                    (s.exit_s / c['exit_duration_s']).clamp(0, 1)[:, None]), -1)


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
    s.update(h, ru, tu, feet, vel[:, :3].norm(dim=-1), vel[:, 3:].norm(dim=-1), env.step_dt, c)
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def reset_goal_mode(env, ids):
    s = goal_state(env); c = env.cfg.goal_mode_cfg
    h, ru, tu = read_goal_geometry(env)
    # Initialize standing RSI states immediately, avoiding forced recovery dwell.
    upright = ((h[ids] >= c['enter_height'])
            & (ru[ids] >= math.cos(math.radians(c['enter_tilt_deg'])))
            & (tu[ids] >= math.cos(math.radians(c['enter_tilt_deg']))))
    s.reset(ids, h[ids], upright)


def no_height_progress_in_recovery(env):
    s = goal_state(env); c = env.cfg.goal_mode_cfg
    # Once a hold towards STANDING is progressing, don't terminate one step early.
    return ((s.mode == RECOVERY) & (s.recovery_age >= c['grace_time'])
            & (s.idle_s >= c['patience']) & (s.enter_s <= 0.))

