"""V140 专项训练。环境配额固定，普通起身的状态机与结束条件独立。"""
import math

import torch

from .getup_births import PUSH_RSI, WALK_RSI


class SpecialistSlots:
    """按出生概率分配永久槽位。普通槽位每次仍按六种起身来源的相对概率重抽。"""

    def __init__(self, env, probabilities):
        n, dt = env.num_envs, env.step_dt
        cfg = env.cfg.specialist_cfg
        self.branch = torch.zeros(n, device=env.device, dtype=torch.long)
        order = torch.randperm(n, device=env.device)
        walk = round(n * probabilities[WALK_RSI])
        push = min(n - walk, round(n * probabilities[PUSH_RSI]))
        self.branch[order[:walk]] = WALK_RSI
        self.branch[order[walk:walk + push]] = PUSH_RSI
        self.active = self.branch != 0
        self.only_specialists = walk + push == n
        self.weights = torch.tensor(probabilities, dtype=torch.float64, device=env.device)
        self.weights[[WALK_RSI, PUSH_RSI]] = 0
        if not self.only_specialists and self.weights.sum() <= 0:
            raise ValueError("固定配额需要普通起身来源")
        self.walk_steps = math.ceil(cfg["walk_s"] / dt)
        self.reserve = math.ceil(cfg["walk_stand_s"] / dt)
        push_steps = math.ceil(cfg["push_s"] / dt)
        c = env.cfg.goal_mode_cfg
        if not 0 <= cfg["walk_stand_s"] < cfg["walk_s"] - c["walk_accel_s"] - c["walk_decel_s"]:
            raise ValueError("Walk RSI 时长不足以完成加减速")
        p = env.cfg.push_curriculum_cfg
        if cfg["push_s"] <= p["rsi_time_range"][1] + p["recovery_timeout"]:
            raise ValueError("Push RSI 时长不足以评估首次推扰")
        self.limit = torch.where(self.branch == WALK_RSI, self.walk_steps, push_steps)
        self.remaining = self.limit.clone()

    def draw(self, ids):
        self.remaining[ids] = self.limit[ids]
        if self.only_specialists:
            return self.branch[ids]
        ordinary = torch.multinomial(self.weights, len(ids), replacement=True)
        return torch.where(self.active[ids], self.branch[ids], ordinary)


def sample_births(env, ids, probabilities):
    if getattr(env.cfg, "specialist_cfg", None) and (probabilities[WALK_RSI] or probabilities[PUSH_RSI]):
        if not hasattr(env, "_specialists"):
            with torch.inference_mode(False):
                env._specialists = SpecialistSlots(env, probabilities)
        return env._specialists.draw(ids)
    weights = torch.as_tensor(probabilities, dtype=torch.float64, device=env.device)
    return torch.multinomial(weights, len(ids), replacement=True)


def critic_context(env):
    """专项任务及剩余时间仅对价值网络可见，普通任务三个量均为零。"""
    slots = getattr(env, "_specialists", None)
    if slots is None:
        return torch.zeros(env.num_envs, 3, device=env.device)
    return torch.stack((
        slots.branch == WALK_RSI, slots.branch == PUSH_RSI,
        slots.remaining / slots.limit * slots.active,
    ), dim=-1)


def ordinary_timeout(env):
    # RSL-RL 首次 rollout 会随机化 episode_length_buf，专项使用独立时钟。
    expired = env.episode_length_buf >= env.max_episode_length
    slots = getattr(env, "_specialists", None)
    return expired if slots is None else expired & ~slots.active


def specialist_end(env):
    """明确的有限时域终点或确认倒地。进入 Balance 本身不终止。"""
    from .goal_mode import RECOVERY, goal_state
    slots = getattr(env, "_specialists", None)
    if slots is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    modes = goal_state(env).mode
    done = slots.active & ((modes == RECOVERY) | (slots.remaining <= 0))
    push = getattr(env, "_push_curriculum", None)
    if push is not None:
        hold = env._getup_progress_snapshot["hold_seconds"]
        done |= (slots.branch == PUSH_RSI) & push.rsi_timeout(modes, hold)
    return done
