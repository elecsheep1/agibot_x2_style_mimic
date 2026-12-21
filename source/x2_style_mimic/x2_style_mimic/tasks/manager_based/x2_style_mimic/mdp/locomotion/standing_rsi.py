"""固定零指令站立专项。普通回合的交接快照只用于出生，不进入 AMP 正样本。"""
import math

import torch

from ..getup.getup_births import STANDING_RSI
from ..getup.goal_mode import LOCOMOTION, RECOVERY
from .walk_rsi import standing_first_frame


class StandingRSI:
    QUIET, TRANSITION, DRIFT = range(3)

    def __init__(self, env):
        cfg = env.cfg.specialist_cfg
        mix = cfg["standing_mix"]
        if (len(mix) != 3 or any(not 0 <= p <= 1 for p in mix)
                or not math.isclose(sum(mix), 1.0, abs_tol=1e-6)):
            raise ValueError("Standing RSI 需要三个非负概率且和为 1")
        self.quiet, self.transition, _ = mix
        self.low, self.high = cfg["standing_speed_range"]
        if not 0 <= self.low <= self.high < math.inf:
            raise ValueError("Standing RSI 的初速度范围无效")
        names = env.scene["robot"].joint_names
        self.static = standing_first_frame(env.cfg.walk_rsi_cfg["manifest"], names, env.device)
        self.source = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
        # 每个普通环境最多保留一条最近快照，连续切换的环境不会挤满缓存。
        self.available = torch.zeros_like(self.source, dtype=torch.bool)
        self.rows = self.static.new_zeros((env.num_envs, 13 + 2 * len(names)))

    def capture(self, env, state):
        """在自动重置前读取刚从起身切到静站的真实状态。"""
        slots = env._specialists
        ids = torch.where(
            ~slots.active & ~state.ever_succeeded
            & (state.reward_mode == RECOVERY) & (state.next_mode == LOCOMOTION)
        )[0]
        if not ids.numel():
            return

        d = env.scene["robot"].data
        pos = d.root_pos_w.torch[ids] - env.scene.env_origins[ids]
        pos[:, :2] = 0.0
        q, dq = d.joint_pos.torch[ids], d.joint_vel.torch[ids]
        limits = d.joint_pos_limits.torch[ids]
        row = torch.cat((pos, d.root_quat_w.torch[ids], d.root_link_vel_w.torch[ids], q, dq), dim=1)
        valid = (
            torch.isfinite(row).all(1)
            & (q >= limits[..., 0]).all(1) & (q <= limits[..., 1]).all(1)
            & (dq.abs() <= d.joint_vel_limits.torch[ids]).all(1)
        )
        self.rows[ids[valid]] = row[valid]
        self.available[ids[valid]] = True

    def draw(self, ids, mask, pose, velocity, q, dq):
        """沿用环境统一的出生高度偏移、动作限速起点和历史清空逻辑。"""
        chosen = ids[mask]
        if not chosen.numel():
            return
        pose[mask] = self.static[:7]
        q[mask] = self.static[7:]
        velocity[mask] = 0.
        dq[mask] = 0.
        draw = torch.rand(len(chosen), device=ids.device)
        drift = draw >= self.quiet + self.transition
        handoff = (draw >= self.quiet) & ~drift
        self.source[chosen] = self.QUIET

        # 尚无有效交接快照时，暂用安静站姿，按实际来源记账。
        pool = torch.where(self.available)[0]
        local = torch.where(mask)[0]
        if pool.numel():
            take = local[handoff]
            index = pool[torch.randint(len(pool), (len(take),), device=ids.device)]
            rows = self.rows[index]
            pose[take], velocity[take], q[take], dq[take] = rows.split(
                (7, 6, q.shape[1], dq.shape[1]), dim=1
            )
            self.source[chosen[handoff]] = self.TRANSITION

        # 小幅初速度沿参考姿态自身的前后方向，保持脚和关节的初始姿态。
        x, y, z, w = self.static[3:7]
        forward = torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z)))
        forward = forward / forward.norm().clamp_min(1e-6)
        take = local[drift]
        speed = velocity.new_empty(len(take), 1).uniform_(self.low, self.high)
        speed *= torch.empty_like(speed).bernoulli_(0.5).mul_(2).sub_(1)
        velocity[take, :2] = speed * forward
        self.source[chosen[drift]] = self.DRIFT

    def start(self, env, ids, state):
        """不伪造 succeeded，不抽取自然行走或自然推扰，不提前解锁 Balance。"""
        chosen = ids[env._getup_birth_types[ids] == STANDING_RSI]
        state.mode[chosen] = LOCOMOTION
        state.walk_decided[chosen] = True
        env.command_manager.get_command("base_velocity")[chosen] = 0.
