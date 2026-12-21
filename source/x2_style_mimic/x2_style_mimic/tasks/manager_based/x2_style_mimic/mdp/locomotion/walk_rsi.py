"""独立行走出生课程。只在 reset 替换初态，沿用正常 Locomotion 控制与奖励。"""
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
import torch

from ..getup.getup_births import WALK_RSI


def standing_first_frame(manifest, joint_names, device):
    """读取唯一的安静站立参考首帧，按机器人关节顺序排列。"""
    manifest = Path(manifest)
    motions = json.loads(manifest.read_text())["motions"]
    entry, = [m for m in motions if m["mode"] == "locomotion" and m["reference_group"] == "original"]
    with np.load(manifest.parent / entry["file"], allow_pickle=False) as clip:
        names = clip["joint_names"].tolist()
        order = [names.index(name) for name in joint_names]
        position = clip["root_pos_w"][0].copy()
        position[:2] = 0.
        position[2] -= float(json.loads(clip["metadata_json"].item())["ground_z"])
        quat = clip["root_quat_xyzw"][0]
        frame = np.concatenate((position, quat, clip["joint_pos"][0, order]))
        if not np.isfinite(frame).all() or not np.isclose(np.linalg.norm(quat), 1., atol=1e-4):
            raise ValueError("静站参考首帧无效")
    return torch.as_tensor(frame, device=device, dtype=torch.float32)


def load_walk_frames(manifest, joint_names, dt, device):
    """按足底包围盒最低点估计接触相位，仅用于离线分桶。"""
    manifest = Path(manifest)
    motions = json.loads(manifest.read_text())["motions"]
    frames, weights = [], []
    for group in ("lafan", "bml", "lafan_medium"):
        entry, = [m for m in motions if m["mode"] == "locomotion"
                  and m["reference_group"] == group]
        with np.load(manifest.parent / entry["file"]) as clip:
            if not np.allclose(np.diff(clip["time_s"]), dt, atol=1e-5):
                raise ValueError("行走参考频率与控制周期不匹配")
            joints = clip["joint_names"].tolist()
            order = [joints.index(name) for name in joint_names]
            bodies = clip["body_names"].tolist()
            feet = [bodies.index(side + "_ankle_roll_link") for side in ("left", "right")]
            ground = float(json.loads(clip["metadata_json"].item())["ground_z"])
            z = clip["body_pos_w"][:, feet, 2] - ground
            x, y, a, w = np.moveaxis(clip["body_quat_xyzw"][:, feet], -1, 0)
            sx, sy = 2 * (x*a - w*y), 2 * (y*a + w*x)
            bottom = z + .03985*sx - .11035*abs(sx) - .065*abs(sy) - .074*(1 - 2*(x*x+y*y))
            contacts = (bottom < .012).sum(axis=1)

            pos = clip["root_pos_w"].copy()
            pos[:, :2] = 0
            pos[:, 2] -= ground
            quat = clip["root_quat_xyzw"]
            quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)
            vx = clip["root_lin_vel_b"][:, 0]
            speed = np.convolve(np.pad(vx, 10, mode="edge"), np.ones(21)/21, mode="valid")
            t = clip["time_s"] - clip["time_s"][0]
            # 启停片段只取加速段，给出即将达到的巡航指令。其余保留真实相位速度。
            if group == "lafan":
                windows = [(0.40, (t >= .2) & (t < 1.0) & (contacts > 0))]
                command = np.full_like(speed, np.median(speed[(t > 1.2) & (t < 2.5)]))
            else:
                moving = (speed > .45) & (t > .08) & (t < t[-1] - .08)
                windows = [(0.20, moving & (contacts == 1)), (0.10, moving & (contacts == 2))]
                command = speed
            rows = np.column_stack((pos, quat, clip["root_lin_vel_w"], clip["root_ang_vel_w"],
                                    clip["joint_pos"][:, order], clip["joint_vel"][:, order],
                                    command, speed / np.maximum(command, .01)))
            for mass, mask in windows:
                if not mask.any() or not np.isfinite(rows[mask]).all():
                    raise ValueError(f"行走 RSI 采样桶为空或含非法数据: {group}")
                frames.append(rows[mask])
                weights.append(np.full(mask.sum(), mass / mask.sum()))
    return tuple(torch.as_tensor(np.concatenate(values), dtype=torch.float32, device=device)
                 for values in (frames, weights))


class WalkRSI:
    def __init__(self, env):
        self.cfg = dict(env.cfg.walk_rsi_cfg)
        c = self.cfg
        if not math.isfinite(c["command_noise"]) or c["command_noise"] < 0:
            raise ValueError("行走指令噪声无效")
        if not 0 <= c["static_start_probability"] <= 1:
            raise ValueError("静止起步概率必须在 [0, 1] 内")
        self.promotions = c.get("promotions", ())
        for row in self.promotions:
            if len(row) != 4 or not all(0 <= value <= 1 for value in row):
                raise ValueError("行走 RSI 晋级阈值和静止起步概率必须在 [0, 1] 内")
        window = c.get("curriculum_window", 500)
        self.min_static = c.get("min_static_episodes", 100)
        if not 1 <= self.min_static <= window:
            raise ValueError("行走 RSI 静止样本下限必须为正且不超过统计窗口")
        self.stage = 0
        self.birth_stage = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
        self.dynamic_results = deque(maxlen=window)
        self.static_results = deque(maxlen=window)
        self.hold_steps = math.ceil(c["static_hold_s"] / env.step_dt - 1e-8)
        slots = env.cfg.specialist_cfg
        available = slots["walk_s"] - slots["walk_stand_s"]
        goal = env.cfg.goal_mode_cfg
        brake = goal.get("walk_rsi_decel_s", goal["walk_decel_s"])
        if not 0 < brake < math.inf:
            raise ValueError("Walk RSI 减速时间无效")
        ramps = goal["walk_accel_s"] + brake
        if c["static_hold_s"] < 0 or self.hold_steps * env.step_dt + ramps + 1. > available:
            raise ValueError("静止起步后必须保留完整启停和至少一秒巡航")
        self.static_frame = standing_first_frame(c["manifest"], env.scene["robot"].joint_names, env.device)
        self.static_start = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.active = True
        self.frames, self.weights = load_walk_frames(
            c["manifest"], env.scene["robot"].joint_names, env.step_dt, env.device)
        # 只在初始化时筛选一次。加速帧按预期巡航速度筛选，保留实际出生速度。
        lo, hi = env.cfg.commands.base_velocity.ranges.lin_vel_x
        stages = 1 + len(self.promotions)
        caps = c.get("speed_caps", (hi,) * stages)
        if len(caps) != stages or not all(0 < lo <= v <= hi for v in caps):
            raise ValueError("Walk RSI 速度上限和课程阶段不匹配")
        self.stage_limits = [(lo, cap) for cap in caps]
        self.stage_weights = []
        ref = self.frames[:, -2]
        for lower, upper in self.stage_limits:
            match = (ref >= lower - c["command_noise"]) & (ref <= upper + c["command_noise"])
            weights = self.weights * match
            if not weights.sum().item() > 0:
                raise ValueError(f"Walk RSI 找不到 {lower}～{upper} m/s 的参考帧")
            self.stage_weights.append(weights / weights.sum())
        self.command = torch.zeros(env.num_envs, device=env.device)
        self.start_steps = torch.zeros_like(self.command, dtype=torch.long)

    @property
    def static_probability(self):
        if self.stage == 0:
            return self.cfg["static_start_probability"]
        return self.promotions[self.stage - 1][3]

    def finish_episodes(self, ids, stats):
        """只统计本阶段 Walk 专项。自然起身后行走和上一阶段在途回合均不计入。"""
        if self.stage >= len(self.promotions):
            return
        eligible = (stats["birth_types"] == WALK_RSI) & (self.birth_stage[ids] == self.stage)
        results = torch.stack(
            (stats["static_walk_birth"], stats["walk_success"], stats["walk_fell"]), dim=1
        )
        rows = results[eligible].tolist()
        if not rows:
            return
        for static, success, fell in rows:
            if static:
                self.static_results.append(success)
            else:
                self.dynamic_results.append((success, fell))

        dynamic = self.dynamic_results
        if len(dynamic) < dynamic.maxlen:
            return
        min_success, max_fall, min_static_success, _ = self.promotions[self.stage]
        if min_static_success > 0:
            if len(self.static_results) < self.min_static:
                return
            if sum(self.static_results) / len(self.static_results) < min_static_success:
                return
        successes, falls = zip(*dynamic)
        if sum(successes) / len(dynamic) >= min_success and sum(falls) / len(dynamic) <= max_fall:
            self.stage += 1
            self.dynamic_results.clear()
            self.static_results.clear()

    def draw(self, env, ids, mask, pose, velocity, q, dq):
        """按 reset 分配的行走掩码填入参考帧和速度指令。"""
        # 静止出生清零所有初速度，复用自然行走的速度范围和加速曲线。
        static = mask & (torch.rand(mask.shape, device=ids.device) < self.static_probability)
        self.static_start[ids] = static
        self.birth_stage[ids] = self.stage
        stationary = ids[static]
        limits = self.stage_limits[self.stage]
        if stationary.numel():
            pose[static] = self.static_frame[:7]
            q[static] = self.static_frame[7:]
            velocity[static] = 0.
            dq[static] = 0.
            self.command[stationary] = torch.empty(stationary.numel(), device=ids.device).uniform_(*limits)
            # command_gain 使用 smoothstep((walk_steps + 1) * dt / ramp)，负计数期间输出零。
            self.start_steps[stationary] = -self.hold_steps

        mask = mask & ~static
        selected = ids[mask]
        if selected.numel():
            indices = torch.multinomial(self.stage_weights[self.stage], len(selected), replacement=True)
            rows = self.frames[indices]
            n = q.shape[1]
            pose[mask], velocity[mask] = rows[:, :7], rows[:, 7:13]
            q[mask], dq[mask] = rows[:, 13:13+n], rows[:, 13+n:13+2*n]
            noise = self.cfg["command_noise"]
            # 从允许区间与参考速度邻域的交集采样，避免越界后全堆在上限。
            low = (rows[:, -2] - noise).clamp(*limits)
            high = (rows[:, -2] + noise).clamp(*limits)
            self.command[selected] = low + torch.rand_like(low) * (high - low)
            # 反解 smoothstep，使首条速度指令接近参考速度，避免巡航帧从零起步。
            ratio = (rows[:, -1] * rows[:, -2] / self.command[selected]).clamp(0, 1)
            phase = .5 - torch.sin(torch.asin(1 - 2 * ratio) / 3)
            ramp = env.cfg.goal_mode_cfg["walk_accel_s"] / env.step_dt
            self.start_steps[selected] = (phase * ramp - 1).round().clamp_min(0).long()

    def start(self, env, ids, state):
        from ..getup.goal_mode import LOCOMOTION
        chosen = ids[env._getup_birth_types[ids] == WALK_RSI]
        if not chosen.numel():
            return
        state.mode[chosen] = LOCOMOTION
        state.walk_rsi[chosen] = True
        state.walk_decided[chosen] = True
        state.walk_started[chosen] = True
        state.walk_active[chosen] = True
        state.walk_steps[chosen] = self.start_steps[chosen]
        reserve = math.ceil(env.cfg.goal_mode_cfg["walk_final_standing_s"] / env.step_dt)
        slots = getattr(env, "_specialists", None)
        state.walk_end[chosen] = (env.max_episode_length - reserve if slots is None
                                  else slots.walk_steps - slots.reserve)
        # 命令管理器已完成 reset。终止步的 next_mode、reward_command 不能被覆盖。
        command = env.command_manager.get_command("base_velocity")
        command[chosen] = 0
        command[chosen, 0] = self.command[chosen]

    def state_dict(self):
        return dict(cfg=self.cfg, active=self.active, stage=self.stage,
                    dynamic_results=list(self.dynamic_results), static_results=list(self.static_results))

    def load_state_dict(self, state):
        if state["cfg"] != self.cfg or not state["active"]:
            raise ValueError("Walk RSI configuration mismatch")
        stage = state.get("stage", 0)
        if not isinstance(stage, int) or not 0 <= stage <= len(self.promotions):
            raise ValueError("行走 RSI 存档阶段无效")
        self.stage = stage
        self.dynamic_results.clear()
        self.static_results.clear()
        self.dynamic_results.extend(state.get("dynamic_results", ()))
        self.static_results.extend(state.get("static_results", ()))
