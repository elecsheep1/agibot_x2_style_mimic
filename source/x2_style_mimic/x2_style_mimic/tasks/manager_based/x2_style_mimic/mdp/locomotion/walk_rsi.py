"""独立行走出生课程。只在 reset 替换初态，沿用正常 Locomotion 控制与奖励。"""
from collections import deque
import json
import math
from pathlib import Path

import numpy as np
import torch

WALK_RSI = 6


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
        if not (0 < c["probability"] < 1 and 0 <= c["stable"] <= c["success"] <= 1
                and min(c["interval"], c["checks"], c["window"]) > 0):
            raise ValueError("Invalid Walk RSI curriculum")
        self.history = deque(maxlen=c["window"])
        self.active = False
        self.streak = self.pending = 0
        self.frames, self.weights = load_walk_frames(
            c["manifest"], env.scene["robot"].joint_names, env.step_dt, env.device)
        self.command = torch.zeros(env.num_envs, device=env.device)
        self.start_steps = torch.zeros_like(self.command, dtype=torch.long)

    def observe(self, env, stats):
        if self.active or env._getup_assist.stage != len(env.cfg.assist_force_levels) - 1:
            return
        # 零辅助的自然起身回合。排除参考中段 RSI 和行走出生。
        birth = stats["birth_types"]
        eligible = ((birth < 5) & (birth != 2) & (stats["assist_episode_force_n"] == 0)
                    & (stats["assist_episode_stage"] == len(env.cfg.assist_force_levels) - 1))
        hold = env.cfg.terminations.progress.params["hold_time"]
        outcomes = torch.stack((stats["succeeded"], stats["hold_seconds"] + 1e-6 >= hold), 1)
        for pair in outcomes[eligible].tolist():
            self.history.append(pair)
            self.pending += 1
            if len(self.history) < self.cfg["window"] or self.pending < self.cfg["interval"]:
                continue
            self.pending = 0
            success, stable = np.mean(self.history, axis=0)
            passed = success >= self.cfg["success"] and stable >= self.cfg["stable"]
            self.streak = self.streak + 1 if passed else 0
            if self.streak >= self.cfg["checks"]:
                self.active = True
                break

    def draw(self, env, ids, pose, velocity, q, dq):
        mask = torch.rand(len(ids), device=ids.device) < self.cfg["probability"]
        selected = ids[mask]
        if selected.numel():
            indices = torch.multinomial(self.weights, len(selected), replacement=True)
            rows = self.frames[indices]
            n = q.shape[1]
            pose[mask], velocity[mask] = rows[:, :7], rows[:, 7:13]
            q[mask], dq[mask] = rows[:, 13:13+n], rows[:, 13+n:13+2*n]
            limits = env.cfg.commands.base_velocity.ranges.lin_vel_x
            noise = self.cfg["command_noise"]
            self.command[selected] = (rows[:, -2] + torch.empty_like(rows[:, -2]).uniform_(-noise, noise)).clamp(*limits)
            # 反解 smoothstep，使首条速度指令接近参考速度，避免巡航帧从零起步。
            ratio = (rows[:, -1] * rows[:, -2] / self.command[selected]).clamp(0, 1)
            phase = .5 - torch.sin(torch.asin(1 - 2 * ratio) / 3)
            ramp = env.cfg.goal_mode_cfg["walk_accel_s"] / env.step_dt
            self.start_steps[selected] = (phase * ramp - 1).round().clamp_min(0).long()
        return mask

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
        state.walk_end[chosen] = env.max_episode_length - reserve
        # 命令管理器已完成 reset。终止步的 next_mode、reward_command 不能被覆盖。
        command = env.command_manager.get_command("base_velocity")
        command[chosen] = 0
        command[chosen, 0] = self.command[chosen]

    def state_dict(self):
        return dict(cfg=self.cfg, history=list(self.history), active=self.active,
                    pending=self.pending, streak=self.streak)

    def load_state_dict(self, state):
        if state["cfg"] != self.cfg:
            raise ValueError("Walk RSI curriculum mismatch")
        self.history.clear()
        self.history.extend(state["history"])
        self.active = state["active"]
        self.pending = state["pending"]
        self.streak = state["streak"]
