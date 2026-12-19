"""自然起身推扰课程和独立站姿推扰出生。两者分开计数和判定。"""

from collections import deque
import json
from pathlib import Path
import numpy as np
from copy import deepcopy
import math
import torch


class PushCurriculum:
    def __init__(self, env):
        self.env = env
        self.cfg = deepcopy(env.cfg.push_curriculum_cfg)
        self._validate_config()

        self.active = False
        self.level = 0
        self.gate_checks_passed = 0
        self.new_gate_episodes = 0
        self.new_push_results = 0
        self.total_pushes = 0
        self.rsi_count = 0
        self.rsi_results = deque(maxlen=self.cfg["push_window"])
        self.standing_frames = None
        self.generation = 0

        self.getup_results = deque(
            maxlen=self.cfg["getup_window"]
        )
        # 强扰动单独记账。它不会占用普通课程窗口或触发升降级。
        self.strong_results = deque(maxlen=self.cfg["push_window"])
        self.strong_count = 0
        # 普通推扰记录方向、恢复、是否进 Balance、运动、跌倒及耗时。
        self.push_results = deque(
            maxlen=self.cfg["push_window"]
        )

        # 这些缓存必须支持初始化、自动 reset、checkpoint load。
        with torch.inference_mode(False):
            self.pending = torch.zeros(
                env.num_envs,
                dtype=torch.bool,
                device=env.device,
            )
            self.pending_level = torch.zeros(
                env.num_envs,
                dtype=torch.long,
                device=env.device,
            )
            self.pending_generation = torch.zeros_like(self.pending_level)
            self.balance_seen = torch.zeros_like(self.pending)
            self.direction = torch.zeros_like(
                self.pending_level
            )
            self.push_age = torch.zeros(
                env.num_envs,
                device=env.device,
            )
            self.stable_time = torch.zeros_like(
                self.push_age
            )
            self.next_push_time = torch.zeros_like(
                self.push_age
            )

            self.walk_push = torch.zeros_like(self.pending)
            self.strong = torch.zeros_like(self.pending)
            # 只用于独立站立出生，不改变自然推扰课程的计数、定时与方向。
            self.rsi_pending = torch.zeros_like(self.pending)
            self.rsi_recovered = torch.zeros_like(self.pending)
            self.rsi_delay = torch.zeros_like(self.pending_level)
            self.rsi_magnitude = torch.zeros_like(self.push_age)

    def _validate_config(self):
        c = self.cfg
        for key in ("getup_window", "gate_check_episodes", "enable_checks", "push_window",
                    "push_check_samples", "min_direction_samples"):
            if isinstance(c[key], bool) or not isinstance(c[key], int) or c[key] <= 0:
                raise ValueError(f"{key} 必须为正整数")
        for key in ("enable_success_rate", "enable_stable_rate", "push_probability",
                    "raise_recovery_rate", "lower_recovery_rate"):
            if not math.isfinite(c[key]) or not 0 <= c[key] <= 1:
                raise ValueError(f"{key} 必须位于[0, 1]")
        if "rsi_bands" in c:
            lo, hi = c["rsi_time_range"]
            bands = c["rsi_bands"]
            if not (0 < lo <= hi and math.isfinite(hi)
                    and math.isclose(sum(p for p, _, _ in bands), 1.)
                    and all(0 < p <= 1 and 0 < a <= b and math.isfinite(b) for p, a, b in bands)):
                raise ValueError("Push RSI 延时或速度分布无效")
        if not 0.0 <= c.get("strong_push_probability", 0.) <= 1.0:
            raise ValueError("强扰动概率必须在 [0, 1] 内")
        if c.get("strong_push_probability", 0.):
            low, high = c["strong_push_velocity_range"]
            if not 0. < low <= high or not math.isfinite(high):
                raise ValueError("强扰动速度范围无效")
        if c["lower_recovery_rate"] >= c["raise_recovery_rate"]:
            raise ValueError("推扰升降级阈值需要滞回区间")
        if c["push_window"] < 4 * c["min_direction_samples"]:
            raise ValueError("推扰窗口不足以覆盖四个方向的最少样本")
        for key in ("recovery_timeout", "recovery_hold"):
            if not math.isfinite(c[key]) or c[key] <= 0:
                raise ValueError(f"{key} 必须为正有限数")
        if c["recovery_hold"] >= c["recovery_timeout"]:
            raise ValueError("恢复保持时间必须小于恢复超时")
        if not c["velocity_levels"]:
            raise ValueError("推扰难度列表不能为空")
        for low, high in (*c["velocity_levels"], c["push_interval"]):
            if not math.isfinite(low) or not math.isfinite(high) or not 0 <= low <= high:
                raise ValueError("推扰幅度/间隔范围无效")

    def draw_standing(self, mask, pose, velocity, q, dq):
        """从安静站立参考取姿态，去掉平移及初始速度，复用统一的限位和高度偏移。"""
        if self.standing_frames is None:
            manifest = Path(self.cfg["rsi_manifest"])
            entry, = [item for item in json.loads(manifest.read_text())["motions"]
                      if item["mode"] == "locomotion" and item["reference_group"] == "original"]
            with np.load(manifest.parent / entry["file"]) as clip:
                names = clip["joint_names"].tolist()
                order = [names.index(name) for name in self.env.scene["robot"].joint_names]
                pos = clip["root_pos_w"].copy()
                pos[:, :2] = 0
                pos[:, 2] -= float(json.loads(clip["metadata_json"].item())["ground_z"])
                rows = np.column_stack((pos, clip["root_quat_xyzw"], clip["joint_pos"][:, order]))
                if not len(rows) or not np.isfinite(rows).all():
                    raise ValueError("站立参考无有效帧")
                self.standing_frames = torch.as_tensor(rows, device=pose.device, dtype=pose.dtype)

        index = torch.randint(len(self.standing_frames), (int(mask.sum().item()),), device=pose.device)
        sample = self.standing_frames[index]
        pose[mask] = sample[:, :7]
        q[mask] = sample[:, 7:]
        velocity[mask] = 0.
        dq[mask] = 0.

    def start_rsi(self, ids, state):
        """仅标记本次站姿出生。绝不伪造起身成功或让自然起身获得额外资格。"""
        from .getup_births import PUSH_RSI
        from .goal_mode import LOCOMOTION

        if self.standing_frames is None:
            return
        chosen = ids[self.env._getup_birth_types[ids] == PUSH_RSI]
        if not chosen.numel():
            return
        state.mode[chosen] = LOCOMOTION
        state.push_rsi[chosen] = True
        state.walk_decided[chosen] = True  # 本回合固定为零速，禁止后续自然行走抽签。
        self.env.command_manager.get_command("base_velocity")[chosen] = 0.
        # 首次 rollout 会随机化 episode_length_buf，必须从实际 reset 开始倒计时。
        delay = torch.empty_like(self.push_age[chosen]).uniform_(*self.cfg["rsi_time_range"])
        self.rsi_delay[chosen] = (delay / self.env.step_dt).ceil().long()
        self._sample_rsi_magnitude(chosen)

    def _sample_rsi_magnitude(self, chosen):
        if not chosen.numel():
            return
        draw = torch.rand_like(self.push_age[chosen])
        lower = 0.
        for probability, low, high in self.cfg["rsi_bands"]:
            upper = lower + probability
            selected = chosen[(draw >= lower) & (draw < upper)]
            self.rsi_magnitude[selected] = torch.empty_like(self.push_age[selected]).uniform_(low, high)
            lower = upper

    def reset(self, env_ids):
        """只清理本回合缓存，不清理全局课程进度。"""
        self.pending[env_ids] = False
        self.push_age[env_ids] = 0.0
        self.stable_time[env_ids] = 0.0
        self.next_push_time[env_ids] = 0.0
        self.balance_seen[env_ids] = False
        self.strong[env_ids] = False
        self.rsi_pending[env_ids] = False
        self.rsi_recovered[env_ids] = False
        self.rsi_delay[env_ids] = 0
        self.rsi_magnitude[env_ids] = 0.

    def finish_episodes(self, env_ids, stats, next_mode):
        """自动reset前调用：统计真实终止回合。"""
        ids = torch.as_tensor(
            env_ids,
            dtype=torch.long,
            device=self.env.device,
        )

        # 终止步也先检查是否刚好完成恢复，避免最后一帧成功被误记失败。
        selected = self.pending[ids]
        unfinished = ids[selected]
        if unfinished.numel():
            self._observe_pushes(
                unfinished, stats["hold_seconds"][selected], next_mode[selected], terminal=True,
            )

        # 开启指标只来自：
        # 原始首帧、整回合零辅助、最终零辅助阶段。
        eligible = (
            (stats["birth_types"] == 0)
            & (stats["assist_episode_force_n"] == 0.0)
            & (
                stats["assist_episode_stage"]
                == len(self.env.cfg.assist_force_levels) - 1
            )
        )

        if "quiet" in stats:
            eligible &= stats["quiet"]
        hold_required = float(
            self.env.cfg.terminations.progress.params[
                "hold_time"
            ]
        )

        successes = stats["succeeded"][eligible].tolist()
        stable = (
            stats["hold_seconds"][eligible] + 1e-6
            >= hold_required
        ).tolist()

        self.getup_results.extend(
            zip(successes, stable)
        )
        self.new_gate_episodes += len(successes)

        if self.active:
            return

        if len(self.getup_results) < self.cfg["getup_window"]:
            return

        if (
            self.new_gate_episodes
            < self.cfg["gate_check_episodes"]
        ):
            return

        self.new_gate_episodes = 0

        success_rate = sum(
            row[0] for row in self.getup_results
        ) / len(self.getup_results)

        stable_rate = sum(
            row[1] for row in self.getup_results
        ) / len(self.getup_results)

        passed = (
            success_rate >= self.cfg["enable_success_rate"]
            and stable_rate >= self.cfg["enable_stable_rate"]
        )

        self.gate_checks_passed = (
            self.gate_checks_passed + 1
            if passed
            else 0
        )

        if (
            self.gate_checks_passed
            >= self.cfg["enable_checks"]
        ):
            self.active = True

    @torch.no_grad()
    def before_step(self):
        """自然起身仅推一次，专项在恢复并冷却后可再次推扰。"""
        if not self.active and self.standing_frames is None:
            return

        from .goal_mode import goal_state, STANDING

        env = self.env
        state = goal_state(env)
        snapshot = getattr(
            env, "_getup_progress_snapshot", None
        )
        elapsed = env.episode_length_buf * env.step_dt
        remaining = env.cfg.episode_length_s - elapsed

        moving = state.walk_started
        eligible = torch.zeros_like(state.push_sent)
        if self.active and snapshot is not None:
            # 行走推扰只在完成加速、跟踪正常且截止前有足够恢复时间时触发。
            from ..locomotion.locomotion import command_gain

            cfg = env.cfg.goal_mode_cfg
            cruise = command_gain(state, cfg, env.step_dt) >= 1.0
            time_left = state.walk_end * env.step_dt - cfg["walk_decel_s"]
            walking_ready = (
                cruise & self._tracking(env.command_manager.get_command("base_velocity"))
                & (time_left >= self.cfg["recovery_timeout"])
            )
            eligible = (
                state.natural_push & ~state.push_sent & state.succeeded
                & (state.mode == STANDING) & (state.exit_s == 0)
                & torch.where(moving, walking_ready, snapshot["hold_seconds"] >= 1.0)
                & ~self.pending & (elapsed >= self.next_push_time)
                & (remaining >= self.cfg["recovery_timeout"])
            )

        # 独立分支不要求课程开启或成功锁存；已失稳时不补推。
        if self.standing_frames is not None:
            slots = getattr(env, "_specialists", None)
            budget = remaining if slots is None else slots.remaining * env.step_dt
            ready = ~state.push_sent & (self.rsi_delay == 0)
            if slots is not None and snapshot is not None:
                # 未恢复、超时或已倒地均不连续施推。首次不稳定则等待恢复直立。
                ready = (~state.push_sent & (self.rsi_delay <= 0)) | (
                    state.push_sent & self.rsi_recovered & (elapsed >= self.next_push_time)
                    & (snapshot["hold_seconds"] >= self.cfg["recovery_hold"])
                )
            direct = (
                state.push_rsi & ready & ~self.pending
                & (state.mode == STANDING) & (state.exit_s == 0)
                & (budget >= self.cfg["recovery_timeout"])
            )
            self.rsi_delay.sub_(1).clamp_min_(-1)
            eligible |= direct

        ids = eligible.nonzero(
            as_tuple=False
        ).flatten()

        if ids.numel() == 0:
            return

        robot = env.scene["robot"]
        velocity = robot.data.root_link_vel_w.torch[
            ids
        ].clone()

        quat = robot.data.root_quat_w.torch[ids]
        x, y, z, w = quat.unbind(dim=-1)

        yaw = torch.atan2(
            2.0 * (w * z + x * y),
            1.0 - 2.0 * (y.square() + z.square()),
        )

        # 平衡覆盖四个身体朝向：
        # 0前、1左、2后、3右。
        # 分开轮转，两类样本交错时也不会改变自然推扰的方向序列。
        dedicated = state.push_rsi[ids]
        direction = torch.where(
            dedicated,
            dedicated.long().cumsum(0) - 1 + self.rsi_count,
            (~dedicated).long().cumsum(0) - 1 + self.total_pushes,
        ) % 4

        angle = yaw + direction * (math.pi / 2.0)

        low, high = self.cfg["velocity_levels"][
            self.level
        ]
        magnitude = low + (high - low) * torch.rand(
            ids.numel(),
            device=env.device,
        )

        # 仅对实际具备推扰条件的样本独立抽签，每回合仍最多一次。
        probability = self.cfg.get("strong_push_probability", 0.)
        if probability > 0.:
            strong = torch.rand_like(magnitude) < probability
            self.strong[ids] = strong
            extra = torch.empty_like(magnitude).uniform_(*self.cfg["strong_push_velocity_range"])
            magnitude = torch.where(strong, extra, magnitude)

        # 独立分支的恢复结果不参与自然课程升级或强扰动统计。
        self.rsi_pending[ids] = dedicated
        self.strong[ids] &= ~dedicated
        magnitude = torch.where(dedicated, self.rsi_magnitude[ids], magnitude)
        velocity[:, 0] += magnitude * angle.cos()
        velocity[:, 1] += magnitude * angle.sin()

        # 供SuperMimic采集器记录实际施加的速度增量。
        delta_velocity = torch.zeros_like(velocity)
        delta_velocity[:, 0] = magnitude * angle.cos()
        delta_velocity[:, 1] = magnitude * angle.sin()
        robot.write_root_link_velocity_to_sim_index(
            root_velocity=velocity,
            env_ids=ids,
        )
        if getattr(env, "_wm_capture_active", False):
            env._wm_interval_delta_velocity[ids] += delta_velocity
            env._wm_interval_push_mask[ids] = True

        self.walk_push[ids] = moving[ids]
        state.push_sent[ids] = True
        self.pending[ids] = True
        self.pending_level[ids] = self.level
        self.pending_generation[ids] = self.generation
        self.direction[ids] = direction
        self.push_age[ids] = 0.0
        self.stable_time[ids] = 0.0
        self.balance_seen[ids] = False
        count = int(dedicated.sum().item())
        self.rsi_count += count
        self.total_pushes += ids.numel() - count

    @torch.no_grad()
    def after_step(self, done, snapshot, next_mode):
        """步后统计恢复；done环境已由finish_episodes处理。"""
        ids = (
            self.pending & ~done
        ).nonzero(as_tuple=False).flatten()

        if ids.numel() == 0:
            return

        self._observe_pushes(ids, snapshot["hold_seconds"][ids], next_mode[ids])

    def _tracking(self, target):
        """跟踪原指令，不能用 Balance 暂停期间的零指令冒充行走恢复。"""
        data = self.env.scene["robot"].data
        error = (data.root_lin_vel_b.torch[:, :2] - target[:, :2]).norm(dim=1)
        yaw = (data.root_ang_vel_b.torch[:, 2] - target[:, 2]).abs()
        return (error <= self.cfg["tracking_tolerance"]) & (yaw <= 0.5)

    def _recovery_status(self, age, stable_time):
        # 用控制步比较，避免 float32 累加 300 次 0.02 后错过 6 秒边界。
        dt = self.env.step_dt
        recovered = (stable_time / dt).round() >= math.ceil(self.cfg["recovery_hold"] / dt - 1e-8)
        expired = (age / dt).round() >= math.ceil(self.cfg["recovery_timeout"] / dt - 1e-8)
        return recovered, expired & ~recovered

    def rsi_timeout(self, modes, hold_seconds):
        """progress 更新后预判本步；统计仍由 finish_episodes 或 after_step 结算一次。"""
        from .goal_mode import LOCOMOTION
        dt = self.env.step_dt
        stable_now = (modes == LOCOMOTION) & (hold_seconds > 0.0)
        stable_time = torch.where(stable_now, self.stable_time + dt, 0.0)
        _, timeout = self._recovery_status(self.push_age + dt, stable_time)
        return self.pending & self.rsi_pending & timeout

    def _observe_pushes(self, ids, hold_seconds, modes, terminal=False):

        self.push_age[ids] += self.env.step_dt

        from .goal_mode import goal_state, read_goal_geometry

        env = self.env
        state = goal_state(env)
        height, root_up, torso_up = read_goal_geometry(env)
        cfg = env.cfg.goal_mode_cfg
        upright = (
            (height >= cfg["enter_height"])
            & (torch.minimum(root_up, torso_up) >= math.cos(math.radians(cfg["enter_tilt_deg"])))
        )
        target = env.command_manager.get_command("base_velocity")
        cruise = (state.reward_command - target).abs().amax(dim=1) < 1e-5
        walking = upright & cruise & self._tracking(target)
        stable_now = (modes == 1) & torch.where(
            self.walk_push[ids], walking[ids], hold_seconds > 0.0,
        )
        self.balance_seen[ids] |= modes == 2

        self.stable_time[ids] = torch.where(
            stable_now,
            self.stable_time[ids] + self.env.step_dt,
            0.0,
        )

        recovered, timeout = self._recovery_status(self.push_age[ids], self.stable_time[ids])
        failed = (modes == 0) | timeout | (terminal & ~recovered)

        finished = recovered | failed

        if bool(finished.any()):
            self._finish_pushes(
                ids[finished],
                recovered[finished] & ~failed[finished],
                modes[finished] == 0,
            )

    def _finish_pushes(self, ids, successes, falls):
        rows = zip(
            self.pending_generation[ids].tolist(), self.direction[ids].tolist(),
            successes.tolist(), self.balance_seen[ids].tolist(), self.walk_push[ids].tolist(),
            falls.tolist(), self.push_age[ids].tolist(), self.strong[ids].tolist(),
            self.rsi_pending[ids].tolist(),
        )
        previous_count = self.new_push_results
        for generation, direction, success, balance, moving, fell, age, strong, dedicated in rows:
            if dedicated:
                self.rsi_results.append((success, balance, fell))
            elif strong:
                self.strong_results.append((success, fell))
                self.strong_count += 1
            elif generation == self.generation:
                self.push_results.append((direction, success, balance, moving, fell, age))
                self.new_push_results += 1

        if getattr(self.env, "_specialists", None) is not None:
            # 仅成功的专项推扰允许下一次，保持 push_sent 作为回合累计标志。
            self.rsi_recovered[ids] = self.rsi_pending[ids] & successes
            self._sample_rsi_magnitude(ids[self.rsi_recovered[ids]])
            self.rsi_pending[ids] = False
        self.pending[ids] = False

        elapsed = (
            self.env.episode_length_buf[ids]
            * self.env.step_dt
        )
        low, high = self.cfg["push_interval"]
        self.next_push_time[ids] = elapsed + low + (
            high - low
        ) * torch.rand(
            ids.numel(),
            device=self.env.device,
        )

        if self.new_push_results > previous_count:
            self._update_level()

    def _update_level(self):
        if (
            self.new_push_results
            < self.cfg["push_check_samples"]
        ):
            return

        rates = []

        for direction in range(4):
            rows = [
                success
                for d, success, *_ in self.push_results
                if d == direction
            ]
            if len(rows) < self.cfg["min_direction_samples"]:
                return

            rates.append(sum(rows) / len(rows))

        self.new_push_results = 0
        previous = self.level

        if min(rates) >= self.cfg["raise_recovery_rate"]:
            self.level = min(
                self.level + 1,
                len(self.cfg["velocity_levels"]) - 1,
            )
        elif min(rates) < self.cfg["lower_recovery_rate"]:
            self.level = max(self.level - 1, 0)

        if self.level != previous:
            self.generation += 1
            self.push_results.clear()
            self.new_push_results = 0

    def metrics(self):
        values = {
            "Push/active": float(self.active),
            "Push/level": float(self.level),
            "Push/gate_checks": float(
                self.gate_checks_passed
            ),
            "Push/total_pushes": float(
                self.total_pushes
            ),
            "Push/eligible_episode_count": float(len(self.getup_results)),
            "Push/result_count": float(len(self.push_results)),
            "Push/pending_count": float((self.pending & ~self.rsi_pending).sum().item()),
            "PushRSI/total_pushes": float(self.rsi_count),
            "PushRSI/result_count": float(len(self.rsi_results)),
            "Push/delta_v_max": float(self.cfg["velocity_levels"][self.level][1]),
        }
        if self.rsi_results:
            for key, column in zip(("recovery_rate", "balance_entry_rate", "fall_rate"), zip(*self.rsi_results)):
                values["PushRSI/" + key] = sum(column) / len(column)
        if "strong_push_probability" in self.cfg:
            values["Push/strong_count"] = float(self.strong_count)
            if self.strong_results:
                n = len(self.strong_results)
                values["Push/strong_recovery_rate"] = sum(r[0] for r in self.strong_results) / n
                values["Push/strong_fall_rate"] = sum(r[1] for r in self.strong_results) / n
        if self.push_results:
            for moving, name in ((False, "stand"), (True, "walk")):
                group = [row for row in self.push_results if row[3] == moving]
                if group:
                    values[f"Push/{name}_recovery_rate"] = sum(r[1] for r in group) / len(group)
            times = [row[5] for row in self.push_results if row[1]]
            if times:
                values["Push/recovery_time"] = sum(times) / len(times)
            values["Push/fall_rate"] = sum(row[4] for row in self.push_results) / len(self.push_results)
            entered = [r[1] for r in self.push_results if r[2]]
            if entered:
                values["Push/recovered_after_balance"] = sum(entered) / len(entered)
            values["Push/resisted_without_balance"] = sum(r[1] and not r[2] for r in self.push_results) / len(self.push_results)
            values["Push/recovery_rate"] = sum(r[1] for r in self.push_results) / len(self.push_results)
            values["Push/balance_entry_rate"] = sum(r[2] for r in self.push_results) / len(self.push_results)

        if self.getup_results:
            values["Push/gate_success_rate"] = sum(
                row[0] for row in self.getup_results
            ) / len(self.getup_results)
            values["Push/gate_stable_rate"] = sum(
                row[1] for row in self.getup_results
            ) / len(self.getup_results)

        for direction, name in enumerate(
            ("forward", "left", "backward", "right")
        ):
            rows = [
                success
                for d, success, *_ in self.push_results
                if d == direction
            ]
            if rows:
                values[f"Push/{name}_recovery_rate"] = (
                    sum(rows) / len(rows)
                )

        return values

    def state_dict(self):
        return {
            "version": 2,
            "cfg": deepcopy(self.cfg),
            "active": self.active,
            "level": self.level,
            "gate_checks_passed": self.gate_checks_passed,
            "new_gate_episodes": self.new_gate_episodes,
            "new_push_results": self.new_push_results,
            "total_pushes": self.total_pushes,
            "generation": self.generation,
            "getup_results": list(self.getup_results),
            "push_results": list(self.push_results),
            "strong_results": list(self.strong_results),
            "strong_count": self.strong_count,
            "rsi_count": self.rsi_count,
            "rsi_results": list(self.rsi_results),
        }

    def validate_state_dict(self, state):
        if state.get("version") != 2 or state.get("cfg") != self.cfg:
            raise ValueError("推扰课程checkpoint配置不一致")
        if not isinstance(state["active"], bool):
            raise ValueError("推扰课程active状态无效")
        for key in ("level", "gate_checks_passed", "new_gate_episodes", "new_push_results",
                    "total_pushes", "generation"):
            if isinstance(state[key], bool) or not isinstance(state[key], int) or state[key] < 0:
                raise ValueError(f"推扰课程checkpoint {key} 无效")
        if state["level"] >= len(self.cfg["velocity_levels"]):
            raise ValueError("推扰课程level超出范围")
        if len(state["getup_results"]) > self.cfg["getup_window"] or len(state["push_results"]) > self.cfg["push_window"]:
            raise ValueError("推扰课程checkpoint统计窗口无效")
        if any(len(row) != 2 or any(not isinstance(v, bool) for v in row) for row in state["getup_results"]):
            raise ValueError("起身课程checkpoint回合结果无效")
        if any(len(row) != 6 or type(row[0]) is not int or row[0] not in range(4)
            or any(not isinstance(v, bool) for v in row[1:5]) or not math.isfinite(row[5]) for row in state["push_results"]):
            raise ValueError("推扰课程checkpoint回合结果无效")

        direct = state.get("rsi_results", [])
        sent = state.get("rsi_count", 0)
        if (type(sent) is not int or sent < len(direct)
                or len(direct) > self.cfg["push_window"]
                or any(len(row) != 3 or any(type(x) is not bool for x in row) for row in direct)):
            raise ValueError("推扰 RSI checkpoint 统计无效")

        strong = state.get("strong_results", [])
        count = state.get("strong_count", 0)
        if (type(count) is not int or count < len(strong)
                or len(strong) > self.cfg["push_window"]
                or any(len(row) != 2 or any(type(x) is not bool for x in row) for row in strong)):
            raise ValueError("强扰动 checkpoint 统计无效")

    def load_state_dict(self, state):
        self.validate_state_dict(state)

        for name in (
            "active",
            "level",
            "gate_checks_passed",
            "new_gate_episodes",
            "new_push_results",
            "total_pushes",
            "generation",
        ):
            setattr(self, name, state[name])

        self.getup_results.clear()
        self.getup_results.extend(state["getup_results"])
        self.push_results.clear()
        self.push_results.extend(state["push_results"])
        self.rsi_count = state.get("rsi_count", 0)
        self.rsi_results.clear()
        self.rsi_results.extend(state.get("rsi_results", []))
        self.strong_count = state.get("strong_count", 0)
        self.strong_results.clear()
        self.strong_results.extend(state.get("strong_results", []))
        # 仿真回合没有随checkpoint恢复，不能延续上一进程的在途推扰。
        ids = torch.arange(self.env.num_envs, device=self.env.device)
        self.reset(ids)
        if self.standing_frames is not None:
            from .goal_mode import goal_state
            self.start_rsi(ids, goal_state(self.env))


def get_push_curriculum(env):
    cfg = getattr(env.cfg, "push_curriculum_cfg", None)

    if not cfg or not cfg.get("enabled", False):
        return None

    if not hasattr(env, "_push_curriculum"):
        env._push_curriculum = PushCurriculum(env)

    return env._push_curriculum
