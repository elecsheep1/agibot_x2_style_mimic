"""Standing RSI 的独立推扰课程。保持零速指令，不向策略暴露推扰计划。"""

from collections import deque
from copy import deepcopy
import math

import torch

from ..getup.getup_births import STANDING_RSI
from ..getup.goal_mode import BALANCE_TIMEOUT, LOCOMOTION, RECOVERY
from .locomotion import _foot_contacts


def standing_push_failure(env):
    """仅在确认跌倒的终止步返回事件量。抵消 RewardManager 的 dt。"""
    course = getattr(env, "_standing_push", None)
    if course is None or not course.active:
        return torch.zeros(env.num_envs, device=env.device)
    return course.failed_now.float() / env.step_dt


class StandingPush:
    """一次回合至多推一次。所有计时均按控制步，重置只清理对应槽位。"""

    directions = ("forward", "left", "backward", "right")

    def __init__(self, env):
        self.cfg = c = deepcopy(env.cfg.standing_push_cfg)
        self.dt = env.step_dt
        self.hold = env.cfg.terminations.progress.params["hold_time"]
        self.threshold = env.cfg.terminations.progress.params["force_threshold"]
        self._validate(env.cfg.specialist_cfg["standing_s"])
        self.timeout = math.ceil(c["recovery_timeout"] / self.dt - 1e-8)
        self.required = math.ceil(c["recovery_hold"] / self.dt - 1e-8)
        self.min_remaining = math.ceil(c["min_remaining_s"] / self.dt - 1e-8)
        self.min_air = math.ceil(c["step_min_air_s"] / self.dt - 1e-8)

        self.active = False
        self.level = self.generation = self.total = 0
        self.passed = self.since_check = 0
        self.controls = deque(maxlen=c["gate_window"])
        self.assignments = deque(maxlen=c["gate_window"])
        self.results = deque(maxlen=c["push_window"])
        self._metrics = {}
        self._update_metrics()

        # 不复用自然推扰的 pending、push_sent、随机数流或课程统计。
        self.rng = torch.Generator(device=env.device)
        self.rng.manual_seed(torch.initial_seed() % (2**63) + 12347)
        self.slots = env._specialists
        self.standing = self.slots.branch == STANDING_RSI
        self.enrolled = torch.zeros_like(self.standing)
        self.assigned = torch.zeros_like(self.standing)
        self.sent = torch.zeros_like(self.standing)
        self.pending = torch.zeros_like(self.standing)
        self.recovered = torch.zeros_like(self.standing)
        self.failed_now = torch.zeros_like(self.standing)
        self.stepped = torch.zeros_like(self.standing)
        self.delay = torch.zeros_like(self.slots.remaining)
        self.first_stable = torch.zeros_like(self.delay)
        self.age = torch.zeros_like(self.delay)
        self.stable = torch.zeros_like(self.delay)
        self.first_recovery_step = torch.zeros_like(self.delay)
        self.direction = torch.zeros_like(self.delay)
        self.sent_generation = torch.zeros_like(self.delay)

        self.feet = torch.tensor(
            [env.scene["robot"].body_names.index(side + "_ankle_roll_link") for side in ("left", "right")],
            device=env.device,
        )
        self.air = torch.zeros(env.num_envs, 2, device=env.device, dtype=torch.long)
        self.last_xy = torch.zeros(env.num_envs, 2, 2, device=env.device)

    def _validate(self, duration):
        c = self.cfg
        for name in ("gate_window", "gate_interval", "gate_checks", "push_window", "min_direction_samples"):
            if type(c[name]) is not int or c[name] <= 0:
                raise ValueError(f"StandingPush {name} 必须是正整数")
        for name in ("enable_success_rate", "push_probability", "raise_direction_floor"):
            if not 0 <= c[name] <= 1:
                raise ValueError(f"StandingPush {name} 超出 [0, 1]")
        if not 0 <= c["lower_recovery_rate"] < c["raise_recovery_rate"] <= 1:
            raise ValueError("StandingPush 升降级阈值无效")
        if c["push_window"] < 4 * c["min_direction_samples"]:
            raise ValueError("StandingPush 窗口不足以覆盖四个方向")
        if not c["velocity_levels"] or not all(
            0 < low <= high and math.isfinite(high) for low, high in c["velocity_levels"]
        ):
            raise ValueError("StandingPush 速度增量范围无效")
        if not (0 <= c["delay_max_s"] <= duration - self.hold - c["min_remaining_s"]
                and 0 < c["recovery_hold"] <= c["recovery_timeout"] <= c["min_remaining_s"]
                and 0 < c["step_min_air_s"] < c["recovery_timeout"]
                and 0 < c["step_min_distance"] < math.inf):
            raise ValueError("StandingPush 的时长或迈步阈值无效")

    def reset(self, ids):
        """当次抽签贯穿整个回合。未通过站稳条件的抽中回合不混入对照组。"""
        if not self.active:
            return
        chosen = ids[self.standing[ids]]
        if not chosen.numel():
            return
        self.enrolled[chosen] = True
        draw = torch.rand((2, len(chosen)), device=ids.device, generator=self.rng)
        self.assigned[chosen] = draw[0] < self.cfg["push_probability"]
        self.delay[chosen] = (draw[1] * self.cfg["delay_max_s"] / self.dt).ceil().long()
        for buf in (self.sent, self.pending, self.recovered, self.failed_now, self.stepped,
                    self.age, self.stable, self.first_recovery_step, self.air, self.first_stable):
            buf[chosen] = 0

    def before_step(self, env, state):
        """原有三秒判据通过后才计时。到期仍不稳定就等恢复，不在失稳时补推。"""
        if not self.active:
            return
        waiting = self.standing & self.assigned & ~self.sent & state.succeeded
        ready = waiting & (self.delay <= 0) & (self.slots.remaining >= self.min_remaining)
        self.delay.sub_(waiting.long()).clamp_min_(0)
        snapshot = getattr(env, "_getup_progress_snapshot", None)
        if snapshot is None:
            return
        ready &= (env._getup_birth_types == STANDING_RSI) & (state.mode == LOCOMOTION)
        ready &= (state.exit_s == 0) & (snapshot["hold_seconds"] > 0) & ~state.walk_active
        ids = torch.where(ready)[0]
        if not ids.numel():
            return

        robot = env.scene["robot"]
        velocity = robot.data.root_link_vel_w.torch[ids].clone()
        x, y, z, w = robot.data.root_quat_w.torch[ids].unbind(-1)
        yaw = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y.square() + z.square()))
        direction = (torch.arange(len(ids), device=ids.device) + self.total) % 4
        angle = yaw + direction * (math.pi / 2)
        low, high = self.cfg["velocity_levels"][self.level]
        speed = torch.empty_like(yaw).uniform_(low, high, generator=self.rng)
        delta = torch.stack((speed * angle.cos(), speed * angle.sin()), dim=1)
        velocity[:, :2] += delta
        self.last_xy[ids] = self._foot_xy(robot, ids)
        contact = _foot_contacts(env, self.threshold)[ids]
        self.air[ids] = torch.where(contact, 0, -1)
        robot.write_root_link_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)
        if getattr(env, "_wm_capture_active", False):
            env._wm_interval_delta_velocity[ids, :2] += delta
            env._wm_interval_push_mask[ids] = True
        self.sent[ids] = True
        self.pending[ids] = True
        self.sent_generation[ids] = self.generation
        self.direction[ids] = direction
        self.total += len(ids)

    def _foot_xy(self, robot, ids):
        return robot.data.body_link_pose_w.torch[ids[:, None], self.feet, :2]

    def observe(self, env, state, hold_seconds):
        """读取当前步站稳结果。恢复时间从实际推扰开始，不能用推前的站稳时间抵扣。"""
        if not self.active:
            return
        # 专项时钟不受 PPO 随机初始回合长度影响。记录所有抽中回合，包含最终未推的回合。
        first = self.assigned & state.succeeded & (self.first_stable == 0)
        self.first_stable.copy_(torch.where(first, self.slots.limit - self.slots.remaining, self.first_stable))
        self.failed_now.zero_()
        ids = torch.where(self.pending)[0]
        if not ids.numel():
            return

        # 统计完整单脚摆动后有位移的落脚。滑动、双脚离地和初始半步均不计。
        contact = _foot_contacts(env, self.threshold)[ids]
        xy = self._foot_xy(env.scene["robot"], ids)
        air = self.air[ids]
        distance = (xy - self.last_xy[ids]).norm(dim=-1)
        landed = contact & (air >= self.min_air) & (distance >= self.cfg["step_min_distance"])
        self.stepped[ids] |= landed.any(dim=1)
        self.last_xy[ids] = torch.where(contact[..., None], xy, self.last_xy[ids])
        swinging = contact.any(dim=1, keepdim=True) & (air >= 0)
        self.air[ids] = torch.where(contact, 0, torch.where(swinging, air + 1, -1))

        self.age[ids] += 1
        mode = state.mode[ids]
        ok = (mode == LOCOMOTION) & (hold_seconds[ids] > 0)
        self.stable[ids] = torch.where(ok, self.stable[ids] + 1, 0)
        # 首次连续站稳只记录耗时。继续观察到窗口末步，期间跌回 Recovery 则本次失败。
        first_hit = (self.stable[ids] >= self.required) & (self.first_recovery_step[ids] == 0)
        self.first_recovery_step[ids] = torch.where(first_hit, self.age[ids], self.first_recovery_step[ids])
        ended = mode == RECOVERY
        expired = self.age[ids] >= self.timeout
        self.recovered[ids] = expired & ~ended & (self.first_recovery_step[ids] > 0)
        # Balance 超时移交也会进入 Recovery，不把单纯超时算成跌倒。
        self.failed_now[ids] = ended & (state.balance_exit[ids] != BALANCE_TIMEOUT)
        self.pending[ids] = ~ended & ~expired

    def finish_episodes(self, ids, stats):
        """仅消费 Standing RSI 的真实终止回合。按结束时的末态站稳判据开启课程。"""
        mask = self.standing[ids] & (stats["birth_types"] == STANDING_RSI)
        chosen = ids[mask]
        if not chosen.numel():
            return
        final = stats["finished_specialist_horizon"][mask] & (stats["hold_seconds"][mask] + 1e-6 >= self.hold)
        if not self.active:
            for success in final.tolist():
                self.controls.append(success)
                self.since_check += 1
                if len(self.controls) < self.controls.maxlen or self.since_check < self.cfg["gate_interval"]:
                    continue
                self.since_check = 0
                passed = sum(self.controls) / len(self.controls) >= self.cfg["enable_success_rate"]
                self.passed = self.passed + 1 if passed else 0
                if self.passed >= self.cfg["gate_checks"]:
                    self.active = True
                    self.controls.clear()  # 开启后只用新分配的对照组监测基础站立。
                    break
        else:
            # 每个回合只有一次推扰，结果随终止帧一次性回传，避免逐控制步同步到 CPU。
            # 成功样本的 recovery_time 仍统计首次达标时间，避免被固定的观察时长覆盖。
            duration = torch.where(self.recovered, self.first_recovery_step, self.age)
            fields = (self.enrolled, self.assigned, self.sent, self.sent_generation, self.direction,
                      self.recovered, self.failed_now, self.stepped, duration, self.first_stable)
            rows = torch.stack([buf[chosen].long() for buf in fields] + [final.long()], dim=1)
            for enrolled, assigned, sent, generation, direction, ok, fell, stepped, age, first, stable in rows.tolist():
                if not enrolled:
                    continue
                self.assignments.append((assigned, sent, first))
                if not assigned:
                    self.controls.append(stable)
                if sent and generation == self.generation:
                    self.results.append((direction, ok, fell, stepped, age, stable))
                    self.since_check += 1
            if len(self.results) == self.results.maxlen and self.since_check >= self.cfg["gate_interval"]:
                self._advance_level()
        self._update_metrics()

    def _advance_level(self):
        counts = [sum(row[0] == d for row in self.results) for d in range(4)]
        if min(counts) < self.cfg["min_direction_samples"]:
            return
        rates = [sum(row[1] for row in self.results if row[0] == d) / counts[d] for d in range(4)]
        rate = sum(row[1] for row in self.results) / len(self.results)
        self.since_check = 0
        previous = self.level
        if rate >= self.cfg["raise_recovery_rate"] and min(rates) >= self.cfg["raise_direction_floor"]:
            self.level = min(previous + 1, len(self.cfg["velocity_levels"]) - 1)
        elif rate < self.cfg["lower_recovery_rate"]:
            self.level = max(0, previous - 1)
        if self.level != previous:
            self.generation += 1
            self.results.clear()

    def _update_metrics(self):
        values = {
            "active": self.active, "level": self.level, "gate_checks": self.passed,
            "delta_v_max": self.cfg["velocity_levels"][self.level][1],
            "result_count": len(self.results),
        }
        if self.controls:
            values["control_success_rate"] = sum(self.controls) / len(self.controls)
        if self.assignments:
            assigned, sent, first = zip(*self.assignments)
            values["assignment_rate"] = sum(assigned) / len(assigned)
            values["actual_push_rate"] = sum(sent) / len(sent)
            if sum(assigned):
                values["sent_given_assignment"] = sum(sent) / sum(assigned)
                reached = sum(t > 0 for t in first)
                values["first_stable_rate"] = reached / sum(assigned)
                if reached:
                    values["first_stable_s"] = self.dt * sum(first) / reached
        if self.results:
            directions, ok, fell, stepped, age, final = zip(*self.results)
            n = len(ok)
            values.update(recovery_rate=sum(ok) / n, fall_rate=sum(fell) / n,
                          step_rate=sum(stepped) / n, final_stable_rate=sum(final) / n)
            if sum(stepped):
                values["step_recovery_rate"] = sum(s for s, step in zip(ok, stepped) if step) / sum(stepped)
            if sum(ok):
                values["recovery_time"] = self.dt * sum(t for t, s in zip(age, ok) if s) / sum(ok)
            for d, name in enumerate(self.directions):
                selected = [s for s, direction in zip(ok, directions) if direction == d]
                if selected:
                    values[name + "_recovery_rate"] = sum(selected) / len(selected)
        self._metrics = {"StandingPush/" + k: float(v) for k, v in values.items()}

    def metrics(self):
        return {**self._metrics, "StandingPush/total_pushes": float(self.total)}

    def state_dict(self):
        return {
            "version": 1, "cfg": deepcopy(self.cfg), "active": self.active, "level": self.level,
            "generation": self.generation, "total": self.total, "passed": self.passed,
            "since_check": self.since_check, "controls": list(self.controls),
            "assignments": list(self.assignments), "results": list(self.results),
            "rng": self.rng.get_state(),
        }

    def load_state_dict(self, state):
        if (state.get("version") != 1 or state.get("cfg") != self.cfg
                or not 0 <= state["level"] < len(self.cfg["velocity_levels"])):
            raise ValueError("StandingPush 课程配置或等级与 checkpoint 不匹配")
        for key in ("active", "level", "generation", "total", "passed", "since_check"):
            setattr(self, key, state[key])
        for key in ("controls", "assignments", "results"):
            window = getattr(self, key)
            window.clear()
            window.extend(state[key])
        self.rng.set_state(state["rng"].cpu())
        # 续训只有课程统计，没有对应的在途仿真状态。新回合重新分配推扰资格。
        self.enrolled.zero_()
        self.assigned.zero_()
        self.sent.zero_()
        self.pending.zero_()
        self.failed_now.zero_()
        self.reset(torch.where(self.standing)[0])
        self._update_metrics()
