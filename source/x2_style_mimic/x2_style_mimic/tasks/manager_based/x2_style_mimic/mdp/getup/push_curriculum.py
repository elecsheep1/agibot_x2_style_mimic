"""起身能力达标后，开启少量站姿出生与推扰课程。"""

from collections import deque
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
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
        self.generation = 0

        self.getup_results = deque(
            maxlen=self.cfg["getup_window"]
        )
        # 每项为：(方向编号，是否恢复成功)。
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

            robot = env.scene["robot"]

            reference_path = Path(self.cfg["standing_motion_file"])
            self.standing_sha256 = hashlib.sha256(reference_path.read_bytes()).hexdigest()
            with np.load(
                reference_path,
                allow_pickle=False,
            ) as data:
                names = data["joint_names"].tolist()
                if len(names) != len(set(names)) or set(names) != set(robot.joint_names):
                    raise ValueError("站姿参考与机器人关节集合不一致")
                order = [
                    names.index(name)
                    for name in robot.joint_names
                ]
                meta = json.loads(
                    str(data["metadata_json"].item())
                )

                root = np.concatenate(
                    (
                        data["root_pos_w"][0],
                        data["root_quat_xyzw"][0],
                    )
                ).copy()

                joints = np.asarray(data["joint_pos"][0, order])
                ground_z = float(meta["ground_z"])
                if (root.shape != (7,) or joints.shape != (len(order),)
                    or not np.isfinite(root).all() or not np.isfinite(joints).all()
                    or not math.isfinite(ground_z) or np.linalg.norm(root[3:7]) < 1e-8):
                    raise ValueError("站姿参考包含无效位姿或关节状态")
                root[:2] = 0.0
                root[2] -= ground_z
                root[3:7] /= np.linalg.norm(root[3:7])

                self.standing_root = torch.tensor(
                    root,
                    dtype=torch.float32,
                    device=env.device,
                )
                self.standing_joints = torch.tensor(
                    joints,
                    dtype=torch.float32,
                    device=env.device,
                )
                limits = robot.data.joint_pos_limits.torch
                if bool(((self.standing_joints < limits[..., 0] - 1e-4)
                         | (self.standing_joints > limits[..., 1] + 1e-4)).any()):
                    raise ValueError("站姿参考超出当前机器人硬限位")

    def _validate_config(self):
        c = self.cfg
        for key in ("getup_window", "gate_check_episodes", "enable_checks", "push_window",
                    "push_check_samples", "min_direction_samples"):
            if isinstance(c[key], bool) or not isinstance(c[key], int) or c[key] <= 0:
                raise ValueError(f"{key} 必须为正整数")
        for key in ("enable_success_rate", "enable_stable_rate", "standing_probability",
                    "raise_recovery_rate", "lower_recovery_rate"):
            if not math.isfinite(c[key]) or not 0 <= c[key] <= 1:
                raise ValueError(f"{key} 必须位于[0, 1]")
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

    def choose_standing_births(self, count):
        """只在课程开启后，替换约20%的新回合出生。"""
        if not self.active:
            return torch.zeros(
                count,
                dtype=torch.bool,
                device=self.env.device,
            )

        return (
            torch.rand(count, device=self.env.device)
            < self.cfg["standing_probability"]
        )

    def reset(self, env_ids):
        """只清理本回合缓存，不清理全局课程进度。"""
        self.pending[env_ids] = False
        self.push_age[env_ids] = 0.0
        self.stable_time[env_ids] = 0.0
        self.next_push_time[env_ids] = 0.0
        self.balance_seen[env_ids] = False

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
        """控制步开始前，给符合条件的站姿分支施加推扰。"""
        if not self.active:
            return

        from .goal_mode import goal_state, STANDING

        env = self.env
        state = goal_state(env)
        snapshot = getattr(
            env, "_getup_progress_snapshot", None
        )
        if snapshot is None:
            return

        elapsed = env.episode_length_buf * env.step_dt
        remaining = env.cfg.episode_length_s - elapsed

        eligible = (
            ((env._getup_birth_types == 5) | (state.natural_push & ~state.push_sent))
            & state.succeeded
            & (state.mode == STANDING)
            & (snapshot["hold_seconds"] >= 1.0)
            & ~self.pending
            & (elapsed >= self.next_push_time)
            # 留足恢复观察时间，避免回合超时截断评估。
            & (remaining >= self.cfg["recovery_timeout"])
        )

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
        direction = (
            torch.arange(ids.numel(), device=env.device)
            + self.total_pushes
        ) % 4

        angle = yaw + direction * (math.pi / 2.0)

        low, high = self.cfg["velocity_levels"][
            self.level
        ]
        magnitude = low + (high - low) * torch.rand(
            ids.numel(),
            device=env.device,
        )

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

        state.push_sent[ids] = True
        self.pending[ids] = True
        self.pending_level[ids] = self.level
        self.pending_generation[ids] = self.generation
        self.direction[ids] = direction
        self.push_age[ids] = 0.0
        self.stable_time[ids] = 0.0
        self.balance_seen[ids] = False
        self.total_pushes += ids.numel()

    @torch.no_grad()
    def after_step(self, done, snapshot, next_mode):
        """步后统计恢复；done环境已由finish_episodes处理。"""
        ids = (
            self.pending & ~done
        ).nonzero(as_tuple=False).flatten()

        if ids.numel() == 0:
            return

        self._observe_pushes(ids, snapshot["hold_seconds"][ids], next_mode[ids])

    def _observe_pushes(self, ids, hold_seconds, modes, terminal=False):

        self.push_age[ids] += self.env.step_dt

        # hold_seconds>0 表示当前步满足正式站稳条件。
        stable_now = (
            (modes == 1)
            & (hold_seconds > 0.0)
        )
        self.balance_seen[ids] |= modes == 2

        self.stable_time[ids] = torch.where(
            stable_now,
            self.stable_time[ids] + self.env.step_dt,
            0.0,
        )

        recovered = (
            self.stable_time[ids]
            + 1e-6 >= self.cfg["recovery_hold"]
        )

        failed = (
            (modes == 0)
            | ((self.push_age[ids] + 1e-6 >= self.cfg["recovery_timeout"]) & ~recovered)
            | (terminal & ~recovered)
        )

        finished = recovered | failed

        if bool(finished.any()):
            self._finish_pushes(
                ids[finished],
                recovered[finished] & ~failed[finished],
            )

    def _finish_pushes(self, ids, successes):
        generations = self.pending_generation[ids].tolist()
        directions = self.direction[ids].tolist()
        balance_seen = self.balance_seen[ids].tolist()

        for generation, direction, success, saw_balance in zip(
            generations, directions, successes.tolist(), balance_seen,
        ):
            # 不用旧难度下尚未完成的推扰推动新难度。
            if generation == self.generation:
                self.push_results.append(
                    (direction, bool(success), bool(saw_balance))
                )
                self.new_push_results += 1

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
                for d, success, _ in self.push_results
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
            "Push/pending_count": float(self.pending.sum().item()),
            "Push/delta_v_max": float(self.cfg["velocity_levels"][self.level][1]),
        }
        births = getattr(self.env, "_getup_birth_types", None)
        if births is not None:
            values["Push/standing_birth_fraction"] = (births == 5).float().mean().item()
        if self.push_results:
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
                for d, success, _ in self.push_results
                if d == direction
            ]
            if rows:
                values[f"Push/{name}_recovery_rate"] = (
                    sum(rows) / len(rows)
                )

        return values

    def state_dict(self):
        return {
            "version": 1,
            "cfg": deepcopy(self.cfg),
            "standing_sha256": self.standing_sha256,
            "active": self.active,
            "level": self.level,
            "gate_checks_passed": self.gate_checks_passed,
            "new_gate_episodes": self.new_gate_episodes,
            "new_push_results": self.new_push_results,
            "total_pushes": self.total_pushes,
            "generation": self.generation,
            "getup_results": list(self.getup_results),
            "push_results": list(self.push_results),
        }

    def validate_state_dict(self, state):
        if (state.get("version") != 1 or state.get("cfg") != self.cfg
            or state.get("standing_sha256") != self.standing_sha256):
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
        if any(len(row) != 3 or type(row[0]) is not int or row[0] not in range(4)
            or any(not isinstance(v, bool) for v in row[1:]) for row in state["push_results"]):
            raise ValueError("推扰课程checkpoint回合结果无效")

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
        # 仿真回合没有随checkpoint恢复，不能延续上一进程的在途推扰。
        self.reset(torch.arange(self.env.num_envs, device=self.env.device))


def get_push_curriculum(env):
    cfg = getattr(env.cfg, "push_curriculum_cfg", None)

    if not cfg or not cfg.get("enabled", False):
        return None

    if not hasattr(env, "_push_curriculum"):
        env._push_curriculum = PushCurriculum(env)

    return env._push_curriculum
