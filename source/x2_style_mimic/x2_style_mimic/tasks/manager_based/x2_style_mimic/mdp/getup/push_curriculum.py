"""起身能力达标后，开启少量站姿出生与推扰课程。"""

from collections import deque
from copy import deepcopy
import math

import numpy as np
import torch


class PushCurriculum:
    def __init__(self, env):
        self.env = env
        self.cfg = deepcopy(env.cfg.push_curriculum_cfg)

        self.active = False
        self.level = 0
        self.gate_checks_passed = 0
        self.new_gate_episodes = 0
        self.new_push_results = 0
        self.total_pushes = 0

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

            with np.load(
                self.cfg["standing_motion_file"],
                allow_pickle=False,
            ) as data:
                names = data["joint_names"].tolist()
                order = [
                    names.index(name)
                    for name in robot.joint_names
                ]
                meta = __import__("json").loads(
                    str(data["metadata_json"].item())
                )

                root = np.concatenate(
                    (
                        data["root_pos_w"][0],
                        data["root_quat_xyzw"][0],
                    )
                ).copy()

                root[:2] = 0.0
                root[2] -= float(meta.get("ground_z", 0.0))
                root[3:7] /= np.linalg.norm(root[3:7])

                self.standing_root = torch.tensor(
                    root,
                    dtype=torch.float32,
                    device=env.device,
                )
                self.standing_joints = torch.tensor(
                    data["joint_pos"][0, order],
                    dtype=torch.float32,
                    device=env.device,
                )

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

    def finish_episodes(self, env_ids, stats):
        """自动reset前调用：统计真实终止回合。"""
        ids = torch.as_tensor(
            env_ids,
            dtype=torch.long,
            device=self.env.device,
        )

        # 尚未完成恢复就结束回合，计为本次推扰失败。
        unfinished = ids[self.pending[ids]]
        if unfinished.numel():
            self._finish_pushes(
                unfinished,
                torch.zeros(
                    unfinished.numel(),
                    dtype=torch.bool,
                    device=self.env.device,
                ),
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
            (env._getup_birth_types == 5)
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

        robot.write_root_link_velocity_to_sim_index(
            root_velocity=velocity,
            env_ids=ids,
        )

        self.pending[ids] = True
        self.pending_level[ids] = self.level
        self.direction[ids] = direction
        self.push_age[ids] = 0.0
        self.stable_time[ids] = 0.0
        self.total_pushes += ids.numel()

    @torch.no_grad()
    def after_step(self, done, snapshot, next_mode):
        """步后统计恢复；done环境已由finish_episodes处理。"""
        ids = (
            self.pending & ~done
        ).nonzero(as_tuple=False).flatten()

        if ids.numel() == 0:
            return

        self.push_age[ids] += self.env.step_dt

        # hold_seconds>0 表示当前步满足正式站稳条件。
        stable_now = (
            (next_mode[ids] == 1)
            & (snapshot["hold_seconds"][ids] > 0.0)
        )

        self.stable_time[ids] = torch.where(
            stable_now,
            self.stable_time[ids] + self.env.step_dt,
            0.0,
        )

        recovered = (
            self.stable_time[ids]
            >= self.cfg["recovery_hold"]
        )

        failed = (
            (next_mode[ids] == 0)
            | (
                self.push_age[ids]
                >= self.cfg["recovery_timeout"]
            )
        )

        finished = recovered | failed

        if bool(finished.any()):
            self._finish_pushes(
                ids[finished],
                recovered[finished] & ~failed[finished],
            )

    def _finish_pushes(self, ids, successes):
        levels = self.pending_level[ids].tolist()
        directions = self.direction[ids].tolist()

        for level, direction, success in zip(
            levels, directions, successes.tolist()
        ):
            # 不用旧难度下尚未完成的推扰推动新难度。
            if level == self.level:
                self.push_results.append(
                    (direction, bool(success))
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
                for d, success in self.push_results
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
        }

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
                for d, success in self.push_results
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
            "active": self.active,
            "level": self.level,
            "gate_checks_passed": self.gate_checks_passed,
            "new_gate_episodes": self.new_gate_episodes,
            "new_push_results": self.new_push_results,
            "total_pushes": self.total_pushes,
            "getup_results": list(self.getup_results),
            "push_results": list(self.push_results),
        }

    def load_state_dict(self, state):
        if state["version"] != 1 or state["cfg"] != self.cfg:
            raise ValueError("推扰课程checkpoint配置不一致")

        for name in (
            "active",
            "level",
            "gate_checks_passed",
            "new_gate_episodes",
            "new_push_results",
            "total_pushes",
        ):
            setattr(self, name, state[name])

        self.getup_results.clear()
        self.getup_results.extend(state["getup_results"])
        self.push_results.clear()
        self.push_results.extend(state["push_results"])


def get_push_curriculum(env):
    cfg = getattr(env.cfg, "push_curriculum_cfg", None)

    if not cfg or not cfg.get("enabled", False):
        return None

    if not hasattr(env, "_push_curriculum"):
        env._push_curriculum = PushCurriculum(env)

    return env._push_curriculum