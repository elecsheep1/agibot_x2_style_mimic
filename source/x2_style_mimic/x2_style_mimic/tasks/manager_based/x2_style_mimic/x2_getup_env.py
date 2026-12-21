"""新版多动作环境：保留 AMP 终止状态，并输出独立成功统计。"""

import torch
import math

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg

from .mdp.amp import (
    AMP_KEY_BODY_NAMES,
    AMP_STATE_DIM,
    AMP_JOINT_STATE_DIM,
    amp_observation,
)
from .mdp.getup.getup_assist import GetUpAssist
from .mdp.getup.getup_births import (
    GETUP_BIRTH_NAMES, PUSH_RSI, ROLL_FAILURE_RSI, STANDING_RSI, WALK_RSI,
)
from .mdp.getup.goal_mode import LOCOMOTION, goal_state, reset_goal_mode
from .mdp.getup.push_curriculum import get_push_curriculum
from .joint_names import POLICY_JOINT_NAMES
from .mdp.self_contact import (
    reset_ground_contact_sensors,
)
from .mdp.getup import ground_contact_force

class X2AMPGetUpEnv(ManagerBasedRLEnv):
    """保留普通环境返回值，额外返回 AMP 的真实步后状态。"""

    def step(self, action):
        # 势函数奖励需要本步动作执行前的状态。
        # 放在共同父类里，X2MultiMotionGetUpEnv 和 X2SuperMimicEnv 都会经过。
        for term_name in self.reward_manager.active_terms:
            term_cfg = self.reward_manager.get_term_cfg(term_name)

            capture = getattr(
                term_cfg.func,
                "capture_before_step",
                None,
            )

            if term_cfg.weight != 0.0 and capture is not None:
                capture(self)
        if not hasattr(self, "_amp_asset_cfg"):
            self._amp_asset_cfg = SceneEntityCfg(
                "robot",
                joint_names=POLICY_JOINT_NAMES,
                body_names=list(AMP_KEY_BODY_NAMES),
                preserve_order=True,
            )
            self._amp_asset_cfg.resolve(self.scene)     # 把名称解析成当前场景对象中的实际索引。

            self._amp_terminal_state = torch.empty(
                self.num_envs,
                AMP_JOINT_STATE_DIM if getattr(self.cfg, "amp_joint_version", None) else AMP_STATE_DIM,
                device=self.device,
            )

            self._amp_terminal_mask = torch.zeros(
                self.num_envs,
                dtype=torch.bool,
                device=self.device,
            )

        self._amp_terminal_mask.zero_()                 # 每个环境步开始，清空本步捕获标志
        self._amp_capture_active = True

        try:
            result = super().step(action)
        finally:
            self._amp_capture_active = False            # 关闭捕获开关。这样如果父类执行中出错，也不会让环境一直残留

        observations, rewards, terminated, truncated, extras = result

        done = terminated | truncated           # 合并两种结束标志

        if not torch.equal(
            done,
            self._amp_terminal_mask,
        ):
            raise RuntimeError("AMP 终止状态捕获与环境重置不一致")

        # 普通环境使用步后观测。
        # 已终止的环境使用重置前保存的真实终止状态。
        following = observations["amp"].clone()
        following[done] = self._amp_terminal_state[done]

        extras["amp_next_state"] = following
        extras["amp_terminal_mask"] = (self._amp_terminal_mask.clone())

        return (
            observations,
            rewards,
            terminated,
            truncated,
            extras,
        )

    def _reset_idx(self, env_ids):
        # 只有动作执行过程中触发的自动重置才需要捕获。
        # 初始化和手动 reset 不属于动作转移。
        if getattr(self, "_amp_capture_active", False):
            state = amp_observation(
                self,
                self._amp_asset_cfg,
            )

            self._amp_terminal_state[env_ids] = state[env_ids]
            self._amp_terminal_mask[env_ids] = True

        # 捕获完成后，执行原有重置流程。
        super()._reset_idx(env_ids)
        # 旧回合终止状态已捕获。
        # 新回合不继承旧的过滤地面接触历史。
        reset_ground_contact_sensors(
            self,
            env_ids,
        )

class X2MultiMotionGetUpEnv(X2AMPGetUpEnv):
    def step(self, action):
        # 无 reset 的控制步不能重复上一次回合日志，或覆盖已交给 logger 的字典。
        self.extras["log"] = {}
        goal_state(self)
        push_course = get_push_curriculum(self)
        if push_course is not None:
            push_course.before_step()

        # 终止环境会在父类 step 中清空推扰状态。提前保存正在评估的强扰动。
        protection = getattr(self, "_protection_monitor", None)
        strong = None
        if protection is not None and push_course is not None:
            strong = push_course.strong & push_course.pending

        # 必须在 step 前保存：自动重置会换成下一回合的动作编号。
        motion_ids = (
            self._getup_reference_motion_ids.clone()
        )
        birth_types = self._getup_birth_types.clone()
        # 必须在 step 前保存，自动重置后这些值属于下一回合。
        episode_force_cap = self._getup_assist.episode_force.clone()
        bank_row_ids = self._getup_bank_row_ids.clone()
        recovery_row_ids = self._getup_recovery_row_ids.clone()
        roll_rows = getattr(self, "_getup_roll_row_ids", None)
        if roll_rows is not None:
            roll_rows = roll_rows.clone()

        monitor = self.scene.sensors["self_contact"]
        if self._physics_handles_decimation:
            raise RuntimeError("当前监测实现需要逐物理子步 scene.update；请先处理后端代管 decimation 的兼容性")

        monitor.begin_control_window()

        # 保存自动重置前的终止步监测值。
        self._self_contact_terminal = {
            name: torch.zeros_like(value)
            for name, value in monitor.snapshot().items()
        }
        self._self_contact_terminal_mask = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )
        self._getup_assist.apply()

        try:
            result = super().step(action)
        finally:
            monitor.end_control_window()

        observations, rewards, terminated, truncated, extras = result
        contact_metrics = monitor.snapshot()

        # 已自动重置的环境，其传感器缓存已经清零。
        # 用 _reset_idx 中保存的终止步数据替换。
        terminal_mask = self._self_contact_terminal_mask

        for name, value in contact_metrics.items():
            value[terminal_mask] = (
                self._self_contact_terminal[name][terminal_mask]
            )

        updates = contact_metrics["updates_per_control_step"]

        if not bool((updates == self.cfg.decimation).all()):
            raise RuntimeError("自接触采样次数不等于 decimation，存在漏采或重复采样")

        extras["self_contact"] = contact_metrics

        log = extras.setdefault("log", {})
        if "walk_probability" in self.cfg.goal_mode_cfg:
            term = self.action_manager.get_term("joint_pos")
            if term.frequency is not None:
                extras["frequency_sample"] = term.frequency_sample
            if hasattr(self, "_walk_sample"):
                # 使用本步开始时的出生标签，隔离自然起身后行走与直接行走。
                rsi = birth_types == WALK_RSI
                push = birth_types == PUSH_RSI
                stand = birth_types == STANDING_RSI
                if hasattr(self, "_standing_rsi"):
                    log["StandingRSI/sample_fraction"] = stand.float().mean()
                    log["StandingRSI/snapshot_count"] = self._standing_rsi.available.float().sum()
                log["PushRSI/sample_fraction"] = push.float().mean()
                extras["walk_sample"] = self._walk_sample.masked_fill(rsi[:, None], 0.)
                extras["walk_rsi_sample"] = self._walk_sample.masked_fill(~rsi[:, None], 0.)
                extras["stand_sample"] = self._stand_sample.masked_fill((rsi | push | stand)[:, None], 0.)
                log["WalkRSI/sample_fraction"] = rsi.float().mean()
                extras["slip_sample"] = self._slip_sample
            history = term.torque_history
            if history is not None:
                # Mean across environments of each environment's worst joint/substep.
                peak = history.amax(0)
                log["Torque/peak_requested_ratio"] = peak.amax(-1).mean()
                log["Torque/mean_requested_ratio"] = history.mean()
                log["Torque/saturation_fraction"] = (history >= 1.).float().mean()
                for group, columns in term.torque_groups.items():
                    log[f"Torque/{group}_peak_ratio"] = peak[:, columns].amax(-1).mean()
        # Detailed per-step diagnostics remain in extras["self_contact"].
        for name in ("pair_count", "peak_pair_force_n", "persistent_pair_count"):
            log[f"SelfContact/{name}"] = contact_metrics[name].mean().item()


        # 计时器在终止判断阶段保存了重置前的快照。
        snapshot = self._getup_progress_snapshot
        extras["getup_progress"] = {
            key: value.clone()
            for key, value in snapshot.items()
        }
        extras["getup_progress"]["motion_ids"] = motion_ids
        extras["getup_progress"]["birth_types"] = birth_types
        extras["getup_progress"]["bank_row_ids"] = bank_row_ids
        extras["getup_progress"]["recovery_row_ids"] = recovery_row_ids
        if roll_rows is not None:
            extras["getup_progress"]["roll_row_ids"] = roll_rows

        progress_cfg = self.termination_manager.get_term_cfg("progress")
        required_hold = float(progress_cfg.params["hold_time"])
        extras["getup_progress"]["zero_assist_episode"] = (episode_force_cap == 0.0)
        extras["getup_progress"]["stable_at_end"] = (
            snapshot["hold_seconds"] + 1e-6 >= required_hold
        )

        # State machine ran before rewards; snapshots survive auto-reset.
        state = goal_state(self)
        extras["goal_next_mode"] = state.next_mode.clone()
        extras["goal_task_reward"] = self.step_dt * (
            state.recovery_reward + state.standing_reward + state.balance_reward + state.locomotion_reward
        )
        if "walk_probability" in self.cfg.goal_mode_cfg:
            # 行走分量已包含在 goal_task_reward 中，额外传递是为了独立加权。
            extras["walk_task_reward"] = self.step_dt * state.locomotion_reward
            log["Goal/locomotion_fraction"] = (state.next_mode == 1).float().mean()
        else:
            log["Goal/standing_fraction"] = (state.next_mode == 1).float().mean()
        log["Goal/balance_recovery_fraction"] = (state.next_mode == 2).float().mean()

        if protection is not None:
            protection.record(self, state, terminated | truncated, snapshot, strong)
        if push_course is not None:
            push_course.after_step(terminated | truncated, snapshot, state.next_mode)
            log.update(push_course.metrics())

        return (
            observations,
            rewards,
            terminated,
            truncated,
            extras,
        )

    def _reset_idx(self, env_ids):
        episode_stats = None
        walk_course = getattr(self, "_walk_rsi", None)
        # 自动重置仍要统计刚结束的动作，手动重置则直接丢弃在途事件。
        if not getattr(self, "_amp_capture_active", False):
            protection = getattr(self, "_protection_monitor", None)
            if protection is not None:
                protection.reset(env_ids)

        if (
            getattr(self, "_amp_capture_active", False)
            and hasattr(self, "_self_contact_terminal")
            and len(env_ids) > 0
        ):
            terminal_contact = (
                self.scene.sensors["self_contact"].snapshot(env_ids)
            )
            for name, value in terminal_contact.items():
                self._self_contact_terminal[name][env_ids] = value
            self._self_contact_terminal_mask[env_ids] = True

        # 初始化或手动 reset 不算已完成的训练回合。
        # 只在真实 step 引起自动重置时统计。
        if (
            getattr(self, "_amp_capture_active", False)
            and len(env_ids) > 0
            and hasattr(self, "_getup_progress_snapshot")
        ):
            snapshot = self._getup_progress_snapshot

            episode_stats = {
                key: value[env_ids].clone()
                for key, value in snapshot.items()
            }
            if "walk_probability" in self.cfg.goal_mode_cfg:
                state = goal_state(self)
                c = self.cfg.goal_mode_cfg
                # Reserve an unbiased control cohort, including unsuccessful attempts.
                slots = getattr(self, "_specialists", None)
                if slots is not None:
                    # 出生分组也会在 reset 时重抽，先保存刚结束的回合。
                    if walk_course is not None:
                        episode_stats["static_walk_birth"] = walk_course.static_start[env_ids].clone()
                    if hasattr(self, "_standing_rsi"):
                        episode_stats["standing_source"] = self._standing_rsi.source[env_ids].clone()
                    # 自动重置会重装专项时钟，必须保留终止帧的任务结果。
                    episode_stats["finished_specialist_horizon"] = (
                        (slots.remaining[env_ids] <= 0) & (state.next_mode[env_ids] == LOCOMOTION)
                    )
                episode_stats["quiet"] = (
                    (state.walk_draw[env_ids] >= c["walk_probability"])
                    & (state.push_draw[env_ids] >= self._push_curriculum.cfg["push_probability"]
                       if getattr(self, "_push_curriculum", None) is not None
                       and self._push_curriculum.active else True)
                )
                for key in (
                    "natural_push", "push_sent", "walk_decided", "walk_started",
                    "walk_distance", "walk_fell", "walk_resumed", "walk_interrupted",
                    "moving_steps", "tracked_steps",
                ):
                    episode_stats[key] = getattr(state, key)[env_ids].clone()
            episode_stats["motion_ids"] = (
                self._getup_reference_motion_ids[
                    env_ids
                ].clone()
            )
            episode_stats["birth_types"] = (
                self._getup_birth_types[env_ids].clone()
            )
            episode_stats["bank_row_ids"] = (
                self._getup_bank_row_ids[env_ids].clone()
            )
            episode_stats["recovery_row_ids"] = (
                self._getup_recovery_row_ids[env_ids].clone()
            )
            if "finished_specialist_horizon" in episode_stats:
                # 专项只留 1 秒收步。晋级和日志共用终止帧判据，在重抽出生类型前结算。
                moving = episode_stats["moving_steps"]
                episode_stats["walk_success"] = (
                    episode_stats["finished_specialist_horizon"]
                    & ~episode_stats["walk_fell"]
                    & (moving * self.step_dt >= 1.0)
                    & (episode_stats["tracked_steps"] * 2 >= moving)
                )
                if walk_course is not None:
                    walk_course.finish_episodes(env_ids, episode_stats)

        push_course = get_push_curriculum(self)
        if episode_stats is not None and push_course is not None:
            push_course.finish_episodes(
                env_ids, episode_stats, goal_state(self).next_mode[env_ids]
            )

        if episode_stats is not None:
            self._getup_assist.finish_episodes(
                env_ids,
                episode_stats["motion_ids"],
                episode_stats["hold_seconds"],
            )

        walk_cfg = getattr(self.cfg, "walk_rsi_cfg", None)
        if walk_cfg and walk_cfg["enabled"] and self.cfg.assist_curriculum_enabled:
            if not hasattr(self, "_walk_rsi"):
                from .mdp.locomotion.walk_rsi import WalkRSI
                with torch.inference_mode(False):
                    self._walk_rsi = WalkRSI(self)

        # 父类先捕获 AMP 终止状态，再执行实际重置。
        super()._reset_idx(env_ids)

        reset_goal_mode(self, env_ids)
        walk_course = getattr(self, "_walk_rsi", None)
        if walk_course is not None and walk_course.active:
            walk_course.start(self, env_ids, goal_state(self))

        # 初始化时也会执行 reset，因此在这里延迟创建。
        if not hasattr(self, "_getup_assist"):
            with torch.inference_mode(False):
                self._getup_assist = GetUpAssist(self)

        self._getup_assist.reset(env_ids)
        if hasattr(self, "_standing_rsi"):
            self._standing_rsi.start(self, env_ids, goal_state(self))

        if push_course is not None:
            push_course.reset(env_ids)
            push_course.start_rsi(env_ids, goal_state(self))

        log = self.extras.setdefault("log", {})
        if push_course is not None:
            log.update(push_course.metrics())

        if episode_stats is None:
            return

        # 站姿出生不能抬高起身成功率或辅助课程指标。
        if walk_course is not None:
            rsi = episode_stats["birth_types"] == WALK_RSI
            log["WalkRSI/active"] = float(walk_course.active)
            log["WalkRSI/stage"] = float(walk_course.stage)
            log["WalkRSI/static_probability"] = walk_course.static_probability
            log["WalkRSI/episode_fraction"] = rsi.float().mean()
            if rsi.any():
                log["WalkRSI/fall_rate"] = episode_stats["walk_fell"][rsi].float().mean()
                log["WalkRSI/distance"] = episode_stats["walk_distance"][rsi].mean()
                steps = episode_stats["moving_steps"][rsi].sum().clamp_min(1)
                log["WalkRSI/tracking_rate"] = episode_stats["tracked_steps"][rsi].sum() / steps
                if "walk_success" in episode_stats:
                    success = episode_stats["walk_success"][rsi].float()
                    log["WalkRSI/success_rate"] = success
                    if "static_walk_birth" in episode_stats:
                        static = episode_stats["static_walk_birth"][rsi]
                        for label, mask in (("static", static), ("dynamic", ~static)):
                            if mask.any():
                                log[f"WalkRSI/{label}_success_rate"] = success[mask]
        births = episode_stats["birth_types"]
        stand = births == STANDING_RSI
        if "standing_source" in episode_stats and stand.any():
            # 末态必须完整走完专项时钟、仍在静站，并满足与普通起身相同的连续保持要求。
            duration = self.cfg.terminations.progress.params["hold_time"]
            finished = episode_stats["finished_specialist_horizon"][stand]
            success = finished & (episode_stats["hold_seconds"][stand] + 1e-6 >= duration)
            log["StandingRSI/success_rate"] = success.float()
            log["StandingRSI/ever_stable_rate"] = episode_stats["succeeded"][stand].float()
            source = episode_stats["standing_source"][stand]
            for index, label in enumerate(("quiet", "transition", "drift")):
                selected = source == index
                log[f"StandingRSI/{label}_fraction"] = selected.float()
                if selected.any():
                    log[f"StandingRSI/{label}_success_rate"] = success[selected].float()
        push = births == PUSH_RSI
        log["PushRSI/episode_fraction"] = push.float().mean()
        if push.any():
            log["PushRSI/sent_rate"] = episode_stats["push_sent"][push].float()
        getup_episode = (births < 5) | (births == ROLL_FAILURE_RSI)
        if hasattr(self, "_roll_failure_bank"):
            log["RollRSI/episode_fraction"] = (births == ROLL_FAILURE_RSI).float()
        if not bool(getup_episode.any()):
            return
        episode_stats = {
            key: value[getup_episode] for key, value in episode_stats.items()
        }

        # 父类重置会重建 extras["log"]，所以在它之后写入。
        log = self.extras.setdefault("log", {})
        log["Assist/stage"] = float(
            self._getup_assist.stage
        )
        log["Assist/force_cap_n"] = float(
            self._getup_assist.levels[
                self._getup_assist.stage
            ]
        )

        if "post_assist_succeeded" in episode_stats:
            post_success = episode_stats[
                "post_assist_succeeded"
            ]
            log["Assist/post_withdraw_success_rate"] = (
                post_success.float().mean().item()
            )

            zero = (
                episode_stats["assist_episode_force_n"] == 0
            )
            if bool(zero.any()):
                log["Assist/zero_force_success_rate"] = (
                    post_success[zero].float().mean().item()
                )
        succeeded = episode_stats["succeeded"]
        # 只对完整参考首帧统计。使用重置前的出生库 ID，避免中段 RSI 或再次摔倒改变分组。
        initial = episode_stats["birth_types"] == 0
        motion_ids = episode_stats["motion_ids"]
        for label, names in (("prone", ("139_16", "139_17", "_prone_")),
                             ("supine", ("_supine_",))):
            selected = torch.zeros_like(initial)
            for i, path in enumerate(self._getup_reference_motion_paths):
                if any(token in str(path).split("/")[-1] for token in names):
                    selected |= motion_ids == i
            mask = initial & selected
            if mask.any():
                log[f"GetUp/{label}_initial/success_rate"] = succeeded[mask].float()

        first_time = episode_stats["first_success_time"]
        max_hold = episode_stats["max_hold_seconds"]
        final_hold = episode_stats["hold_seconds"]
        log["GetUp/success_rate"] = (
            succeeded.float().mean().item()
        )
        log["GetUp/max_hold_seconds"] = (
            max_hold.mean().item()
        )
        log["GetUp/final_hold_seconds"] = (
            final_hold.mean().item()
        )

        required_hold = float(self.cfg.terminations.progress.params["hold_time"])
        log["GetUp/stable_at_end_rate"] = (
            (final_hold + 1e-6 >= required_hold).float().mean().item()
        )
        if "walk_started" in episode_stats:
            walked = episode_stats["walk_started"]
            pushed = episode_stats["natural_push"]
            decided = episode_stats["walk_decided"]
            if decided.any():
                rate = walked[decided].float().mean().item()
                log["Locomotion/walk_assignment_rate"] = rate
                log["Locomotion/stand_assignment_rate"] = 1 - rate
                log["Push/assignment_rate"] = pushed[decided].float().mean().item()
                log["Push/actual_push_rate"] = episode_stats["push_sent"][decided].float().mean().item()
            # 分母只包含抽中推扰的回合，避免静止组掩盖行走组未实际受推的情况。
            for label, selected in (("walk", pushed & walked), ("stand", pushed & ~walked)):
                if selected.any():
                    log[f"Push/{label}_sent_given_assignment"] = (
                        episode_stats["push_sent"][selected].float().mean().item()
                    )
            # 只统计实际完成分配的回合，保留逐回合结果供 RSL-RL 拼接后求均值。
            # 站立要求末态站稳，行走还需至少 1 秒运动且至少一半运动步跟踪达标。
            standing = decided & ~walked
            stable_end = final_hold + 1e-6 >= required_hold
            steps = episode_stats["moving_steps"]
            walk_ok = (steps * self.step_dt >= 1.0) & (episode_stats["tracked_steps"] * 2 >= steps)
            completed = stable_end & (~walked | walk_ok)
            if decided.any():
                log["Locomotion/success_rate"] = completed[decided].float()
            if standing.any():
                log["Locomotion/stand_success_rate"] = stable_end[standing].float()
            if walked.any():
                log["Locomotion/walk_distance"] = episode_stats["walk_distance"][walked].mean().item()
                log["Locomotion/walk_fall_rate"] = episode_stats["walk_fell"][walked].float().mean().item()
                log["Locomotion/walk_completion_rate"] = completed[walked].float()
            interrupted = episode_stats["walk_interrupted"]
            if interrupted.any():
                log["Locomotion/walk_resume_rate"] = episode_stats["walk_resumed"][interrupted].float().mean().item()
            for label, mask in (("walk", walked), ("natural_push", pushed), ("quiet", episode_stats["quiet"])):
                if mask.any():
                    log[f"GetUp/{label}/success_rate"] = succeeded[mask].float().mean().item()
                    log[f"GetUp/{label}/stable_at_end_rate"] = (
                        final_hold[mask] + 1e-6 >= required_hold
                    ).float().mean().item()
        if hasattr(self, "_roll_failure_bank"):
            # 原仰卧首帧与补充 RSI 分开看，避免初态变化掩盖首帧退化。
            for i, path in enumerate(self._getup_reference_motion_paths):
                if "supine_roll" in path:
                    mask = (episode_stats["birth_types"] == 0) & (episode_stats["motion_ids"] == i)
                    if mask.any():
                        side = "mirror" if "mirror" in path else "original"
                        log[f"GetUp/supine_{side}/success_rate"] = succeeded[mask].float()
        for birth_id, birth_name in GETUP_BIRTH_NAMES.items():
            selected = episode_stats["birth_types"] == birth_id
            if not bool(selected.any()):
                continue
            prefix = f"GetUp/{birth_name}"
            log[f"{prefix}/success_rate"] = (
                succeeded[selected].float().mean().item()
            )

            log[f"{prefix}/stable_at_end_rate"] = (
                (final_hold[selected] + 1e-6 >= required_hold)
                .float()
                .mean()
                .item()
            )

        # 只对成功回合计算首次成功时间。
        # 本批没有成功回合时不写该指标。
        if bool(succeeded.any()):
            log["GetUp/first_success_seconds"] = (
                first_time[succeeded].mean().item()
            )

        # Per-motion/row metadata remain in extras for offline acceptance reports.
