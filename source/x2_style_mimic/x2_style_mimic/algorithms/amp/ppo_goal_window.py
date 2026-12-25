"""PPO with one goal-conditioned AMP discriminator and mode-specific negative replay pools."""
from copy import deepcopy
import math
import torch
from rsl_rl.algorithms import PPO
from .smooth_ppo import SmoothPPO
from .conditional_discrimination import GoalAMPDiscriminator
from .style_rewards import style_reward_from_score
from .weight_curriculum import AMPWeightCurriculum
from .reference_pool import PhaseReference
from .history import AMPHistory
from ...tasks.manager_based.x2_style_mimic.mdp.amp.amp_process import align_joint_velocity
from .replay_buffer import AMPWindowReplayBuffer

def _checkpoint_settings(settings):
    """兼容此前将 Walk 权重单列的存档，保留其余配置的一致性校验。"""
    if "walk_task_weight" in settings and len(settings["task_reward_weights"]) == 3:
        settings = settings.copy()
        settings["task_reward_weights"] = (*settings["task_reward_weights"], settings.pop("walk_task_weight"))
    return settings


def amp_route(modes, commands, stand_threshold):
    """仅按当前指令拆分 Locomotion，物理状态机仍为三态。"""
    walking = (modes == 1) & (commands.norm(dim=-1) >= stand_threshold)
    return torch.where(walking, 3, modes)


def route_advantages(raw, modes, commands, minimum, stand_threshold):
    """仅改变 PPO 策略优势。稀有或退化组退回全局尺度，避免放大噪声。"""
    routes = amp_route(modes, commands, stand_threshold)
    global_std, global_mean = torch.std_mean(raw, unbiased=False)
    result = (raw - global_mean) / (global_std + 1e-8)
    # 组内方差过小时，限制相对于全局归一化的放大倍率。
    floor = (0.25 * global_std).clamp_min(1e-6)
    for route in range(4):
        selected = routes == route
        values = raw[selected]
        if values.numel() >= minimum:
            std, mean = torch.std_mean(values, unbiased=False)
            result[selected] = torch.where(
                std > 1e-6, (values - mean) / torch.maximum(std, floor), result[selected],
            )
    return result


def mode_budget(reference, supply, fresh, budget, uniform, reuse_cap):
    """Capped proportional allocation, one budget for the whole PPO iteration."""
    caps = [int(n * reuse_cap) for n in fresh]
    ids = [i for i, cap in enumerate(caps) if cap]
    counts = [0] * len(caps)
    if not ids:
        return counts
    mass = {i: math.sqrt(reference[i] * supply[i]) for i in ids}
    total = sum(mass.values())
    weights = {i: (1-uniform)*mass[i]/total + uniform/len(ids) for i in ids}
    while ids and budget:
        norm = sum(weights[i] for i in ids)
        shares = {i: budget * weights[i] / norm for i in ids}
        full = [i for i in ids if shares[i] >= caps[i]]
        if full:
            for i in full:
                counts[i] = caps[i]
                budget -= caps[i]
                ids.remove(i)
            continue
        for i in ids:
            counts[i] = int(shares[i])
            budget -= counts[i]
        for i in sorted(ids, key=lambda i: shares[i]-counts[i], reverse=True)[:budget]:
            counts[i] += 1
        break
    return counts


class TransitionStats:
    """Aggregate transitions, not averages of per-step fractions."""
    def __init__(self, device):
        self.age = None
        with torch.inference_mode(False):
            self.totals = torch.zeros(4, device=device, dtype=torch.long)
            self.windows = torch.zeros((3, 2), device=device, dtype=torch.float64)

    def record(self, old, new, done, history, valid, reward):
        if self.age is None:
            with torch.inference_mode(False):
                self.age = torch.zeros_like(old)
        # Count actual actions in Balance, including its last action before reset.
        active = old == 2
        self.age.add_(active.long())
        end = active & ((new != 2) | done)
        self.totals.add_(torch.stack((
            end.sum(), (end & (new == 1)).sum(), (end & (new == 0)).sum(),
            (self.age * end).sum(),
        )))
        self.age.masked_fill_(end | done, 0)
        # -1 denotes unfilled history after reset. A real change takes precedence.
        # old/new 是状态机三态，history 是 AMP 路由。返回行走也属于返回 Locomotion。
        switched = ((history >= 0) & (history != history[:, -1:])).any(1)
        masks = torch.stack((switched, valid, ~valid & ~switched))
        self.windows[:, 0].add_(masks.sum(1))
        self.windows[:, 1].add_((masks * reward.detach()).sum(1))

    def flush(self, dt):
        count, returned, fallen, steps = self.totals.tolist()
        result = {"balance/completed": count}
        if count:
            result.update({"balance/mean_duration_s": steps * dt / count,
                           "balance/return_rate": returned / count,
                           "balance/fall_rate": fallen / count,
                           "balance/truncated_rate": (count-returned-fallen) / count})
        for key, (n, total) in zip(("switch", "steady", "initial"), self.windows.tolist()):
            result[f"amp/{key}_steps"] = n
            if n:
                result[f"amp/{key}_reward"] = total / n
        self.totals.zero_()
        self.windows.zero_()
        return result


class GoalAMPWindowPPO(SmoothPPO):
    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        c=cfg['algorithm']['amp_cfg']
        if abs(env.unwrapped.step_dt-c['step_dt'])>1e-8:raise ValueError('AMP dt mismatch')
        if c.get("amp_joint_version") != getattr(env.unwrapped.cfg, "amp_joint_version", None):
            raise ValueError("策略与参考的 AMP 关节观测版本不同")
        algorithm=PPO.construct_algorithm(obs,env,cfg,device)
        algorithm._getup_env=env.unwrapped
        return algorithm

    def __init__(self,*args,amp_cfg,**kwargs):
        if kwargs.get('multi_gpu_cfg') is not None:raise ValueError('Single GPU only')
        super().__init__(*args,**kwargs)
        if self.rnd is not None:raise ValueError('RND not supported by this reward mixer')
        self.amp_cfg=deepcopy(amp_cfg)
        c=self.amp_cfg
        self.style_weight_curriculum = AMPWeightCurriculum(
            self.amp_cfg["weight_curriculum"],
            fixed_weight=self.amp_cfg["style_reward_weight"],
        )
        self.split_locomotion = bool(c.get("amp_pool_file"))
        # V140 的四项任务共用三态观测。风格系数仍按物理状态索引。
        self.num_modes = 3 if self.split_locomotion else len(c["task_reward_weights"])
        if self.num_modes not in (3, 4):
            raise ValueError("Expected three or four goal modes")
        self.multi_head = c.get("multi_head", False)
        for name, expected in (
            ("task_reward_weights", 4 if self.split_locomotion else self.num_modes),
            ("style_reward_mode_scales", self.num_modes),
        ):
            values = c[name]
            if len(values) != expected:
                raise ValueError(f"{name} 必须包含 {expected} 项")
            if not all(
                math.isfinite(float(x)) and float(x) >= 0.0
                for x in values
            ):
                raise ValueError(f"{name} 必须是非负有限数")
        # Validate the selected mapping through the shared interface, not a local allow-list.
        style_reward_from_score(
            torch.zeros(1, device=self.device), mapping=c["style_reward_mapping"]
        )
        self.sampling = c.get("mode_sampling")
        if self.sampling and not (0 <= self.sampling["uniform"] <= 1 and
                                  0 <= self.sampling["ema"] < 1 and self.sampling["reuse_cap"] >= 1):
            raise ValueError("Invalid mode sampling parameters")
        self.reference=PhaseReference(c,self.device)
        self.num_heads = self.reference.num_modes
        self.window_ema = [0.] * self.num_heads
        self.mode_names = tuple(self.reference.MODE_IDS)[:self.num_heads]
        initial=torch.cat([self.reference.sample(i,2048) for i in range(self.num_heads)],0).flatten(0,1)
        self.discriminator=GoalAMPDiscriminator(multi_head=self.multi_head, num_modes=self.num_heads,reference_states=initial,num_steps=c['num_steps'],
            learning_rate=c['learning_rate'],gradient_penalty=c['gradient_penalty'],
            trunk_weight_decay=c['trunk_weight_decay'],head_weight_decay=c['head_weight_decay'],
            normalization_clip=c['normalization_clip'])
        capacity = c["buffer_capacity_per_mode"]
        if isinstance(capacity, int):
            capacity = [capacity] * self.num_heads
        if len(capacity) != self.num_heads or min(capacity) < 1:
            raise ValueError("每个模式必须配置正数容量")
        self.buffers = [
            AMPWindowReplayBuffer(
                capacity=size, state_dim=initial.shape[-1],
                num_steps=c["num_steps"], device=self.device,
            )
            for size in capacity
        ]
        self.transitions = TransitionStats(self.device) if self.multi_head else None
        self.history=None;self.mode_history=None;self.waiting=False;self.update_credit=0.
        self._clear_metrics()
        print('[Goal AMP] Reference clips per pool', dict(zip(self.mode_names, map(len, self.reference.pools))))

    def _clear_metrics(self):
        self.sample_sums = {}
        self.online = {}
        self.metrics = {}
        self.metric_count = 0
        self.new_windows = [0] * self.num_heads
        self.opportunities = 0

    def act(self, obs):
        if self.waiting:
            raise RuntimeError("act called twice")
        current = obs["amp"].to(self.device)
        if obs["goal"].shape[-1] != self.num_modes + (6 if self.multi_head else 3):
            raise ValueError("Goal observation and AMP mode count disagree")
        mode = obs["goal"][:, :self.num_modes].argmax(-1).long().to(self.device)
        if self.history is None:
            steps = self.amp_cfg["num_steps"]
            with torch.inference_mode(False):
                self.history = AMPHistory(len(current), current.shape[-1], steps, self.device)
                self.mode_history = torch.full((len(current), steps), -1, dtype=torch.long, device=self.device)
        fresh = self.history.counts == 0
        self.history.begin(current)
        # 同一物理状态 Locomotion 根据指令进入 Standing 或 Walk 判别头。
        self.action_route = mode
        if self.split_locomotion:
            self.action_command = obs["velocity_command"].clone()
            self.stand_threshold = self._getup_env.cfg.goal_mode_cfg["command_gate_start"]
            self.action_route = amp_route(mode, self.action_command, self.stand_threshold)
        self.mode_history[fresh] = -1
        self.mode_history[:, -1] = self.action_route
        self.action_mode = mode.clone()
        action = super().act(obs)
        self.waiting = True
        return action

    def process_env_step(self, obs, rewards, dones, extras):
        """用执行动作时的模式加权，用步后且重置前的状态更新 AMP 窗口。"""
        if not self.waiting:
            raise RuntimeError("process_env_step without act")
        done = dones.to(self.device).bool()
        if not torch.equal(done, extras["amp_terminal_mask"].to(self.device).bool()):
            raise RuntimeError("Terminal capture mismatch")
        if self.style_weight_curriculum.enabled:
            self._observe_style_curriculum(done, extras["getup_progress"])

        following_mode = extras["goal_next_mode"].to(self.device).long()
        raw, online_scores, valid = self._score_windows(obs, extras, done, following_mode)
        action_mode = self.action_mode.to(rewards.device)
        task = extras["goal_task_reward"].to(rewards.device)
        task_part, style_part, regularization = self._mix_rewards(rewards, task, raw, action_mode, extras)
        mixed = task_part + style_part + regularization

        self._record_online(extras, action_mode, valid, raw, online_scores, task_part, style_part, regularization)
        if self.transitions is not None:
            self.transitions.record(action_mode, following_mode, done, self.mode_history, valid, mixed)
        self.mode_history[done] = -1
        if not torch.isfinite(mixed).all():
            raise ValueError("Nonfinite mixed reward")
        self._record_step_metrics(
            action_mode, following_mode, task=task, task_scaled=task_part, style_raw=raw,
            style_scaled=style_part, regularization=regularization, valid_window=valid.float(),
        )
        super().process_env_step(obs, mixed, dones, extras)
        self.waiting = False

    def _observe_style_curriculum(self, done, progress):
        """动态风格课程启用时才收集无辅助回合。"""
        birth_types = progress["birth_types"].to(self.device).long()
        zero_assist = progress["zero_assist_episode"].to(self.device).bool()
        eligible = done & zero_assist & (birth_types != 2) & (birth_types < 5)
        if bool(eligible.any()):
            success = progress["succeeded"].to(self.device).bool()
            stable = progress["stable_at_end"].to(self.device).bool()
            self.style_weight_curriculum.observe(
                success[eligible].detach().cpu().tolist(),
                stable[eligible].detach().cpu().tolist(),
            )

    def _score_windows(self, obs, extras, done, following_mode):
        """只对同一判别头内连续有效的窗口打分、入池。"""
        windows, valid = self.history.advance(extras["amp_next_state"].to(self.device), done)
        if self.amp_cfg.get("amp_joint_version"):
            # advance 返回独立窗口，差分不会改写历史或跨 reset。无效窗口不进奖励或经验池。
            align_joint_velocity(windows, self.amp_cfg["step_dt"])
        modes = following_mode
        if self.split_locomotion:
            # 终止步的 obs 已经换成新回合，终态沿用本步指令。
            command = torch.where(done[:, None], self.action_command, obs["velocity_command"])
            modes = amp_route(following_mode, command, self.stand_threshold)
        self.mode_history[:, :-1] = self.mode_history[:, 1:].clone()
        self.mode_history[:, -1] = modes
        valid &= (self.mode_history == modes[:, None]).all(-1)
        raw = torch.zeros(len(done), device=self.device)
        online_scores = torch.zeros_like(raw)
        if bool(valid.any()):
            with torch.no_grad():
                scores = self.discriminator(windows[valid], modes[valid])
                online_scores[valid] = scores
                raw[valid] = style_reward_from_score(
                    scores, mapping=self.amp_cfg["style_reward_mapping"]
                ).to(raw.dtype)
        for mode in range(self.num_heads):
            selected = valid & (modes == mode)
            self.buffers[mode].add(windows, selected)
            self.new_windows[mode] += int(selected.sum())
        self.opportunities += len(done)
        return raw, online_scores, valid

    def _mix_rewards(self, rewards, task, raw, action_mode, extras):
        """环境已对任务和正则项乘过 dt。这里只给 AMP 补 dt，正则项原样保留。"""
        if task.shape != rewards.shape:
            raise ValueError("Task snapshot shape mismatch")
        regularization = rewards - task
        c = self.amp_cfg
        task_weights = rewards.new_tensor(c["task_reward_weights"])[action_mode]
        style_scales = rewards.new_tensor(c["style_reward_mode_scales"])[action_mode]
        if self.split_locomotion:
            # 启停时两项可以同时非零。先拆分再加权，避免重复计入或误乘正则项。
            walk_task = extras["walk_task_reward"].to(rewards.device)
            task_part = task_weights * (task - walk_task) + c["task_reward_weights"][3] * walk_task
        else:
            task_part = task_weights * task
        style_part = (
            float(self.style_weight_curriculum.weight)
            * style_scales * raw.to(rewards.device) * float(c["step_dt"])
        )
        return task_part, style_part, regularization

    def _record_online(self, extras, action_mode, valid, raw, online_scores, task_part, style_part, regularization):
        # 分数仅统计有效窗口，实际收益包含切换时的零奖励。
        groups = {name: self.action_route == i for i, name in enumerate(self.mode_names)}
        if self.split_locomotion:
            groups["locomotion"] = action_mode == 1
        if "walk_sample" in extras:
            groups["locomotion/walk"] = extras["walk_sample"][:, 0].bool()
            groups["locomotion/stand"] = extras["stand_sample"][:, 0].bool()
        # 只统计判别器实际打分的窗口，排除重置或模式切换时的补零。
        zero_style = valid & (raw == 0)
        for name, mask in groups.items():
            sums = torch.stack((
                mask.sum(), (mask & valid).sum(), (mask * online_scores).sum(),
                (mask * style_part).sum(), (mask * task_part).sum(),
                (mask * regularization).sum(), (mask * style_part.square()).sum(),
                (mask & zero_style).sum(),
            ))
            self.online[name] = self.online.get(name, 0) + sums

        for key in ("walk_sample", "walk_rsi_sample", "stand_sample", "slip_sample", "frequency_sample"):
            if key in extras:
                sample = extras[key]
                total = (sample * sample[:, :1]).sum(0)
                self.sample_sums[key] = self.sample_sums.get(key, 0.) + total

    def _record_step_metrics(self, action_mode, following_mode, **rewards):
        for key, value in rewards.items():
            self.metrics[key] = self.metrics.get(key, 0.) + value.float().mean().item()
        # Rollout means of transition snapshots, including pre-reset terminal modes.
        for key, value in {
            "recovery_fraction": (following_mode == 0).float(),
            "standing_fraction": (following_mode == 1).float(),
            "balance_recovery_fraction": (following_mode == 2).float(),
            **({"walk_fraction": (following_mode == 3).float()} if self.num_modes == 4 else {}),
            "switch_fraction_per_step": (following_mode != action_mode).float(),
        }.items():
            self.metrics[key] = self.metrics.get(key, 0.) + value.mean().item()
        self.metric_count += 1

    def compute_returns(self, obs):
        super().compute_returns(obs)
        minimum = self.amp_cfg.get("route_advantage_min_samples")
        if minimum is None:
            return
        if self.normalize_advantage_per_mini_batch or minimum < 2 or self.num_modes != 3:
            raise ValueError("分任务归一化要求三模式、至少两个样本且关闭 minibatch 二次归一化")
        # 用动作发出时的观测分组，不能用自动重置后的下一帧。
        st = self.storage
        modes = st.observations["goal"][..., :3].argmax(dim=-1)
        commands = st.observations["velocity_command"]
        threshold = self._getup_env.cfg.goal_mode_cfg["command_gate_start"]
        st.advantages = route_advantages(st.returns - st.values, modes, commands, minimum, threshold)

    def update(self):
        if self.waiting:raise RuntimeError('Unfinished transition')
        result=super().update();c=self.amp_cfg;totals={};completed=0
        scores_by_mode = torch.zeros(3, self.num_heads, device=self.device)
        draws = [0] * self.num_heads
        if self.sampling:
            decay = self.sampling["ema"]
            self.window_ema = [decay * old + (1-decay) * n
                               for old, n in zip(self.window_ema, self.new_windows)]
        available=[i for i in range(self.num_heads) if self.buffers[i].size and self.new_windows[i]>0]
        target_updates=int(c['updates_per_iteration'])*sum(self.new_windows)/max(self.opportunities,1)
        updates=0
        if available:
            budget=self.update_credit+target_updates
            updates=min(int(c['updates_per_iteration']),int(budget+1e-9))
            self.update_credit=max(0.,budget-updates)
            batch = int(c["batch_size"])
            if self.sampling:
                draws = mode_budget(self.reference.effective_windows, self.window_ema, self.new_windows,
                                    batch * updates, self.sampling["uniform"], self.sampling["reuse_cap"])
            else:
                for i in available:
                    draws[i] = updates * (batch // len(available))
            for u in range(updates):
                # Split contiguous quotas round-robin so each minibatch stays balanced in size.
                offset = 0
                quota = {}
                for i in available:
                    n = draws[i] // updates + int((u-offset) % updates < draws[i] % updates)
                    offset += draws[i]
                    if n:
                        quota[i] = n
                if not quota:
                    continue
                positive = torch.cat([self.reference.sample(i,n) for i,n in quota.items()])
                negative = torch.cat([self.buffers[i].sample(n) for i,n in quota.items()])
                modes = torch.cat([torch.full((n,), i, dtype=torch.long, device=self.device)
                                   for i,n in quota.items()])
                values=self.discriminator.update(positive,negative,modes)
                scores_by_mode += self.discriminator.last_mode_scores
                for k,v in values.items():totals[k]=totals.get(k,0.)+v
                completed+=1
        for k,v in totals.items():result['amp/'+k]=v/completed
        if self.transitions is not None:
            result.update(self.transitions.flush(c["step_dt"]))
        for k,v in self.metrics.items():
            if k not in ('task', 'recovery_fraction', 'standing_fraction', 'balance_recovery_fraction', 'switch_fraction_per_step'):
                result['amp/'+k]=v/max(self.metric_count,1)
        for name, sums in self.online.items():
            count, valid_count, score, style, task, reg, second, zero_count = sums.tolist()
            prefix = f"amp/{name}/"
            if name == "balance_recovery" and count:
                result["balance/valid_amp_fraction"] = valid_count / count
            if valid_count:
                result[prefix + "online_score"] = score / valid_count
                result[prefix + "zero_reward_fraction"] = zero_count / valid_count
            if count:
                result[prefix + "style_reward"] = style / count
                result[prefix + "style_std"] = math.sqrt(max(0., second/count - (style/count)**2))
                result[prefix + "task_reward"] = task / count
                result[prefix + "regularization"] = reg / count
            if name.startswith("locomotion/"):
                result[name + "_active_fraction"] = count / max(self.opportunities, 1)

        score_rows = scores_by_mode.T.tolist()
        for mode,name in enumerate(self.mode_names):
            count, ref, policy = score_rows[mode]
            if count:
                result[f'amp/{name}/reference_score'] = ref/count
                result[f'amp/{name}/policy_score'] = policy/count
            result[f'amp/{name}/new_windows'] = self.new_windows[mode]
            result[f'amp/{name}/draws_per_new'] = draws[mode] / max(1, self.new_windows[mode])
            result[f'amp/{name}/buffer_size']=self.buffers[mode].size
        for key, fields in (
            ("stand_sample", ("locomotion/stand_velocity",)),
            ("slip_sample", ("locomotion/foot_slip_speed",)),
            ("walk_sample", ("walk/command_vx", "walk/actual_vx", "walk/xy_error_mps",
                             "walk/yaw_error_rad_s", "walk/single_support_fraction",
                             "walk/recent_single_fraction", "walk/double_support_fraction")),
            ("walk_rsi_sample", ("walk_rsi/command_vx", "walk_rsi/actual_vx", "walk_rsi/xy_error_mps",
                                 "walk_rsi/yaw_error_rad_s", "walk_rsi/single_support_fraction",
                                 "walk_rsi/recent_single_fraction", "walk_rsi/double_support_fraction")),
            ("frequency_sample", ("action/raw_25hz_pp", "action/sent_25hz_pp_rad",
                                  "action/sent_reversal_fraction")),
        ):
            if key in self.sample_sums:
                count, *values = self.sample_sums[key].tolist()
                result[key + "_count"] = count
                if count:
                    if key in ("walk_sample", "walk_rsi_sample") and len(values) == len(fields) + 3:
                        # 单独统计每个落脚事件的时长，避免被其余无落脚控制步稀释。
                        *values, landings, seconds, bonus = values
                        prefix = key.removesuffix("_sample")
                        result[f"{prefix}/touchdowns_per_s"] = landings / (count * c["step_dt"])
                        result[f"{prefix}/air_reward_per_step"] = bonus * c["task_reward_weights"][3 if self.split_locomotion else 1] / count
                        if landings:
                            result[f"{prefix}/air_time_s"] = seconds / landings
                    result.update({name: value/count for name, value in zip(fields, values, strict=True)})
        result['amp/discriminator_updates']=completed
        result["amp/style_weight"] = float(self.style_weight_curriculum.weight)
        if self.style_weight_curriculum.enabled:
            success_rate, stable_rate = self.style_weight_curriculum.rates()
            result["amp/curriculum_success_rate"] = success_rate
            result["amp/curriculum_stable_at_end_rate"] = stable_rate
            result["amp/curriculum_episode_count"] = float(len(self.style_weight_curriculum.records))
        # Rollout rewards/logs above use the old weight; apply any change next rollout.
        self.tensorboard_metrics = {
            k: self.metrics[k] / max(self.metric_count, 1)
            for k in ("recovery_fraction", "standing_fraction", "balance_recovery_fraction", "walk_fraction", "switch_fraction_per_step")
            if k in self.metrics
        }
        if self.multi_head:
            self.tensorboard_metrics["locomotion_fraction"] = self.tensorboard_metrics.pop("standing_fraction")
        sampler = getattr(self._getup_env, "_recovery_sampler", None)
        if sampler is not None:
            self.tensorboard_metrics.update(sampler.advance())
        self.style_weight_curriculum.advance()
        self._clear_metrics()
        return result

    def save(self):
        saved=super().save()
        if hasattr(self.actor, "architecture"):
            saved["actor_architecture"] = deepcopy(self.actor.architecture)
        saved['goal_amp_v1']=dict(settings=deepcopy(self.amp_cfg),reference_sha256=self.reference.sha256,
            goal_settings=deepcopy(self._getup_env.cfg.goal_mode_cfg),
            tracking_settings=deepcopy(self._getup_env.cfg.goal_tracking_cfg),
            discriminator=self.discriminator.state_dict(),optimizer=self.discriminator.optimizer.state_dict())
        saved["goal_amp_v1"]["specialist_cfg"] = deepcopy(getattr(self._getup_env.cfg, "specialist_cfg", None))
        saved["goal_amp_v1"]["reward_fusion_version"] = "independent_weights_v1"
        saved["goal_amp_v1"]["observation_normalization_version"] = "physical_only_goal_raw_v1"
        saved["goal_amp_v1"]["weight_curriculum"] = self.style_weight_curriculum.state_dict()
        saved['assist_curriculum']=self._getup_env._getup_assist.state_dict()
        sampler = getattr(self._getup_env, "_recovery_sampler", None)
        if sampler is not None:
            saved["recovery_sampling"] = sampler.state_dict()
        push_course = getattr(self._getup_env, '_push_curriculum', None)
        if push_course is not None:
            saved["push_curriculum"] = push_course.state_dict()
        course = getattr(self._getup_env, "_walk_rsi", None)
        if course is not None:
            saved["walk_rsi"] = course.state_dict()
        return saved

    def load(self,loaded_dict,load_cfg=None,strict=True):
        if loaded_dict.get("actor_architecture") != getattr(self.actor, "architecture", None):
            raise ValueError("Actor 架构或门控配置不匹配，无法续训")
        state=loaded_dict.get('goal_amp_v1')
        if state is None:raise ValueError('Old AMP checkpoints cannot be resumed as goal AMP; start a fresh run')
        if state.get("observation_normalization_version") != "physical_only_goal_raw_v1":
            raise ValueError("Checkpoint used legacy goal normalization; start a fresh run with GoalMLPModel")
        if (_checkpoint_settings(state['settings'])!=self.amp_cfg or state['reference_sha256']!=self.reference.sha256
            or state['goal_settings']!=self._getup_env.cfg.goal_mode_cfg
            or state['tracking_settings']!=self._getup_env.cfg.goal_tracking_cfg):raise ValueError('Goal AMP settings/reference mismatch')
        if state.get("reward_fusion_version") != "independent_weights_v1":
            raise ValueError("Checkpoint reward fusion predates independent task/style weights")
        curriculum_state = state.get("weight_curriculum")
        if self.style_weight_curriculum.enabled and curriculum_state is None:
            raise ValueError("Checkpoint is missing the style-weight curriculum")
        restore=load_cfg is None or load_cfg.get('optimizer',False)
        if restore and state.get('specialist_cfg') != getattr(self._getup_env.cfg, 'specialist_cfg', None):
            raise ValueError('Specialist training horizons changed since checkpoint')
        push_course = getattr(self._getup_env, '_push_curriculum', None)
        push_state = loaded_dict.get('push_curriculum')
        if restore and push_course is not None and push_state is not None:
            push_course.validate_state_dict(push_state)
        controller=self._getup_env._getup_assist
        if controller.curriculum_enabled and 'assist_curriculum' not in loaded_dict:raise ValueError('Missing assist curriculum')
        course = getattr(self._getup_env, "_walk_rsi", None)
        if restore and course is not None:
            if "walk_rsi" not in loaded_dict:
                raise ValueError("Missing Walk RSI curriculum; start a new run")
            course.load_state_dict(loaded_dict["walk_rsi"])
        sampler = getattr(self._getup_env, "_recovery_sampler", None)
        if restore and sampler is not None and "recovery_sampling" in loaded_dict:
            sampler.load_state_dict(loaded_dict["recovery_sampling"])
        iteration=super().load(loaded_dict,load_cfg,strict)
        self.discriminator.load_state_dict(state['discriminator'],strict=True)
        if restore:
            self.discriminator.optimizer.load_state_dict(state['optimizer'])
            self.learning_rate=float(self.optimizer.param_groups[0]['lr'])
        if controller.curriculum_enabled:controller.load_state_dict(loaded_dict['assist_curriculum'])
        if self.style_weight_curriculum.enabled:
            self.style_weight_curriculum.load_state_dict(curriculum_state)
        for buffer in self.buffers:buffer.clear()
        if self.history is not None:self.history.clear();self.mode_history.fill_(-1)
        if self.transitions is not None:
            self.transitions = TransitionStats(self.device)
        self.waiting=False;self.update_credit=0.;self._clear_metrics()
        # restore 在当前load函数中已经定义：
        # 是否恢复优化器状态，即是否按训练续训处理。
        if restore and push_course is not None:
            if push_state is not None:
                push_course.load_state_dict(push_state)
            else:
                print(
                    "[Push curriculum] 旧checkpoint没有推扰课程，"
                    "本次从未开启状态开始收集指标。",
                    flush=True,
                )
        return iteration
