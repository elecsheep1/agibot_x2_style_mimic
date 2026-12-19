"""按事件统计保护性接触和再次起身，跨 PPO rollout 持续跟踪。"""
import torch


class ProtectionMetrics:
    def __init__(self, env):
        self.hand = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.pending = torch.zeros_like(self.hand)
        self.strong_fall = torch.zeros_like(self.hand)
        self.age = torch.zeros_like(self.hand, dtype=torch.float)
        self.hold = float(env.cfg.terminations.progress.params["hold_time"])
        # 统计窗口跨 rollout；手动重置和自动重置分别清理。
        self.entered = torch.zeros_like(self.hand)
        self.first_ok = torch.zeros_like(self.hand)
        self.loco_steps = torch.zeros_like(self.hand, dtype=torch.long)
        self.return_left = torch.zeros_like(self.loco_steps)
        self.walking = torch.zeros_like(self.hand)
        self.stable = torch.zeros_like(self.hand)
        self.return_steps = round(1.0 / env.step_dt)
        self.events = []
        self.rows = []
        self.peaks = []

    def reset(self, ids):
        for buf in (self.hand, self.pending, self.strong_fall, self.age, self.entered,
                    self.first_ok, self.loco_steps, self.return_left, self.walking, self.stable):
            buf[ids] = 0

    @torch.no_grad()
    def record(self, env, state, done, snapshot, strong):
        # 仅使用自动重置之前保存的动作阶段、转移结果和接触峰值。
        active = state.reward_mode == 2
        entry = ~active & (state.next_mode == 2)
        landed = active & (state.next_mode == 0)
        returned = active & (state.next_mode == 1)
        ended = active & (returned | landed | done)
        stalled = active & env.termination_manager.get_term("no_height_progress")
        force = env._impact_peaks
        self.hand |= active & (force[:, 5] > 10.)
        touched = ended & self.hand
        self.hand &= ~(ended | entry | done)

        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.goal_mode import (
            FULL_FALL, LOW_HANDOFF, PELVIS_HANDOFF, BALANCE_TIMEOUT,
        )
        slots = getattr(env, "_specialists", None)
        ordinary = ~slots.active if slots is not None else torch.ones_like(done)
        reached = snapshot["hold_seconds"] + 1e-6 >= self.hold

        # 分母只含发生过 Recovery -> Locomotion 的普通起身任务。
        # 直立 RSI 出生不算一次切换。跨多次回退只在成功或回合结束时结算。
        attempting = ordinary & (~self.first_ok | self.pending)
        self.entered |= attempting & (state.reward_mode == 0) & (state.next_mode == 1)
        self.loco_steps += (attempting & (state.reward_mode == 1)).long()
        fallback = attempting & (state.reward_mode == 1) & (state.next_mode == 0)
        settled = self.entered & (reached | done)
        loco_time = (self.loco_steps * settled).sum() * env.step_dt
        self.entered &= ~(done | reached)
        self.loco_steps.masked_fill_(done | reached, 0)
        self.first_ok |= ordinary & reached
        self.first_ok &= ~done

        # 同一次重新起身中反复进入 Balance 不重复计数，专项终止不算重新起身。
        self.age += self.pending * env.step_dt
        success = self.pending & reached
        finished = self.pending & (success | done)
        strong_done = finished & self.strong_fall
        strong_ok = success & self.strong_fall
        duration = self.age.masked_fill(~success, 0.).sum()
        start = landed & ordinary & ~self.pending & ~done
        self.pending &= ~finished
        self.pending |= start
        self.strong_fall &= ~finished
        if strong is not None:
            self.strong_fall |= strong & start
        self.age.masked_fill_(finished | start | done, 0.)

        # 从返回后的首个动作开始检查 1 秒。行走用每步实际启停指令，禁止零指令冒充恢复。
        checking = self.return_left > 0
        relapse = checking & (state.next_mode != 1)
        walking_ok = torch.zeros_like(done)
        if hasattr(env, "_walk_sample"):
            sample = env._walk_sample
            walking_ok = (
                state.return_upright & (state.reward_command[:, :2].norm(dim=1) > 0.)
                & (sample[:, 3] <= env.cfg.goal_mode_cfg["walk_tracking_tolerance"])
                & (sample[:, 4] <= .5)
            )
        self.stable &= torch.where(self.walking, walking_ok, snapshot["hold_seconds"] > 0)
        evaluated = relapse | (self.return_left == 1)
        stable_return = evaluated & ~relapse & self.stable
        censored = done & (returned | (checking & ~evaluated))
        self.return_left.sub_(1).clamp_min_(0)
        self.return_left.masked_fill_(relapse | done, 0)
        self.return_left.masked_fill_(returned & ~done, self.return_steps)
        self.walking.copy_(torch.where(returned, state.return_walk, self.walking))
        self.stable |= returned & ~done

        reason = state.balance_exit
        self.events.append(torch.stack((
            (landed & (reason == FULL_FALL)).sum(), (landed & (reason == LOW_HANDOFF)).sum(),
            (landed & (reason == PELVIS_HANDOFF)).sum(), (landed & (reason == BALANCE_TIMEOUT)).sum(),
            evaluated.sum(), stable_return.sum(), relapse.sum(), censored.sum(),
            settled.sum(), (settled & reached).sum(), loco_time, fallback.sum(),
        )))

        term = env.action_manager.get_term("joint_pos")
        history = term.torque_history
        torque = history.amax(0).masked_fill(~active[:, None], 0.)
        saturation = (history >= 1.).float().mean((0, 2))
        peak = force.masked_fill(~active[:, None], 0.).amax(0)
        self.peaks.append(torch.stack((
            peak[0], peak[1], peak[2], peak[3:5].amax(), peak[5],
            torque.amax(), torque[:, term.torque_groups["wrist"]].amax(),
        )))
        cfg = env.cfg.rewards
        torque_cost = getattr(env, "_torque_cost", None)
        torque_sum = (active * torque_cost).sum() if torque_cost is not None else peak.new_zeros(())
        self.rows.append(torch.stack((
            active.sum(), entry.sum(), ended.sum(), touched.sum(), (returned & touched).sum(),
            stalled.sum(), start.sum(), finished.sum(), success.sum(), duration,
            strong_done.sum(), strong_ok.sum(), (active * saturation).sum(),
            env._impact_cost.sum() * cfg.balance_impact.weight * env.step_dt,
            torque_sum * cfg.joint_torque_limits.weight * env.step_dt,
        )))

    def flush(self):
        """一次性传回 CPU。无有效分母时不写成功率。"""
        if not self.rows:
            return {}
        (steps, entries, ended, hand, recovered, stalled, falls, finished, ok, duration,
         strong, strong_ok, saturation, impact, torque) = torch.stack(self.rows).sum(0).tolist()
        out = {"Balance/entry_count": entries, "Balance/completed": ended,
               "Recovery/secondary_count": falls, "Recovery/secondary_completed": finished}
        if steps:
            names = ("Impact/head_peak_force", "Impact/torso_peak_force", "Impact/pelvis_peak_force",
                     "Impact/knee_peak_force", "Impact/wrist_peak_force", "Torque/balance_peak_ratio",
                     "Torque/balance_wrist_peak_ratio")
            out.update(zip(names, torch.stack(self.peaks).amax(0).tolist()))
            out["Torque/balance_saturation_rate"] = saturation / steps
            out["Torque/balance_torque_penalty"] = torque / steps
            out["Impact/impact_penalty"] = impact / steps
        if ended:
            out["Balance/hand_support_rate"] = hand / ended
            out["Balance/stagnation_rate"] = stalled / ended
        if hand:
            out["Balance/hand_support_recovery_rate"] = recovered / hand
        if finished:
            out["Recovery/secondary_success_rate"] = ok / finished
        if ok:
            out["Recovery/secondary_time"] = duration / ok
        if strong:
            out["Push/strong_secondary_success_rate"] = strong_ok / strong
        (full, low, pelvis, timeout, evaluated, stable, relapse, censored, settled, got_up,
         loco_time, fallback) = torch.stack(self.events).sum(0).tolist()
        out["Balance/evaluated_returns"] = evaluated
        out["Balance/censored_returns"] = censored
        if ended:
            out["Balance/full_fall_rate"] = full / ended
            out["Balance/low_handoff_rate"] = low / ended
            out["Balance/pelvis_handoff_rate"] = pelvis / ended
            out["Balance/timeout_rate"] = timeout / ended
        if evaluated:
            out["Balance/stable_return_rate"] = stable / evaluated
            out["Balance/relapse_rate"] = relapse / evaluated
        out["Recovery/entry_completed"] = settled
        out["Recovery/pre_success_fallback_count"] = fallback
        out["Recovery/regetup_count"] = falls
        out["Recovery/regetup_completed"] = finished
        if finished:
            out["Recovery/regetup_success_rate"] = ok / finished
        if settled:
            out["Recovery/entry_to_success_rate"] = got_up / settled
            out["Recovery/pre_success_loco_duration"] = loco_time / settled
        self.events.clear()
        self.rows.clear()
        self.peaks.clear()
        return out
