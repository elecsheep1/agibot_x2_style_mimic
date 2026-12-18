"""按事件统计保护性接触和再次起身，跨 PPO rollout 持续跟踪。"""
import torch


class ProtectionMetrics:
    def __init__(self, env):
        self.hand = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.pending = torch.zeros_like(self.hand)
        self.strong_fall = torch.zeros_like(self.hand)
        self.age = torch.zeros_like(self.hand, dtype=torch.float)
        self.hold = float(env.cfg.terminations.progress.params["hold_time"])
        self.rows = []
        self.peaks = []

    def reset(self, ids):
        for buf in (self.hand, self.pending, self.strong_fall, self.age):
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

        # 每次落地开一个新事件；上次未站稳又跌倒，前次按失败结算。
        self.age += self.pending * env.step_dt
        success = self.pending & (snapshot["hold_seconds"] + 1e-6 >= self.hold)
        finished = self.pending & (success | done | landed)
        strong_done = finished & self.strong_fall
        strong_ok = success & self.strong_fall
        duration = self.age.masked_fill(~success, 0.).sum()
        self.pending &= ~finished
        self.pending |= landed & ~done
        self.strong_fall &= ~finished
        if strong is not None:
            self.strong_fall |= strong & landed & ~done
        self.age.masked_fill_(finished | landed | done, 0.)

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
            stalled.sum(), landed.sum(), finished.sum(), success.sum(), duration,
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
        self.rows.clear()
        self.peaks.clear()
        return out
