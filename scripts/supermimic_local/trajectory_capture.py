"""验收期间保存真实轨迹、同动作开环预测与策略自由想象，不修改正式环境。"""
import json
from pathlib import Path
import torch
from x2_style_mimic.algorithms.supermimic_tracking.world_model import WorldModel
from x2_style_mimic.algorithms.supermimic_tracking.nets import Policy
from x2_style_mimic.algorithms.supermimic_tracking.replay_buffer import StartBatch
from x2_style_mimic.algorithms.supermimic_tracking.rollout import imagine


class TrajectoryCapture:
    def __init__(self, env, cfg, checkpoint, output, horizon=32, overlay=False, overlay_env=-1, render_every=1):
        if horizon <= 0:
            raise ValueError('想象步数必须为正数')
        if render_every <= 0:
            raise ValueError('画面刷新间隔必须为正数')
        self.render_every = render_every
        self.env, self.cfg = env, cfg
        self.output, self.horizon = Path(output), horizon
        self.command = env.command_manager.get_term('motion')
        self.world = WorldModel(cfg.world_model, self.command.heads, env.device)
        self.world.load_state_dict(checkpoint['world'], strict=True)
        self.world.eval()
        self.policy = Policy(cfg.policy).to(env.device)
        self.policy.load_state_dict(checkpoint['policy'], strict=True)
        self.policy.eval()
        self.original_step, self.original_reset = env.step, env.reset
        self.records = []
        self.current = None
        self.overlays = []
        self.overlay_rollout = None
        if overlay:
            from prediction_overlay import PredictionOverlay
            if overlay_env < -1 or overlay_env >= env.num_envs:
                raise ValueError('预测显示环境编号须为 -1 或有效环境编号')
            ids = range(env.num_envs) if overlay_env == -1 else [overlay_env]
            self.overlays = [PredictionOverlay(env, index) for index in ids]

    def reset(self, *args, **kwargs):
        result = self.original_reset(*args, **kwargs)
        self.current = {'motion_ids': self.command.fixed_reset_frames.detach().cpu().clone(),
                        'transitions': [], 'imaginations': []}
        self.records.append(self.current)
        self.overlay_rollout = None
        self.alive = torch.ones(self.env.num_envs, dtype=torch.bool, device=self.env.device)
        return result

    @torch.no_grad()
    def step(self, action):
        result = self.original_step(action)
        tr = result[4]['tracking_transition']
        valid = self.alive.clone()
        self.current['transitions'].append({
            key: tr[key].detach().cpu().clone()
            for key in ('state', 'next_state', 'executed', 'frame', 'context', 'terminated', 'truncated')})
        self.current['transitions'][-1]['valid'] = valid.cpu()
        self.alive &= ~(tr['terminated'] | tr['truncated'])
        ts = self.current['transitions']
        h = self.cfg.policy.history
        # 使用真实完整历史，不用虚构历史；每 H 步生成一次自由想象。
        if len(ts) >= h and (len(ts)-h) % self.horizon == 0:
            history = ts[-h:]
            states = torch.stack([t['state'] for t in history]).to(self.env.device)
            # 当前状态观测中的 previous action，来自前一条真实执行前的干净动作。
            start_index = len(ts)-h
            previous = []
            for index in range(start_index, len(ts)):
                previous.append(self.clean_actions[index-1] if index else torch.zeros_like(action))
            batch = StartBatch(state=states[-1], xi=tr['context'], frame=tr['frame'],
                               prev_action=previous[-1], hist_states=states,
                               hist_actions=torch.stack(previous))
            ro = imagine(self.world, self.policy, self.command.library, batch,
                         self.horizon, self.cfg.policy_trainer.future_frames,
                         obs_noise=False, anchor_obs=self.cfg.policy_trainer.anchor_obs)
            self.overlay_rollout = (len(ts)-1, ro.states)
            self.current['imaginations'].append(dict(
                start_step=len(ts)-1, valid=valid.cpu(),
                **{k: getattr(ro, k).cpu() for k in
                   ('states', 'actions', 'rewards', 'dhat', 'survival', 'frames')}))
        if self.overlays and self.overlay_rollout is not None and len(ts) % self.render_every == 0:
            start, states = self.overlay_rollout
            index = len(ts)-start
            for overlay in self.overlays:
                overlay.show(states[min(index, self.horizon)], bool(self.alive[overlay.env_id]))
            self.env.sim.render()
        self.clean_actions.append(action.detach().clone())
        return result

    def __enter__(self):
        self.clean_actions = []
        def reset(*args, **kwargs):
            self.clean_actions = []
            return self.reset(*args, **kwargs)
        self.env.step, self.env.reset = self.step, reset
        return self

    def __exit__(self, *exc):
        self.env.step, self.env.reset = self.original_step, self.original_reset
        if exc[0] is not None:
            return False
        summaries = []
        with torch.no_grad():
            for record in self.records:
                ts = record['transitions']
                comparisons = []
                for start in range(0, len(ts), self.horizon):
                    segment = ts[start:start+self.horizon]
                    predicted = segment[0]['state'].to(self.env.device)
                    predictions = [predicted.cpu()]
                    valid = segment[0]['valid'].clone()
                    for t in segment:
                        valid &= t['valid']
                        predicted = self.world.step(predicted, t['executed'].to(self.env.device),
                                                    t['context'].to(self.env.device))
                        predictions.append(predicted.cpu())
                        error = (predicted.cpu()[:, :3]-t['next_state'][:, :3]).norm(dim=-1)
                        summaries.append({'start_step': start, 'horizon': len(predictions)-1,
                                          'valid_count': int(valid.sum()),
                                          'root_position_error_m': float(error[valid].mean()) if valid.any() else None})
                    comparisons.append({'start_step': start, 'predicted_states': torch.stack(predictions)})
                record['same_executed_action_predictions'] = comparisons
        self.output.mkdir(parents=True, exist_ok=True)
        torch.save({'schema': 'local_trajectory_comparison_v1', 'dt': self.env.step_dt,
                    'description': '自由想象与真实闭环动作不同；同执行动作预测用于隔离动力学误差；valid 排除首回合结束后的重置。',
                    'records': self.records}, self.output/'trajectories.pt')
        (self.output/'prediction_errors.json').write_text(json.dumps(summaries, ensure_ascii=False, indent=2))
        print(f'[轨迹对照] 已保存 {self.output}/trajectories.pt', flush=True)
