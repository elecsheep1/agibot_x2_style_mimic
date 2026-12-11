"""PPO with one goal-conditioned AMP discriminator and three negative replay pools."""
from copy import deepcopy
import math
import torch
from rsl_rl.algorithms import PPO
from .conditional_discrimination import GoalAMPDiscriminator
from .style_rewards import style_reward_from_score
from .weight_curriculum import AMPWeightCurriculum
from .reference_pool import PhaseReference
from .history import AMPHistory
from .replay_buffer import AMPWindowReplayBuffer

class GoalAMPWindowPPO(PPO):
    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        c=cfg['algorithm']['amp_cfg']
        if abs(env.unwrapped.step_dt-c['step_dt'])>1e-8:raise ValueError('AMP dt mismatch')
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
        for name in (
            "task_reward_weights",
            "style_reward_mode_scales",
        ):
            values = self.amp_cfg[name]
            if len(values) != 3:
                raise ValueError(f"{name} 必须包含 Recovery、Standing、BalanceRecovery 三个值")
            if not all(
                math.isfinite(float(x)) and float(x) >= 0.0
                for x in values
            ):
                raise ValueError(f"{name} 必须是非负有限数")
        # Validate the selected mapping through the shared interface, not a local allow-list.
        style_reward_from_score(
            torch.zeros(1, device=self.device), mapping=c["style_reward_mapping"]
        )
        self.reference=PhaseReference(c,self.device)
        initial=torch.cat([self.reference.sample(i,2048) for i in (0,1,2)],0).flatten(0,1)
        self.discriminator=GoalAMPDiscriminator(reference_states=initial,num_steps=c['num_steps'],
            learning_rate=c['learning_rate'],gradient_penalty=c['gradient_penalty'],
            trunk_weight_decay=c['trunk_weight_decay'],head_weight_decay=c['head_weight_decay'],
            normalization_clip=c['normalization_clip'])
        self.buffers=[AMPWindowReplayBuffer(capacity=c['buffer_capacity_per_mode'],state_dim=initial.shape[-1],
                    num_steps=c['num_steps'],device=self.device) for _ in (0,1,2)]
        self.history=None;self.mode_history=None;self.waiting=False;self.update_credit=0.
        self._clear_metrics()
        print('[Goal AMP reference pools]',self.reference.report)

    def _clear_metrics(self):
        self.metrics={};self.metric_count=0;self.new_windows=[0,0,0];self.opportunities=0

    def act(self,obs):
        if self.waiting:raise RuntimeError('act called twice')
        current=obs['amp'].to(self.device)
        # Goal group: one-hot(3), enter timer, exit timer. Keep separate from history.
        mode=obs['goal'][:,:3].argmax(-1).long().to(self.device)
        if self.history is None:
            with torch.inference_mode(False):
                self.history=AMPHistory(len(current),current.shape[-1],self.amp_cfg['num_steps'],self.device)
                self.mode_history=torch.full((len(current),self.amp_cfg['num_steps']),-1,dtype=torch.long,device=self.device)
        fresh=self.history.counts==0
        self.history.begin(current)
        self.mode_history[fresh]=-1;self.mode_history[fresh,-1]=mode[fresh]
        self.action_mode=mode.clone();action=super().act(obs);self.waiting=True
        return action

    def process_env_step(self,obs,rewards,dones,extras):
        if not self.waiting:raise RuntimeError('process_env_step without act')
        done=dones.to(self.device).bool()
        if not torch.equal(done,extras['amp_terminal_mask'].to(self.device).bool()):raise RuntimeError('Terminal capture mismatch')
        if self.style_weight_curriculum.enabled:
            progress = extras["getup_progress"]
            birth_types = progress["birth_types"].to(self.device).long()
            zero_assist = progress["zero_assist_episode"].to(self.device).bool()
            eligible = done & zero_assist & (birth_types != 2) & (birth_types != 5)
            if bool(eligible.any()):
                success = progress["succeeded"].to(self.device).bool()
                stable = progress["stable_at_end"].to(self.device).bool()
                self.style_weight_curriculum.observe(
                    success[eligible].detach().cpu().tolist(),
                    stable[eligible].detach().cpu().tolist(),
                )
        # next_mode is the transition snapshot BEFORE autoreset, not obs['goal'].
        following_mode=extras['goal_next_mode'].to(self.device).long()
        windows,valid=self.history.advance(extras['amp_next_state'].to(self.device),done)
        self.mode_history[:,:-1]=self.mode_history[:,1:].clone();self.mode_history[:,-1]=following_mode
        valid &= (self.mode_history==following_mode[:,None]).all(-1)
        modes=following_mode.clone()
        raw=torch.zeros(len(done),device=self.device)
        if bool(valid.any()):
            with torch.no_grad():
                scores=self.discriminator(windows[valid],modes[valid])
                raw[valid] = style_reward_from_score(
                    scores, mapping=self.amp_cfg["style_reward_mapping"]
                ).to(raw.dtype)
        for mode in (0,1,2):
            selected=valid&(modes==mode);self.buffers[mode].add(windows,selected)
            self.new_windows[mode]+=int(selected.sum())
        self.opportunities+=len(done)
        self.mode_history[done]=-1
        task=extras['goal_task_reward'].to(rewards.device)
        if task.shape!=rewards.shape:raise ValueError('Task snapshot shape mismatch')
        # RewardManager already integrated task and penalties by dt.
        # Remove only the three weight=1 task terms, keep physical regularizers untouched.
        regularization=rewards-task
        c = self.amp_cfg
        action_mode = self.action_mode.to(rewards.device)
        task_weights = rewards.new_tensor(c["task_reward_weights"])[action_mode]
        style_scales = rewards.new_tensor(c["style_reward_mode_scales"])[action_mode]
        # Task is already time-integrated by RewardManager; style is not.
        # Independent weights: raising style never reduces task or regularizers.
        task_part = task_weights * task
        style_part = (
            float(self.style_weight_curriculum.weight)
            * style_scales * raw.to(rewards.device) * float(c["step_dt"])
        )
        mixed=task_part+style_part+regularization
        if not torch.isfinite(mixed).all():raise ValueError('Nonfinite mixed reward')
        for key,value in dict(task=task,task_scaled=task_part,style_raw=raw,style_scaled=style_part,regularization=regularization,valid_window=valid.float()).items():
            self.metrics[key]=self.metrics.get(key,0.)+value.float().mean().item()
        # Rollout means of transition snapshots, including pre-reset terminal modes.
        for key, value in {
            "recovery_fraction": (following_mode == 0).float(),
            "standing_fraction": (following_mode == 1).float(),
            "balance_recovery_fraction": (following_mode == 2).float(),
            "switch_fraction_per_step": (following_mode != action_mode).float(),
        }.items():
            self.metrics[key] = self.metrics.get(key, 0.) + value.mean().item()
        self.metric_count+=1
        super().process_env_step(obs,mixed,dones,extras);self.waiting=False

    def update(self):
        if self.waiting:raise RuntimeError('Unfinished transition')
        result=super().update();c=self.amp_cfg;totals={};completed=0
        # Sample equal modes, and matching positive/negative mode counts.
        available=[i for i in (0,1,2) if self.buffers[i].size and self.new_windows[i]>0]
        target_updates=int(c['updates_per_iteration'])*sum(self.new_windows)/max(self.opportunities,1)
        updates=0
        if available:
            budget=self.update_credit+target_updates
            updates=min(int(c['updates_per_iteration']),int(budget+1e-9))
            self.update_credit=max(0.,budget-updates)
            for _ in range(updates):
                per_mode=max(1,int(c['batch_size'])//len(available))
                positive=torch.cat([self.reference.sample(i,per_mode) for i in available])
                negative=torch.cat([self.buffers[i].sample(per_mode) for i in available])
                modes=torch.cat([torch.full((per_mode,),i,dtype=torch.long,device=self.device) for i in available])
                values=self.discriminator.update(positive,negative,modes)
                for k,v in values.items():totals[k]=totals.get(k,0.)+v
                completed+=1
        for k,v in totals.items():result['amp/'+k]=v/completed
        for k,v in self.metrics.items():
            if k not in ('task', 'recovery_fraction', 'standing_fraction', 'balance_recovery_fraction', 'switch_fraction_per_step'):
                result['amp/'+k]=v/max(self.metric_count,1)
        for mode,name in enumerate(('recovery','standing','balance_recovery')):
            result[f'amp/{name}/buffer_size']=self.buffers[mode].size
        result['amp/discriminator_updates']=completed
        result["amp/style_weight"] = float(self.style_weight_curriculum.weight)
        success_rate, stable_rate = self.style_weight_curriculum.rates()
        result["amp/curriculum_success_rate"] = success_rate
        result["amp/curriculum_stable_at_end_rate"] = stable_rate
        result["amp/curriculum_episode_count"] = float(len(self.style_weight_curriculum.records))
        # Rollout rewards/logs above use the old weight; apply any change next rollout.
        self.tensorboard_metrics = {
            k: self.metrics[k] / max(self.metric_count, 1)
            for k in ("recovery_fraction", "standing_fraction", "balance_recovery_fraction", "switch_fraction_per_step")
            if k in self.metrics
        }
        self.style_weight_curriculum.advance()
        self._clear_metrics()
        return result

    def save(self):
        saved=super().save()
        saved['goal_amp_v1']=dict(settings=deepcopy(self.amp_cfg),reference_sha256=self.reference.sha256,
            goal_settings=deepcopy(self._getup_env.cfg.goal_mode_cfg),
            tracking_settings=deepcopy(self._getup_env.cfg.goal_tracking_cfg),
            discriminator=self.discriminator.state_dict(),optimizer=self.discriminator.optimizer.state_dict())
        saved["goal_amp_v1"]["reward_fusion_version"] = "independent_weights_v1"
        saved["goal_amp_v1"]["observation_normalization_version"] = "physical_only_goal_raw_v1"
        saved["goal_amp_v1"]["weight_curriculum"] = self.style_weight_curriculum.state_dict()
        saved['assist_curriculum']=self._getup_env._getup_assist.state_dict()
        push_course = getattr(self._getup_env, '_push_curriculum', None)
        if push_course is not None:
            saved["push_curriculum"] = push_course.state_dict()
        return saved

    def load(self,loaded_dict,load_cfg=None,strict=True):
        state=loaded_dict.get('goal_amp_v1')
        if state is None:raise ValueError('Old AMP checkpoints cannot be resumed as goal AMP; start a fresh run')
        if state.get("observation_normalization_version") != "physical_only_goal_raw_v1":
            raise ValueError("Checkpoint used legacy goal normalization; start a fresh run with GoalMLPModel")
        if (state['settings']!=self.amp_cfg or state['reference_sha256']!=self.reference.sha256
            or state['goal_settings']!=self._getup_env.cfg.goal_mode_cfg
            or state['tracking_settings']!=self._getup_env.cfg.goal_tracking_cfg):raise ValueError('Goal AMP settings/reference mismatch')
        if state.get("reward_fusion_version") != "independent_weights_v1":
            raise ValueError("Checkpoint reward fusion predates independent task/style weights")
        curriculum_state = state.get("weight_curriculum")
        if self.style_weight_curriculum.enabled and curriculum_state is None:
            raise ValueError("Checkpoint is missing the style-weight curriculum")
        restore=load_cfg is None or load_cfg.get('optimizer',False)
        push_course = getattr(self._getup_env, '_push_curriculum', None)
        push_state = loaded_dict.get('push_curriculum')
        if restore and push_course is not None and push_state is not None:
            push_course.validate_state_dict(push_state)
        controller=self._getup_env._getup_assist
        if controller.curriculum_enabled and 'assist_curriculum' not in loaded_dict:raise ValueError('Missing assist curriculum')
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
