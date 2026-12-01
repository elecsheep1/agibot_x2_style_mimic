"""PPO with one goal-conditioned AMP discriminator and two negative replay pools."""
from copy import deepcopy
import torch
import torch.nn.functional as F
from rsl_rl.algorithms import PPO
from .conditional_discriminator import GoalAMPDiscriminator
from .phase_reference import PhaseReference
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
        self.amp_cfg=deepcopy(amp_cfg);c=self.amp_cfg
        self.reference=PhaseReference(c,self.device)
        initial=torch.cat([self.reference.sample(i,2048) for i in (0,1)],0).flatten(0,1)
        self.discriminator=GoalAMPDiscriminator(reference_states=initial,num_steps=c['num_steps'],
            learning_rate=c['learning_rate'],gradient_penalty=c['gradient_penalty'],
            trunk_weight_decay=c['trunk_weight_decay'],head_weight_decay=c['head_weight_decay'],
            normalization_clip=c['normalization_clip'])
        self.buffers=[AMPWindowReplayBuffer(capacity=c['buffer_capacity_per_mode'],state_dim=initial.shape[-1],
                      num_steps=c['num_steps'],device=self.device) for _ in (0,1)]
        self.history=None;self.mode_history=None;self.waiting=False;self.update_credit=0.
        self._clear_metrics()
        for alpha in c['style_mix']:
            if not 0<=alpha<=1:raise ValueError('style_mix must be within [0,1]')
        print('[Goal AMP reference pools]',self.reference.report)

    def _clear_metrics(self):
        self.metrics={};self.metric_count=0;self.new_windows=[0,0];self.opportunities=0

    def act(self,obs):
        if self.waiting:raise RuntimeError('act called twice')
        current=obs['amp'].to(self.device)
        # Goal group: one-hot(2), enter timer, exit timer. Keep separate from history.
        mode=obs['goal'][:,:2].argmax(-1).long().to(self.device)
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
                # Explicit bounded softplus calibration; not the old unbounded softplus.
                raw[valid]=(F.softplus(scores)/F.softplus(scores.new_tensor(1.))).clamp(0,1)
        for mode in (0,1):
            selected=valid&(modes==mode);self.buffers[mode].add(windows,selected)
            self.new_windows[mode]+=int(selected.sum())
        self.opportunities+=len(done)
        self.mode_history[done]=-1
        task=extras['goal_task_reward'].to(rewards.device)
        if task.shape!=rewards.shape:raise ValueError('Task snapshot shape mismatch')
        # RewardManager already integrated task and penalties by dt.
        # Remove only the two weight=1 task terms, keep physical regularizers untouched.
        regularization=rewards-task
        c=self.amp_cfg;alpha=rewards.new_tensor(c['style_mix'])[self.action_mode.to(rewards.device)]
        task_part=c['reward_scale']*(1-alpha)*task
        style_part=c['reward_scale']*alpha*raw.to(rewards.device)*c['step_dt']
        mixed=task_part+style_part+regularization
        if not torch.isfinite(mixed).all():raise ValueError('Nonfinite mixed reward')
        for key,value in dict(task=task,task_scaled=task_part,style_raw=raw,style_scaled=style_part,regularization=regularization,valid_window=valid.float()).items():
            self.metrics[key]=self.metrics.get(key,0.)+value.float().mean().item()
        self.metric_count+=1
        super().process_env_step(obs,mixed,dones,extras);self.waiting=False

    def update(self):
        if self.waiting:raise RuntimeError('Unfinished transition')
        result=super().update();c=self.amp_cfg;totals={};completed=0
        # Sample equal modes, and matching positive/negative mode counts.
        available=[i for i in (0,1) if self.buffers[i].size and self.new_windows[i]>0]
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
        for k,v in self.metrics.items():result['amp/'+k]=v/max(self.metric_count,1)
        for mode,name in enumerate(('recovery','standing')):
            result[f'amp/{name}/buffer_size']=self.buffers[mode].size
            result[f'amp/{name}/new_windows']=self.new_windows[mode]
        result['amp/discriminator_updates']=completed
        result['amp/discriminator_target_updates']=target_updates
        self._clear_metrics()
        return result

    def save(self):
        saved=super().save()
        saved['goal_amp_v1']=dict(settings=deepcopy(self.amp_cfg),reference_sha256=self.reference.sha256,
            goal_settings=deepcopy(self._getup_env.cfg.goal_mode_cfg),
            tracking_settings=deepcopy(self._getup_env.cfg.goal_tracking_cfg),
            discriminator=self.discriminator.state_dict(),optimizer=self.discriminator.optimizer.state_dict())
        saved['assist_curriculum']=self._getup_env._getup_assist.state_dict()
        return saved

    def load(self,loaded_dict,load_cfg=None,strict=True):
        state=loaded_dict.get('goal_amp_v1')
        if state is None:raise ValueError('Old AMP checkpoints cannot be resumed as goal AMP; start a fresh run')
        if (state['settings']!=self.amp_cfg or state['reference_sha256']!=self.reference.sha256
            or state['goal_settings']!=self._getup_env.cfg.goal_mode_cfg
            or state['tracking_settings']!=self._getup_env.cfg.goal_tracking_cfg):raise ValueError('Goal AMP settings/reference mismatch')
        restore=load_cfg is None or load_cfg.get('optimizer',False)
        controller=self._getup_env._getup_assist
        if controller.curriculum_enabled and 'assist_curriculum' not in loaded_dict:raise ValueError('Missing assist curriculum')
        iteration=super().load(loaded_dict,load_cfg,strict)
        self.discriminator.load_state_dict(state['discriminator'],strict=True)
        if restore:
            self.discriminator.optimizer.load_state_dict(state['optimizer'])
            self.learning_rate=float(self.optimizer.param_groups[0]['lr'])
        if controller.curriculum_enabled:controller.load_state_dict(loaded_dict['assist_curriculum'])
        for buffer in self.buffers:buffer.clear()
        if self.history is not None:self.history.clear();self.mode_history.fill_(-1)
        self.waiting=False;self.update_credit=0.;self._clear_metrics()
        return iteration
