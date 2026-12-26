"""First-frame, zero-assist diagnostic: action sampling x interval push, same checkpoint.
Only this diagnostic process changes configuration; production files are untouched.
"""
import argparse
import json
import sys
from pathlib import Path

import torch


def main():
    from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--envs-per-group', type=int, default=64)
    required = [x for x in parser._actions if x.required]
    for x in required:x.required = False
    try:add_launcher_args(parser)
    finally:
        for x in required:x.required = True
    args, rest = setup_preset_cli(parser);sys.argv = [sys.argv[0]] + rest
    import x2_style_mimic.tasks
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    from importlib.metadata import version
    cfg, agent = resolve_task_config('X2-V140-Prone-MultiMotion-v0', 'rsl_rl_cfg_entry_point')
    agent = handle_deprecated_rsl_rl_cfg(agent, version('rsl-rl-lib'))
    cfg.seed = 42;cfg.scene.num_envs = args.envs_per_group * 4
    if args.device:cfg.sim.device=args.device;agent.device=args.device
    cfg.assist_curriculum_enabled=False;cfg.assist_initial_stage=4;cfg.assist_zero_probability=1.
    cfg.events.reset_from_reference.params.update(transition_frame_ranges=None,start_phase=0.,end_phase=0.,
        birth_probabilities=(1.,0.,0.,0.,0.),perturb_state_bank=None,recovery_state_bank=None)
    # Balanced first-frame motion identities in each group. Mapping remains name based.
    from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.motion_dataset import MotionDataset
    MotionDataset._sample_motion_ids=lambda self,count:torch.arange(count,device=self.device)%len(self.clips)
    push_events=[]
    original_push=cfg.events.standing_perturbation.func
    def diagnostic_push(env, env_ids, probability=.35, min_delta_v=.15, max_delta_v=.35, ground_sensor_cfgs=()):
        ids=torch.arange(env.num_envs,device=env.device) if env_ids is None else env_ids
        ids=ids[((ids//args.envs_per_group)%2)==1]
        if not len(ids):return
        robot=env.scene['robot'];before=robot.data.root_link_vel_w.torch.clone()
        original_push(env,ids,probability=probability,min_delta_v=min_delta_v,max_delta_v=max_delta_v,ground_sensor_cfgs=ground_sensor_cfgs)
        change=(robot.data.root_link_vel_w.torch-before).norm(dim=-1)
        for e in (change>1e-5).nonzero().flatten().tolist():
            push_events.append(dict(env=e,time=float(env.episode_length_buf[e]*env.step_dt),delta=float(change[e])))
    cfg.events.standing_perturbation.func=diagnostic_push
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    agent.algorithm.amp_cfg=checkpoint['goal_amp_v1']['settings']
    report=dict(complete=False,checkpoint=str(args.checkpoint),push_settings=cfg.events.standing_perturbation.params)
    with launch_simulation(cfg,args):
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.x2_v140_getup_env import X2V140MultiMotionGetUpEnv
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rsl_rl/multimotion'))
        from diagnostics import standing_conditions
        env=X2V140MultiMotionGetUpEnv(cfg=cfg);wrapped=RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
        try:
            runner=OnPolicyRunner(wrapped,agent.to_dict(),log_dir=None,device=agent.device)
            runner.load(str(args.checkpoint.resolve()),load_cfg=dict(actor=True,critic=True,optimizer=False,iteration=False,rnd=False,amp=False,assist_curriculum=False))
            actor=runner.alg.actor;actor.eval();obs=wrapped.get_observations()
            group=torch.arange(env.num_envs,device=env.device)//args.envs_per_group
            active=torch.ones(env.num_envs,dtype=torch.bool,device=env.device)
            motion=env._getup_reference_motion_ids.clone();latest={};finished=[];trace=[]
            previous_hold=torch.zeros(env.num_envs,device=env.device)
            interruptions=torch.zeros((env.num_envs,7),device=env.device)
            tail_failures=torch.zeros_like(interruptions);post_success_failures=torch.zeros_like(interruptions)
            condition_keys=[]
            compute=env.termination_manager.compute
            params=env.termination_manager.get_term_cfg('progress').params
            def observed_compute():
                result=compute();conditions=standing_conditions(env,params)
                nonlocal condition_keys
                condition_keys=list(conditions);passed=torch.stack(list(conditions.values()),-1)
                snap=env._getup_progress_snapshot
                invalid=~passed
                interruptions.add_(invalid*((previous_hold>0)&active)[:,None])
                elapsed=env.episode_length_buf*env.step_dt
                tail_failures.add_(invalid*(active&(elapsed>=17.))[:,None])
                post_success_failures.add_(invalid*(active&snap['succeeded'])[:,None])
                previous_hold.copy_(snap['hold_seconds'])
                robot=env.scene['robot'];velocity=robot.data.root_link_vel_w.torch
                latest.update(snapshot={k:v.clone() for k,v in snap.items()},passed=passed.clone(),
                    height=(robot.data.root_pos_w.torch[:,2]-env.scene.env_origins[:,2]).clone(),
                    root_tilt=(-robot.data.projected_gravity_b.torch[:,2]).clamp(-1,1).acos().clone(),
                    speed=velocity[:,:3].norm(dim=-1).clone(),spin=velocity[:,3:].norm(dim=-1).clone(),
                    mode=env._goal_state.mode.clone(),elapsed=elapsed.clone())
                return result
            env.termination_manager.compute=observed_compute
            for step in range(1100):
                mean=actor(obs);sample=actor(obs,stochastic_output=True)
                action=torch.where((group>=2)[:,None],sample,mean)
                prior=active.clone();obs,_,done,extras=wrapped.step(action)
                if step%5==0:
                    for e in prior.nonzero().flatten().tolist():
                        trace.append(dict(env=e,t=round(float(latest['elapsed'][e]),3),mode=int(latest['mode'][e]),
                            hold=float(latest['snapshot']['hold_seconds'][e]),height=float(latest['height'][e]),
                            tilt=float(latest['root_tilt'][e]),speed=float(latest['speed'][e]),spin=float(latest['spin'][e]),
                            failed=[k for i,k in enumerate(condition_keys) if not latest['passed'][e,i]]))
                ended=done.bool()&prior
                for e in ended.nonzero().flatten().tolist():
                    snap=latest['snapshot'];finished.append(dict(env=e,group=int(group[e]),motion=int(motion[e]),
                        duration=float(latest['elapsed'][e]),success=bool(snap['succeeded'][e]),
                        stable_end=bool(snap['hold_seconds'][e]+1e-6>=3.),final_hold=float(snap['hold_seconds'][e]),
                        max_hold=float(snap['max_hold_seconds'][e]),first_success=float(snap['first_success_time'][e]),
                        final_height=float(latest['height'][e]),final_tilt=float(latest['root_tilt'][e]),
                        final_speed=float(latest['speed'][e]),final_spin=float(latest['spin'][e]),
                        final_failed=[k for i,k in enumerate(condition_keys) if not latest['passed'][e,i]],
                        interruptions=dict(zip(condition_keys,interruptions[e].int().cpu().tolist())),
                        last3_fail_steps=dict(zip(condition_keys,tail_failures[e].int().cpu().tolist())),
                        post_success_fail_steps=dict(zip(condition_keys,post_success_failures[e].int().cpu().tolist()))))
                active &= ~ended
                if not active.any():break
                actor.reset(done)
            names=['mean_no_push','mean_with_push','sample_no_push','sample_with_push'];summary={}
            for g,name in enumerate(names):
                rows=[r for r in finished if r['group']==g];n=len(rows)
                summary[name]=dict(count=n,success_rate=sum(r['success'] for r in rows)/n,
                    stable_end_rate=sum(r['stable_end'] for r in rows)/n,
                    mean_final_hold=sum(r['final_hold'] for r in rows)/n,
                    final_height_mean=sum(r['final_height'] for r in rows)/n,
                    tail_failures={k:sum(r['last3_fail_steps'][k] for r in rows) for k in condition_keys},
                    final_failures={k:sum(k in r['final_failed'] for r in rows) for k in condition_keys})
            report.update(complete=True,summary=summary,episodes=finished,trace=trace,pushes=push_events,
                action_std=actor.output_std.cpu().tolist() if hasattr(actor,'output_std') else None,
                progress_params={k:v for k,v in params.items() if isinstance(v,(float,int,type(None)))})
            print('STABILITY AUDIT',json.dumps(summary),flush=True)
        finally:
            args.report.parent.mkdir(parents=True,exist_ok=True)
            args.report.write_text(json.dumps(report,indent=2,default=str));wrapped.close()


if __name__=='__main__':
    with torch.inference_mode():main()
