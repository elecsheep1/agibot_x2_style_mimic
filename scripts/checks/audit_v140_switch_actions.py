"""Trace first-episode stage predicates of a checkpoint without changing training code."""
from pathlib import Path
import argparse,json,sys,math
import torch

def main():
 from isaaclab_tasks.utils import add_launcher_args,launch_simulation,resolve_task_config,setup_preset_cli
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--assist',choices=('zero','configured'),default='zero');p.add_argument('--num-envs',type=int,default=16)
 req=[x for x in p._actions if x.required]
 for x in req:x.required=False
 try:add_launcher_args(p)
 finally:
  for x in req:x.required=True
 a,rest=setup_preset_cli(p);sys.argv=[sys.argv[0]]+rest
 import x2_style_mimic.tasks
 cfg,agent=resolve_task_config('X2-V140-Prone-MultiMotion-v0','rsl_rl_cfg_entry_point')
 from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
 from importlib.metadata import version
 agent=handle_deprecated_rsl_rl_cfg(agent,version('rsl-rl-lib'));cfg.scene.num_envs=a.num_envs;cfg.seed=42
 if a.device:cfg.sim.device=a.device;agent.device=a.device
 cfg.assist_curriculum_enabled=False
 if a.assist=='zero':cfg.assist_initial_stage=len(cfg.assist_force_levels)-1;cfg.assist_zero_probability=1.
 # Preserve training mixed births and interval pushes for failure diagnosis.
 checkpoint_data=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
 agent.algorithm.amp_cfg=checkpoint_data['goal_amp_v1']['settings']
 report={'complete':False,'checkpoint':str(a.checkpoint),'assist':a.assist}
 with launch_simulation(cfg,a):
  from x2_style_mimic.tasks.manager_based.x2_style_mimic.x2_v140_getup_env import X2V140MultiMotionGetUpEnv as X2MultiMotionGetUpEnv
  from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.goal_mode import goal_state
  from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
  from rsl_rl.runners import OnPolicyRunner
  env=X2MultiMotionGetUpEnv(cfg=cfg);wrapped=RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
  try:
   runner=OnPolicyRunner(wrapped,agent.to_dict(),log_dir=None,device=agent.device)
   runner.load(str(a.checkpoint.resolve()),load_cfg={'actor':True,'critic':True,'optimizer':False,'iteration':False,'rnd':False,'amp':False,'assist_curriculum':False})
   policy=runner.get_inference_policy(device=env.device);obs=wrapped.get_observations();s=goal_state(env);update=s.update
   active=torch.ones(env.num_envs,dtype=torch.bool,device=env.device);motions=env._getup_reference_motion_ids.clone();records=[];counts=torch.zeros((env.num_envs,10),device=env.device);maximum=torch.zeros((env.num_envs,4),device=env.device);transitions=torch.zeros(env.num_envs,device=env.device);latest={};events=[];mode_frames=torch.zeros((env.num_envs,3),device=env.device);dwell=torch.zeros(env.num_envs,device=env.device);return_fails=torch.zeros((env.num_envs,6),device=env.device)
   def observed(height,ru,tu,supported,speed,spin,dt,c,**kwargs):
    old=s.mode.clone();update(height,ru,tu,supported,speed,spin,dt,c,**kwargs)
    dwell.add_(active*dt)
    mode_frames.add_(torch.nn.functional.one_hot(old,3)*active[:,None])
    balance=active&(old==2)
    limit=math.cos(math.radians(c['balance_return_tilt_deg']))
    checks=[height>=c['balance_return_height'],ru>=limit,tu>=limit]
    if not c.get('balance_return_pose_only',False):
     checks.extend([supported,speed<=c['balance_return_speed'],spin<=c['balance_return_spin']])
    good=torch.stack(checks,-1)
    return_fails[:,:len(checks)].add_((~good)*balance[:,None])
    for e in (active&(old!=s.mode)).nonzero().flatten().tolist():
     events.append(dict(env=e,old=int(old[e]),new=int(s.mode[e]),dwell_s=float(dwell[e]),height=float(height[e]),root_tilt=math.degrees(math.acos(float(ru[e].clamp(-1,1)))),torso_tilt=math.degrees(math.acos(float(tu[e].clamp(-1,1)))),speed=float(speed[e]),spin=float(spin[e]),feet=bool(supported[e])))
    dwell[old!=s.mode]=0.
    predicates=torch.stack((height>=c['enter_height'],ru>=math.cos(math.radians(c['enter_tilt_deg'])),tu>=math.cos(math.radians(c['enter_tilt_deg'])),supported,speed<=c['enter_speed'],spin<=c['enter_spin']),-1)
    counts[:,0]+=active;counts[:,1:7]+=predicates*active[:,None];counts[:,7]+=predicates.all(-1)*active;counts[:,8]+=(height>=.4)*active;counts[:,9]+=(s.next_mode==1)*active
    transitions.add_((s.mode!=old)*active)
    maximum.copy_(torch.maximum(maximum,torch.stack((height,speed,spin,s.enter_s),-1)*active[:,None]))
    latest.update(applied_target=env.action_manager.get_term('joint_pos').processed_actions.clone(),actual_joint_pos=env.scene['robot'].data.joint_pos.torch.clone(),height=height.clone(),root_tilt=ru.clamp(-1,1).acos()*180/math.pi,torso_tilt=tu.clamp(-1,1).acos()*180/math.pi,speed=speed.clone(),spin=spin.clone(),feet=supported.clone(),predicates=predicates.clone(),angular_velocity=env.scene['robot'].data.root_link_vel_w.torch[:,3:].clone(),joint_pos=env.scene['robot'].data.joint_pos.torch.clone(),live_success=s.succeeded.clone(),age=s.recovery_age.clone(),idle=s.idle_s.clone(),reward_mode=s.reward_mode.clone())
   s.update=observed
   births=env._getup_birth_types.clone()
   robot=env.scene['robot'];term=env.action_manager.get_term('joint_pos')
   initial=dict(birth=births.cpu().tolist(),frame=env._getup_reference_frame_ids.cpu().tolist(),delay_steps=term._communication_delay_steps.cpu().tolist(),root_velocity=robot.data.root_link_vel_w.torch.cpu().tolist(),joint_velocity=robot.data.joint_vel.torch.cpu().tolist())
   initial['delay_unit_ms']=1000. * (cfg.sim.dt if term._physics_delay else env.step_dt)
   report['initial']=initial
   report['joint_names']=list(robot.joint_names)
   report['action_joint_names']=[robot.joint_names[i] for i in term._joint_ids]
   cf={};switch_outputs=[]
   for step in range(1100):
    prior=active.clone()
    # Evaluate both goal labels on identical physical observations/history/timers.
    means=[];targets=[]
    limits=robot.data.joint_pos_limits.torch[:,term._joint_ids]
    max_delta=robot.data.joint_vel_limits.torch[:,term._joint_ids]*term.cfg.target_velocity_fraction*env.step_dt
    for label in (0,1):
     alternative=obs.clone();alternative['goal'][:,:3]=0.;alternative['goal'][:,label]=1.
     mean=runner.alg.actor(alternative).clone();means.append(mean)
     requested=mean*term._scale+term._offset
     # Predict the last substep target. Limit the sent command before applying delay.
     previous=term._previous_target.clamp(min=limits[...,0],max=limits[...,1])
     desired=requested.clamp(min=limits[...,0],max=limits[...,1])
     sent=(previous+(desired-previous).clamp(min=-max_delta,max=max_delta)).clamp(min=limits[...,0],max=limits[...,1])
     if term._physics_delay:
      final=torch.where((term._communication_delay_steps>=cfg.decimation)[:,None],previous,sent)
     else:
      ri=(term._delay_write_index-term._communication_delay_steps)%term._delay_queue_size
      final=torch.where((term._communication_delay_steps==0)[:,None],sent,term._delay_targets[ri,term._delay_env_ids])
     targets.append(final)
    before_mode=s.mode.clone()
    obs,_,done,extras=wrapped.step(runner.alg.actor(obs,stochastic_output=True))
    latest.update(mean_recovery=means[0],mean_standing=means[1],predicted_target_recovery=targets[0],predicted_target_standing=targets[1])
    for e in (prior&(before_mode!=s.next_mode)).nonzero().flatten().tolist():
     switch_outputs.append(dict(env=e,t=round((step+1)*env.step_dt,3),old=int(before_mode[e]),new=int(s.next_mode[e]),mean_recovery=means[0][e].cpu().tolist(),mean_standing=means[1][e].cpu().tolist(),target_recovery=targets[0][e].cpu().tolist(),target_standing=targets[1][e].cpu().tolist()))
    if step % 200 == 0:print("AUDIT STEP",step,"active",int(active.sum()),flush=True)
    if step%5==0 or bool((done.bool()&prior).any()):
     for e in prior.nonzero().flatten().tolist():
      row={'env':e,'motion':int(motions[e]),'t':round((step+1)*env.step_dt,3),'mode':int(s.next_mode[e]),'done':bool(done[e])}
      row.update({k:v[e].cpu().tolist() for k,v in latest.items()});records.append(row)
    active &= ~done.bool();policy.reset(done)
    if not bool(active.any()):break
   summary=[]
   for e in range(env.num_envs):
    x=counts[e];summary.append(dict(env=e,motion=int(motions[e]),frames=int(x[0]),height_pass=float(x[1]/x[0]),root_tilt_pass=float(x[2]/x[0]),torso_tilt_pass=float(x[3]/x[0]),feet_pass=float(x[4]/x[0]),speed_pass=float(x[5]/x[0]),spin_pass=float(x[6]/x[0]),all_pass=float(x[7]/x[0]),above_040=float(x[8]/x[0]),standing_fraction=float(x[9]/x[0]),transitions=int(transitions[e]),max_height=float(maximum[e,0]),max_speed=float(maximum[e,1]),max_spin=float(maximum[e,2]),max_enter_timer=float(maximum[e,3])))

   for row in summary:
    e=row['env']; rr=[r for r in records if r['env']==e]; modes=[r['mode'] for r in rr]
    row.update(birth_type=int(births[e]),ever_standing=1 in modes,standing_exits=sum(x==1 and y==0 for x,y in zip(modes,modes[1:])),final_height=rr[-1]['height'],final_mode=rr[-1]['mode'])
   report.update(complete=True,config=cfg.goal_mode_cfg,summary=summary,trace=records,events=events,switch_outputs=switch_outputs,mode_frames=mode_frames.cpu().tolist(),balance_return_failed_frames=return_fails.cpu().tolist(),sampling="stochastic actor; configured mixed births and pushes")
   print('TRACE COMPLETE',json.dumps(summary),flush=True)
  finally:
   a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2));wrapped.close()

if __name__=='__main__':
 with torch.inference_mode():main()
