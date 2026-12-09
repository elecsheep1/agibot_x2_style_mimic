"""Exercise all three AMP pools and terminal snapshots with actual v1.4 physics.
Modes are seeded deliberately in this diagnostic; this is not policy training.
"""
import argparse,json,sys
from pathlib import Path
import torch
from isaaclab_tasks.utils import add_launcher_args,launch_simulation,resolve_task_config,setup_preset_cli
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--report',type=Path,default=Path('logs/migration_v140_proxy/whole_audit/three_mode_runtime.json'))
add_launcher_args(p);a,rest=setup_preset_cli(p);sys.argv=[sys.argv[0]]+rest
import x2_style_mimic.tasks
cfg,agent=resolve_task_config('X2-V140-Prone-MultiMotion-v0','rsl_rl_cfg_entry_point')
cfg.scene.num_envs=6;cfg.seed=42
if a.device:cfg.sim.device=a.device
cfg.assist_curriculum_enabled=False;cfg.assist_initial_stage=4;cfg.assist_zero_probability=1.
with launch_simulation(cfg,a):
 from x2_style_mimic.tasks.manager_based.x2_style_mimic.x2_v140_getup_env import X2V140MultiMotionGetUpEnv
 from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.getup import _write_reference_state
 from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.goal_mode import goal_state,reset_goal_mode
 from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.self_contact import reset_ground_contact_sensors
 from x2_style_mimic.tasks.manager_based.x2_style_mimic.joint_names import POLICY_JOINT_NAMES
 from x2_style_mimic.algorithms.amp.reference_pool import PhaseReference
 from x2_style_mimic.algorithms.amp.history import AMPHistory
 from x2_style_mimic.algorithms.amp.conditional_discrimination import GoalAMPDiscriminator
 from x2_style_mimic.algorithms.amp.style_rewards import style_reward_from_score
 env=X2V140MultiMotionGetUpEnv(cfg=cfg)
 try:
  c=agent.algorithm.amp_cfg;reference=PhaseReference(c,env.device)
  with torch.inference_mode():
   env.reset();robot=env.scene['robot'];ids=torch.arange(6,device=env.device)
   index=reference.pools[1][0][0];clip=reference.dataset.clips[index]
   names=c['robot_joint_names'];order=[names.index(n) for n in robot.joint_names]
   q=clip['joint_pos'][-1,order].expand(6,-1).clone()
   pose=clip['root_pose'][-1].expand(6,-1).clone();pose[:,:2]=0.;pose[:,:3]+=env.scene.env_origins;pose[:,2]+=.01
   _write_reference_state(env,ids,robot,pose,torch.zeros(6,6,device=env.device),q,torch.zeros_like(q))
   env.action_manager.reset(ids);env.observation_manager.reset(ids);reset_ground_contact_sensors(env,ids)
   env.sim.forward();env.scene.update(cfg.sim.dt);reset_goal_mode(env,ids)
   initial_modes=torch.tensor([0,0,1,1,2,2],device=env.device);state=goal_state(env);state.mode.copy_(initial_modes)
   obs=env.observation_manager.compute();history=AMPHistory(6,175,5,env.device)
   mode_history=torch.full((6,5),-1,dtype=torch.long,device=env.device)
   samples=[[],[],[]];terminal_checks=[]
   joint_ids=[robot.joint_names.index(n) for n in POLICY_JOINT_NAMES]
   action=(q[:,joint_ids]-robot.data.default_joint_pos.torch[:,joint_ids])/.25
   for step in range(8):
    if step==5:env.episode_length_buf[torch.tensor([1,3,5],device=env.device)]=env.max_episode_length-1
    current=obs['goal'][:,:3].argmax(-1);fresh=history.counts==0;history.begin(obs['amp']);mode_history[fresh]=-1;mode_history[fresh,-1]=current[fresh]
    obs,reward,term,trunc,extras=env.step(action);done=term|trunc
    assert torch.equal(extras['amp_terminal_mask'],done)
    s=goal_state(env)
    for mode,values in enumerate((s.recovery_reward,s.standing_reward,s.balance_reward)):
     assert bool((values[current!=mode]==0.).all()),'Task mask differs from action mode'
    expected=.02*(s.recovery_reward+s.standing_reward+s.balance_reward)
    torch.testing.assert_close(extras['goal_task_reward'],expected)
    windows,valid=history.advance(extras['amp_next_state'],done);following=extras['goal_next_mode']
    mode_history[:,:-1]=mode_history[:,1:].clone();mode_history[:,-1]=following
    valid &= (mode_history==following[:,None]).all(-1)
    for mode in range(3):
     selected=valid&(following==mode)
     if selected.any():samples[mode].append(windows[selected].clone())
    if done.any():
     assert torch.equal(following[done],initial_modes[done]),'Terminal goal overwritten by reset'
     assert bool((history.counts[done]==0).all())
     delta=(extras['amp_next_state'][done]-obs['amp'][done]).abs().amax(-1)
     assert bool((delta>1e-4).all()),'Terminal AMP replaced with reset observations'
     terminal_checks.append(dict(step=step,ids=done.nonzero().flatten().tolist(),modes=following[done].tolist()))
    mode_history[done]=-1
   policy=[torch.cat(x) for x in samples];assert all(len(x)>0 for x in policy)
   n=min(len(x) for x in policy);negative=torch.cat([x[:n] for x in policy]);positive=torch.cat([reference.sample(i,n) for i in range(3)])
   labels=torch.arange(3,device=env.device).repeat_interleave(n)
   initial=torch.cat([reference.sample(i,128) for i in range(3)]).flatten(0,1)
  # Normal tensors and gradient context are required for discriminator optimization.
  discriminator=GoalAMPDiscriminator(reference_states=initial.clone(),num_steps=5,learning_rate=c['learning_rate'],gradient_penalty=c['gradient_penalty'])
  metrics=discriminator.update(positive.clone(),negative.clone(),labels.clone())
  assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
  with torch.no_grad():assert torch.isfinite(style_reward_from_score(discriminator(negative.clone(),labels.clone()),mapping=c['style_reward_mapping'])).all()
  result=dict(complete=True,pool_counts=[len(x) for x in policy],terminal_checks=terminal_checks,discriminator_update=metrics,note='Deliberately seeded modes with reference standing targets; verifies plumbing, not learned recovery ability.')
  a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n');print('THREE MODE AUDIT PASSED',json.dumps(result),flush=True)
 finally:env.close()
