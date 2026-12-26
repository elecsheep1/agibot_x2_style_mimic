"""Audit production foot sensors against exact rigid-body PhysX views; no policy training."""
from pathlib import Path
import argparse,json,sys
import torch

def main():
 from isaaclab_tasks.utils import add_launcher_args,launch_simulation,resolve_task_config,setup_preset_cli
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,required=True);p.add_argument('--task',default='X2-V140-Prone-MultiMotion-v0')
 required=[x for x in p._actions if x.required]
 for x in required:x.required=False
 try:add_launcher_args(p)
 finally:
  for x in required:x.required=True
 a,rest=setup_preset_cli(p);sys.argv=[sys.argv[0]]+rest
 import x2_style_mimic.tasks
 cfg,_=resolve_task_config(a.task,'');cfg.scene.num_envs=4;cfg.seed=42
 if a.device:cfg.sim.device=a.device
 cfg.assist_curriculum_enabled=False;cfg.assist_initial_stage=len(cfg.assist_force_levels)-1;cfg.assist_zero_probability=1.
 report={'complete':False}
 with launch_simulation(cfg,a):
  import warp as wp
  from isaaclab_physx.physics import PhysxManager
  from isaaclab.managers import SceneEntityCfg
  from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.getup import _write_reference_state,current_ground_contact_force,ground_contact_force,goal_pose_score
  from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.goal_mode import goal_state,reset_goal_mode,read_goal_geometry
  from x2_style_mimic.tasks.manager_based.x2_style_mimic.joint_names import POLICY_JOINT_NAMES
  import gymnasium as gym
  from isaaclab.utils.string import string_to_callable
  env=string_to_callable(gym.spec(a.task).entry_point)(cfg=cfg)
  try:
   env.reset();robot=env.scene['robot'];ids=torch.arange(env.num_envs,device=env.device)
   sensors=[SceneEntityCfg(side+'_foot_ground_contact') for side in ('left','right')]
   paths=[env.scene.sensors[c.name].cfg.prim_path.replace('{ENV_REGEX_NS}',f'/World/envs/env_{e}').replace('env_.*',f'env_{e}') for e in range(env.num_envs) for c in sensors]
   direct=PhysxManager.get_physics_sim_view().create_rigid_contact_view(paths,filter_patterns=[['/World/ground/GroundPlane/CollisionPlane'] for _ in paths],max_contact_data_count=8192)
   assert direct.sensor_count==8 and direct.filter_count==1
   dataset=env._getup_motion_dataset_cache[1];state=dataset.sample_reset_states(env.num_envs,start_phase=1.,end_phase=1.)
   policy_ids=[robot.joint_names.index(n) for n in POLICY_JOINT_NAMES]
   result={}
   for label,lift,steps in (('airborne',.8,8),('standing_tail',.01,60)):
    env.reset();pose=state['root_pose'].clone();pose[:,:2]=0;pose[:,:3]+=env.scene.env_origins;pose[:,2]+=lift
    q=state['joint_pos'].clone();limits=robot.data.joint_pos_limits.torch;q=q.clamp(limits[:,:,0],limits[:,:,1])
    _write_reference_state(env,ids,robot,pose,torch.zeros_like(state['root_velocity']),q,torch.zeros_like(q));env.action_manager.reset(ids);env.observation_manager.reset(ids);env.scene.write_data_to_sim();env.sim.forward();env.scene.update(env.step_dt);reset_goal_mode(env,ids)
    for c in sensors:env.scene.sensors[c.name].reset(ids)
    action=(q[:,policy_ids]-robot.data.default_joint_pos.torch[:,policy_ids])/.25
    samples=[]
    for step in range(steps):
     _,_,term,trunc,extras=env.step(action)
     if bool((term|trunc).any()):raise RuntimeError('Unexpected reset in sensor audit')
     actual=wp.to_torch(direct.get_contact_force_matrix(cfg.sim.dt)).reshape(4,2,3).norm(dim=-1)
     sensor=torch.stack([current_ground_contact_force(env,c) for c in sensors],-1)
     historical=torch.stack([ground_contact_force(env,c) for c in sensors],-1)
     h,ru,tu=read_goal_geometry(env);v=robot.data.root_link_vel_w.torch
     samples.append(dict(t=(step+1)*env.step_dt,direct=actual.cpu().tolist(),sensor=sensor.cpu().tolist(),history=historical.cpu().tolist(),max_error=float((actual-sensor).abs().max()),height=h.cpu().tolist(),root_up=ru.cpu().tolist(),torso_up=tu.cpu().tolist(),speed=v[:,:3].norm(dim=-1).cpu().tolist(),spin=v[:,3:].norm(dim=-1).cpu().tolist(),mode=goal_state(env).mode.cpu().tolist(),pose_score=goal_pose_score(env).cpu().tolist()))
    result[label]=dict(max_error=max(x['max_error'] for x in samples),max_direct=max(max(row) for x in samples for row in x['direct']),max_sensor=max(max(row) for x in samples for row in x['sensor']),samples=samples)
   assert result['airborne']['max_direct']<1e-4
   assert result['standing_tail']['max_direct']>5.
   assert all(x['max_error']<.05 for x in result.values())
   report.update(complete=True,passed=True,task=a.task,exact_body_paths=paths,tests=result,config={'goal':cfg.goal_mode_cfg,'tracking':cfg.goal_tracking_cfg},note='Sensor-stream equivalence test using reference tails, not a policy recovery test')
   print('CONTACT AUDIT PASSED',json.dumps({k:{x:v[x] for x in ('max_error','max_direct','max_sensor')} for k,v in result.items()}),flush=True)
  finally:
   a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2));env.close()

if __name__=='__main__':
 with torch.inference_mode():main()
