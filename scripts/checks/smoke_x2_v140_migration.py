"""Small end-to-end v1.4 reset/step smoke check, without policy training."""
import argparse,json,sys
from pathlib import Path
from isaaclab_tasks.utils import add_launcher_args,launch_simulation,resolve_task_config,setup_preset_cli
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--num-envs',type=int,default=32);p.add_argument('--steps',type=int,default=150);p.add_argument('--report',type=Path,default=Path('logs/migration_v140/environment_smoke.json'))
add_launcher_args(p);a,rest=setup_preset_cli(p);sys.argv=[sys.argv[0]]+rest
import x2_style_mimic.tasks
cfg,agent=resolve_task_config('X2-V140-Prone-MultiMotion-v0','rsl_rl_cfg_entry_point')
cfg.migration_validation_mode=True;cfg.scene.num_envs=a.num_envs
if a.device:cfg.sim.device=a.device
with launch_simulation(cfg,a):
 import torch
 from x2_style_mimic.tasks.manager_based.x2_style_mimic.x2_v140_getup_env import X2V140MultiMotionGetUpEnv
 from x2_style_mimic.algorithms.amp.reference_pool import PhaseReference
 env=X2V140MultiMotionGetUpEnv(cfg=cfg)
 try:
  with torch.inference_mode():
   robot=env.scene['robot'];params=cfg.events.reset_from_reference.params
   # Exercise every reset branch explicitly, not only branches a small random draw happens to select.
   births={};max_velocity=0.
   for branch in range(5):
    params['birth_probabilities']=tuple(float(i==branch) for i in range(5))
    env.event_manager.get_term_cfg('reset_from_reference').params['birth_probabilities']=params['birth_probabilities']
    obs,_=env.reset();births[str(branch)]=torch.bincount(env._getup_birth_types,minlength=5).cpu().tolist()
    for _ in range(a.steps//5):
     action=torch.zeros(env.num_envs,env.action_manager.total_action_dim,device=env.device)
     obs,reward,terminated,truncated,extras=env.step(action)
     for key,value in obs.items():
      if isinstance(value,torch.Tensor):assert bool(torch.isfinite(value).all()),key
     assert bool(torch.isfinite(reward).all())
     v=robot.data.root_link_vel_w.torch;assert bool(torch.isfinite(v).all());max_velocity=max(max_velocity,float(v[:,:3].norm(dim=-1).max()))
   pool=PhaseReference(agent.algorithm.amp_cfg,'cpu')
   result=dict(complete=True,task='X2-V140-Prone-MultiMotion-v0',num_envs=env.num_envs,steps=a.steps,body_count=len(robot.body_names),joint_count=len(robot.joint_names),reset_branches=births,amp_pool_sizes=[len(p) for p in pool.pools],observation_shapes={k:list(v.shape) for k,v in obs.items()},max_root_speed=max_velocity,note='Zero-action plumbing check, not a trained get-up capability evaluation')
   a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(result,indent=2)+'\n');print('RESULT',json.dumps(result),flush=True)
 finally:env.close()
