"""Capture actual residual-velocity drops from v1.4 train families, then replay.

These are simulated dynamic falls, not policy-generated refalls. Never samples
holdout families or relabels old-asset velocities as new simulation data.
"""
import argparse,json,sys,math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--parent',type=Path,default=Path('data/fallen_states/x2_v140/bank.npz'))
p.add_argument('--output',type=Path,default=Path('data/fallen_states/x2_v140/train.npz'))
p.add_argument('--count',type=int,default=128)
p.add_argument('--min-force',type=float,default=250.);p.add_argument('--max-force',type=float,default=450.)
AppLauncher.add_app_launcher_args(p);a=p.parse_args()
if a.count<1 or not math.isfinite(a.min_force) or not math.isfinite(a.max_force) or not 0<a.min_force<=a.max_force:p.error('count must be positive and forces must satisfy 0 < min <= max')
app=AppLauncher(a).app
try:
 import torch
 from isaaclab.sim import SimulationContext,SimulationCfg
 from isaaclab.scene import InteractiveScene
 from isaaclab_physx.physics.physx_manager_cfg import PhysxCfg
 from x2_style_mimic.assets.x2_ultra_v140_cfg import X2_ULTRA_V140_USD
 from x2_style_mimic.tasks.manager_based.x2_style_mimic.x2_v140_getup_env_cfg import GetUpSceneCfg
 from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.getup import _write_reference_state
 from common.fallen_bank import load_bank,sha256,asset_hashes
 from checks.build_fallen_state_bank import Contacts
 from checks.revalidate_x2_v140_proxy_banks import ActiveGeometry
 if a.output.exists():raise FileExistsError(a.output)
 parent=load_bank(a.parent)
 if parent['metadata']['asset_hashes']!=asset_hashes(X2_ULTRA_V140_USD.parent):raise ValueError('Parent bank does not match active v1.4 asset')
 train=np.flatnonzero(parent['split']==0);rng=np.random.default_rng(42);rng.shuffle(train);rows=[];tested=[]
 with torch.inference_mode():
  n=32;sim=SimulationContext(SimulationCfg(dt=.002,device=a.device,physics=PhysxCfg(solver_type=0)));scene=InteractiveScene(GetUpSceneCfg(num_envs=n,env_spacing=4.));sim.reset();robot=scene['robot'];ids=torch.arange(n,device=sim.device)
  geo=ActiveGeometry(sim.stage,list(robot.body_names),sim.device);contacts=Contacts(geo,n,.002,sim.device,1048576)
  order=[parent['joint_names'].tolist().index(name) for name in robot.joint_names];inverse=np.argsort(order)
  stiffness=robot.data.joint_stiffness.torch.clone();damping=robot.data.joint_damping.torch.clone();limits=robot.data.joint_pos_limits.torch
  def write(pose,vel,q,qd):
   robot.permanent_wrench_composer.reset();_write_reference_state(None,ids,robot,pose,vel,q,qd);robot.set_joint_position_target(q);sim.forward();scene.update(.002)
  def step():scene.write_data_to_sim();sim.step(render=False);scene.update(.002)
  for start in range(0,len(train),n):
   if len(rows)>=a.count:break
   batch=train[start:start+n];indexes=np.resize(batch,n)
   def tensor(key):return torch.as_tensor(parent[key][indexes],device=sim.device,dtype=torch.float32).clone()
   pose=tensor('root_pose');pose[:,:3]+=scene.env_origins;pose[:,2]+=torch.as_tensor(rng.uniform(.002,.006,n),device=sim.device,dtype=torch.float32)
   q=tensor('joint_pos')[:,order];velocity=torch.zeros(n,6,device=sim.device);qd=torch.zeros_like(q)
   robot.write_joint_stiffness_to_sim_index(stiffness=torch.zeros_like(stiffness));robot.write_joint_damping_to_sim_index(damping=torch.full_like(damping,.6))
   scene.reset();write(pose,velocity,q,qd)
   torso=torch.as_tensor(robot.find_bodies('torso_link')[0],device=sim.device,dtype=torch.long)
   theta=rng.uniform(0,2*np.pi,n);magnitude=rng.uniform(a.min_force,a.max_force,n);force=np.zeros((n,1,3),dtype=np.float32);force[:,0,0]=magnitude*np.cos(theta);force[:,0,1]=magnitude*np.sin(theta)
   force=torch.as_tensor(force,device=sim.device)
   robot.permanent_wrench_composer.add_forces_and_torques_index(forces=force,torques=torch.zeros_like(force),body_ids=torso,is_global=True)
   for tick in range(50):
    if tick==40:robot.permanent_wrench_composer.reset()
    step()
   robot.permanent_wrench_composer.reset()
   snapshot=dict(root_pose=robot.data.root_link_pose_w.torch.clone(),root_velocity=robot.data.root_link_vel_w.torch.clone(),joint_pos=robot.data.joint_pos.torch.clone(),joint_vel=robot.data.joint_vel.torch.clone())
   finite=torch.stack([torch.isfinite(v).all(-1) for v in snapshot.values()]).all(0)
   velocity=snapshot['root_velocity'];q=snapshot['joint_pos'];gf,sf,gd,sd=contacts.metrics()
   accepted=finite&((velocity[:,:3].norm(dim=-1)>.05)|(velocity[:,3:].norm(dim=-1)>.15))&(velocity[:,:3].norm(dim=-1)<3)&(velocity[:,3:].norm(dim=-1)<12)&(q>=limits[:,:,0]-.003).all(-1)&(q<=limits[:,:,1]+.003).all(-1)&(snapshot['joint_vel'].abs()<=robot.data.joint_vel_limits.torch+1e-4).all(-1)&(gd>=-.015)&(sd>=-.015)
   capture_count=int(accepted.sum());capture_q_error=float((q-q.clamp(limits[:,:,0],limits[:,:,1])).abs().max())
   if not capture_count:
    print('[v140 dynamic] no moving candidates in batch',start,flush=True)
    continue
   # Replay the exact captured pose and velocities under normal PD for 1 s.
   robot.write_joint_stiffness_to_sim_index(stiffness=stiffness);robot.write_joint_damping_to_sim_index(damping=damping)
   scene.reset();write(snapshot['root_pose'],snapshot['root_velocity'],q,snapshot['joint_vel']);peak_v=torch.zeros(n,device=sim.device);peak_w=peak_v.clone();peak_f=peak_v.clone();min_g=peak_v.clone();min_s=peak_v.clone()
   for _ in range(500):
    step();v=robot.data.root_link_vel_w.torch;gf,sf,gd,sd=contacts.metrics();peak_v=torch.maximum(peak_v,v[:,:3].norm(dim=-1));peak_w=torch.maximum(peak_w,v[:,3:].norm(dim=-1));peak_f=torch.maximum(peak_f,gf);min_g=torch.minimum(min_g,gd);min_s=torch.minimum(min_s,sd)
    qnow=robot.data.joint_pos.torch
    accepted&=(qnow>=limits[:,:,0]-.003).all(-1)&(qnow<=limits[:,:,1]+.003).all(-1)&torch.isfinite(v).all(-1)&(peak_v<3)&(peak_w<12)&(peak_f<6000)&(min_g>=-.015)&(min_s>=-.015)
   for e,index in enumerate(batch):
    tested.append(dict(parent_row=int(index),accepted=bool(accepted[e]),peak_speed=float(peak_v[e]),peak_spin=float(peak_w[e]),peak_ground_force=float(peak_f[e])))
    if not accepted[e] or len(rows)>=a.count:continue
    row={k:v[e].cpu().numpy().copy() for k,v in snapshot.items()};row['root_pose'][:3]-=scene.env_origins[e].cpu().numpy();row['joint_pos']=row['joint_pos'][inverse];row['joint_vel']=row['joint_vel'][inverse]
    row.update(parent_row=np.asarray(index,dtype=np.int64),family_id=parent['family_id'][index],split=np.asarray(0,dtype=np.int64));rows.append(row)
   print('[v140 dynamic]',len(rows),'/',a.count,'tested',len(tested),'capture_ok',capture_count,'capture_q_error',capture_q_error,'peak_v',float(peak_v.max()),'peak_w',float(peak_w.max()),'peak_f',float(peak_f.max()),'min_ground',float(min_g.min()),'min_self',float(min_s.min()),flush=True)
  if not rows:
   a.output.with_suffix('.report.json').write_text(json.dumps(dict(complete=False,accepted=0,tested=tested),indent=2))
   raise RuntimeError('No dynamic states survived replay')
  data={k:np.stack([row[k] for row in rows]) for k in rows[0]};data['joint_names']=parent['joint_names']
  metadata=dict(schema='x2_pre_entrapment_v1',quat_order='xyzw',root_frame='link_origin',position_frame='environment_local',velocity_frame='world_axes',reset_protocol='clear_action_and_observation_history_after_state_write_v1',replay_validated=True,parent_sha256=sha256(a.parent),parent_bank=str(a.parent.resolve()),asset_hashes=asset_hashes(X2_ULTRA_V140_USD.parent),collection_method='v140_actual_velocity_perturbed_drops_from_train_families',drop_height_range_m=[.002,.006],horizontal_force_range_n=[a.min_force,a.max_force],push_duration_s=.08,capture_time_s=.10,policy_recovery_validated=False)
  data['metadata_json']=np.array(json.dumps(metadata));a.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output,**data)
  a.output.with_suffix('.report.json').write_text(json.dumps(dict(complete=len(rows)>=a.count,accepted=len(rows),target=a.count,tested=tested,metadata=metadata),indent=2)+'\n');sim.clear_instance()
finally:app.close()
