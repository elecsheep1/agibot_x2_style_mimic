"""Generate dynamic fallen states under current geometry; preserve inputs and train lineage.

Small free-root drops and impulses are simulated before capture. A one-second PD-hold
replay checks every physics substep. This is physics screening, not policy-success validation.
"""
from pathlib import Path
import argparse, json, sys
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.fallen_bank import load_bank, asset_hashes, sha256
from common.pre_entrapment import load, save, FIELDS


def main():
 from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('parent','existing','output'):p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--target',type=int,default=128);p.add_argument('--num-envs',type=int,default=64);p.add_argument('--max-batches',type=int,default=12);p.add_argument('--seed',type=int,default=20261130)
 required=[x for x in p._actions if x.required]
 for x in required:x.required=False
 try:add_launcher_args(p)
 finally:
  for x in required:x.required=True
 a,rest=setup_preset_cli(p);sys.argv=[sys.argv[0]]+rest
 if a.output.exists() or a.output.with_suffix('.report.json').exists():p.error('Output exists')
 if min(a.target,a.num_envs,a.max_batches)<1:p.error('Counts must be positive')
 parent=load_bank(a.parent);prior=load(a.existing,a.parent);fingerprints=(sha256(a.parent),sha256(a.existing))
 import x2_style_mimic.tasks
 from x2_style_mimic.assets.x2_ultra_v140_cfg import X2_ULTRA_V140_USD as X2_ULTRA_USD
 actual=asset_hashes(X2_ULTRA_USD.parent)
 if actual!=parent['metadata']['asset_hashes']:raise ValueError('Asset mismatch')
 cfg,_=resolve_task_config('X2-V140-Prone-MultiMotion-v0','');cfg.scene.num_envs=a.num_envs
 if a.device:cfg.sim.device=a.device
 from isaaclab.sensors import SensorBaseCfg
 for key,value in list(vars(cfg.scene).items()):
  if isinstance(value,SensorBaseCfg):setattr(cfg.scene,key,None)
 rng=np.random.default_rng(a.seed);torch.manual_seed(a.seed)
 oldrows=[{k:prior[k][i].copy() for k in FIELDS} for i in range(len(prior['root_pose']))]
 used=set(prior['family_id'].tolist());pool=np.flatnonzero((parent['split']==0)&~np.isin(parent['family_id'],list(used)));rng.shuffle(pool)
 # One accepted sample per parent family; no near-duplicate trajectory frames.
 added=[];audits=[];rejected={};seen=set(used)
 with launch_simulation(cfg,a):
  import isaaclab.sim as sim_utils
  from isaaclab.scene import InteractiveScene
  from checks.revalidate_contact_proxy_banks import ActiveGeometry
  from checks.build_fallen_state_bank import Contacts
  from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.getup import _write_reference_state
  sim=sim_utils.SimulationContext(cfg.sim);scene=InteractiveScene(cfg.scene);sim.reset();robot=scene['robot']
  geo=ActiveGeometry(sim.stage,list(robot.body_names),sim.device);contacts=Contacts(geo,a.num_envs,float(cfg.sim.dt),sim.device,1048576)
  ids=torch.arange(a.num_envs,device=sim.device);order=[parent['joint_names'].tolist().index(n) for n in robot.joint_names];limits=robot.data.joint_pos_limits.torch;vlim=robot.data.joint_vel_limits.torch
  def advance():scene.write_data_to_sim();sim.step(render=False);scene.update(cfg.sim.dt)
  try:
   for batch in range(a.max_batches):
    candidates=[int(x) for x in pool if int(parent['family_id'][x]) not in seen][:a.num_envs]
    if not candidates or len(added)>=a.target:break
    n=len(candidates);rows=np.array(candidates+[candidates[-1]]*(a.num_envs-n))
    seen.update(int(parent['family_id'][x]) for x in candidates)
    def tensor(key):return torch.tensor(parent[key][rows],device=sim.device,dtype=torch.float32)
    pose=tensor('root_pose');pose[:,:2]=0;pose[:,:3]+=scene.env_origins
    q=tensor('joint_pos')[:,order];qd=torch.zeros_like(q);velocity=torch.zeros((a.num_envs,6),device=sim.device)
    # Small residual momentum and a 2-8 cm drop, not explosive random joint kicks.
    velocity[:,:2]=torch.tensor(rng.uniform(-.35,.35,(a.num_envs,2)),device=sim.device)
    velocity[:,2]=torch.tensor(rng.uniform(-.15,.05,a.num_envs),device=sim.device)
    velocity[:,3:]=torch.tensor(rng.uniform(-.8,.8,(a.num_envs,3)),device=sim.device)
    _write_reference_state(None,ids,robot,pose,velocity,q,qd);sim.forward();scene.update(cfg.sim.dt)
    lift=(.003-(geo.minimum_z(robot)-scene.env_origins[:,2])).clamp_min(0)+torch.tensor(rng.uniform(.02,.08,a.num_envs),device=sim.device)
    pose[:,2]+=lift;_write_reference_state(None,ids,robot,pose,velocity,q,qd);sim.forward();scene.update(cfg.sim.dt)
    capture_steps=round((.08+.02*(batch%5))/cfg.sim.dt)
    for _ in range(capture_steps):advance()
    pose=robot.data.root_link_pose_w.torch.clone();velocity=robot.data.root_link_vel_w.torch.clone();q=robot.data.joint_pos.torch.clone();qd=robot.data.joint_vel.torch.clone()
    gf,sf,gd,sd=contacts.metrics();z=geo.minimum_z(robot)-scene.env_origins[:,2]
    lin=velocity[:,:3].norm(dim=-1);ang=velocity[:,3:].norm(dim=-1)
    valid=(torch.isfinite(pose).all(-1)&torch.isfinite(velocity).all(-1)&torch.isfinite(q).all(-1)&torch.isfinite(qd).all(-1)&(lin<1.5)&(ang<6)&((lin>.08)|(ang>.3))&(gd>=-.005)&(sd>=-.005)&(z>=-.005)&((q>=limits[:,:,0]-.003)&(q<=limits[:,:,1]+.003)).all(-1)&(qd.abs()<=vlim+1e-4).all(-1))
    initial_valid=valid.clone();local=pose.clone();local[:,:3]-=scene.env_origins;local[:,:2]=0
    saved=[dict(root_pose=local[i].cpu().numpy(),root_velocity=velocity[i].cpu().numpy(),joint_pos=q[i].cpu().numpy(),joint_vel=qd[i].cpu().numpy(),parent_row=np.asarray(rows[i]),family_id=np.asarray(parent['family_id'][rows[i]]),split=np.asarray(0),time_s=np.asarray(capture_steps*cfg.sim.dt),lead_seconds=np.asarray(0.),trigger_pair=np.asarray([-1,-1]),ground_min_separation_m=np.asarray(float(gd[i])),self_min_separation_m=np.asarray(float(sd[i]))) for i in range(n)]
    # Fresh reset with captured velocities, no previous action target or history.
    replay_pose=local.clone();replay_pose[:,:3]+=scene.env_origins
    _write_reference_state(None,ids,robot,replay_pose,velocity,q,qd);sim.forward();scene.update(cfg.sim.dt)
    peaks=torch.zeros((a.num_envs,4),device=sim.device);depth=torch.zeros((a.num_envs,3),device=sim.device)
    for _ in range(round(1./cfg.sim.dt)):
     advance();v=robot.data.root_link_vel_w.torch;qq=robot.data.joint_pos.torch;vv=robot.data.joint_vel.torch
     gf,sf,gd,sd=contacts.metrics();z=geo.minimum_z(robot)-scene.env_origins[:,2]
     values=torch.stack((v[:,:3].norm(dim=-1),v[:,3:].norm(dim=-1),gf,sf),-1);peaks=torch.maximum(peaks,values);depth=torch.minimum(depth,torch.stack((gd,sd,z),-1))
     valid &= torch.isfinite(v).all(-1)&torch.isfinite(qq).all(-1)&torch.isfinite(vv).all(-1)&(values<values.new_tensor([3.,12.,6000.,3000.])).all(-1)&(depth>=-.015).all(-1)&((qq>=limits[:,:,0]-.003)&(qq<=limits[:,:,1]+.003)).all(-1)
    if not bool((peaks[:n,2]>1).any()):raise RuntimeError('Ground contact stream absent')
    valid &= peaks[:,2]>1
    for i,entry in enumerate(saved):
     accepted=bool(valid[i]) and len(added)<a.target
     audits.append(dict(parent_row=int(rows[i]),family_id=int(entry['family_id']),accepted=accepted,initial_valid=bool(initial_valid[i]),peak_linear=float(peaks[i,0]),peak_angular=float(peaks[i,1]),peak_ground_force=float(peaks[i,2]),peak_self_force=float(peaks[i,3]),min_ground_separation=float(depth[i,0]),min_self_separation=float(depth[i,1]),min_geometry_height=float(depth[i,2])))
     if accepted:added.append(entry)
     elif not bool(initial_valid[i]):rejected['initial_invalid']=rejected.get('initial_invalid',0)+1
     elif not bool(valid[i]):rejected['replay_invalid']=rejected.get('replay_invalid',0)+1
    print(f'[dynamic supplement] batch={batch+1} scanned={len(audits)} added={len(added)}/{a.target} rejected={rejected}',flush=True)
   if not added:raise RuntimeError('No valid added states')
   if asset_hashes(X2_ULTRA_USD.parent)!=actual or fingerprints!=(sha256(a.parent),sha256(a.existing)):raise RuntimeError('Inputs changed')
   metadata=dict(prior['metadata']);metadata.pop('checkpoint',None);metadata.pop('checkpoint_sha256',None)
   metadata.update(parent_bank=str(a.parent.resolve()),parent_sha256=fingerprints[0],collector_sha256=sha256(__file__),asset_hashes=actual,replay_validated=True,reset_protocol='clear_action_and_observation_history_after_state_write_v1',collection_method='simulated_small_drop_and_impulse_v1',policy_recovery_validated=False,seed=a.seed,original_bank=str(a.existing.resolve()),original_bank_sha256=fingerprints[1],original_metadata=prior['metadata'],replay_physics_dt=float(cfg.sim.dt),replay_seconds=1.,replay_audit=audits)
   save(a.output,oldrows+added,robot.joint_names,metadata)
   report=dict(complete=True,original=len(oldrows),added=len(added),total=len(oldrows)+len(added),families=len(set(int(x['family_id']) for x in oldrows+added)),rejected=rejected,scanned=len(audits),train_only=True,policy_recovery_validated=False,initial_linear_range=[float(min(np.linalg.norm(x['root_velocity'][:3]) for x in added)),float(max(np.linalg.norm(x['root_velocity'][:3]) for x in added))],initial_angular_range=[float(min(np.linalg.norm(x['root_velocity'][3:]) for x in added)),float(max(np.linalg.norm(x['root_velocity'][3:]) for x in added))],audit=audits)
   a.output.with_suffix('.report.json').write_text(json.dumps(report,indent=2));print('[dynamic supplement] COMPLETE',json.dumps({k:v for k,v in report.items() if k!='audit'}),flush=True)
  finally:sim.clear_instance()

if __name__=='__main__':
 with torch.inference_mode():main()
