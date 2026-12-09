"""Replay both bank schemas against installed contact proxies; never rewrite input banks."""
from pathlib import Path
import argparse,copy,itertools,json,sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.fallen_bank import asset_hashes,sha256,load_bank

class ActiveGeometry:
 def __init__(self,stage,names,device):
  from pxr import Usd,UsdGeom,UsdPhysics,Gf
  cache=UsdGeom.XformCache();paths={};values=[];indexes=[]
  for prim in stage.Traverse():
   if '/env_0/Robot/' in str(prim.GetPath()) and prim.HasAPI(UsdPhysics.RigidBodyAPI):paths[prim.GetName()]=str(prim.GetPath())
  self.paths=[paths[n] for n in names]
  for prim in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
   if '/env_0/Robot/' not in str(prim.GetPath()) or not prim.HasAPI(UsdPhysics.CollisionAPI):continue
   if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():continue
   parent=prim
   while parent and not parent.HasAPI(UsdPhysics.RigidBodyAPI):parent=parent.GetParent()
   if not parent or parent.GetName() not in names:raise ValueError('Unresolved collision owner')
   if prim.IsA(UsdGeom.Mesh):
    from scipy.spatial import ConvexHull
    points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
    if len(points)>8:points=points[ConvexHull(points).vertices]
   elif prim.IsA(UsdGeom.Cube):
    half=float(UsdGeom.Cube(prim).GetSizeAttr().Get())/2;points=[Gf.Vec3f(*p) for p in itertools.product((-half,half),repeat=3)]
   else:
    extent=UsdGeom.Boundable(prim).GetExtentAttr().Get()
    if extent is None:raise ValueError('Missing geometry extent: '+str(prim.GetPath()))
    points=[Gf.Vec3f(*p) for p in itertools.product(*zip(extent[0],extent[1]))]
   matrix=cache.GetLocalToWorldTransform(prim)*cache.GetLocalToWorldTransform(parent).GetInverse()
   values.extend([list(matrix.Transform(Gf.Vec3d(*map(float,p)))) for p in points]);indexes.extend([names.index(parent.GetName())]*len(points))
  if not values:raise ValueError('No active collision geometry')
  self.points=torch.tensor(values,device=device);self.indexes=torch.tensor(indexes,device=device)

 def minimum_z(self,robot):
  from checks.build_fallen_state_bank import rotate
  pose=robot.data.body_link_pose_w.torch;minimum=torch.full((len(pose),),float('inf'),device=pose.device)
  for start in range(0,len(self.points),4096):
   points=self.points[start:start+4096];body=pose[:,self.indexes[start:start+4096]]
   world=rotate(body[...,3:7],points[None].expand(len(pose),-1,-1))+body[...,:3]
   minimum=torch.minimum(minimum,world[...,2].amin(1))
  return minimum


def main():
 from isaaclab_tasks.utils import add_launcher_args,launch_simulation,resolve_task_config,setup_preset_cli
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',type=Path,required=True);p.add_argument('--recovery',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--num-envs',type=int,default=64);p.add_argument('--seconds',type=float,default=1.);p.add_argument('--probe-parent-rows',type=int,default=0);p.add_argument('--resettle-seconds',type=float,default=0.)
 required=[a for a in p._actions if a.required]
 for a in required:a.required=False
 try:add_launcher_args(p)
 finally:
  for a in required:a.required=True
 a,rest=setup_preset_cli(p);sys.argv=[sys.argv[0]]+rest
 if a.output_dir.exists():p.error('Output directory exists')
 if a.seconds<1 or a.num_envs<1:p.error('At least 1 second and 1 environment required')
 parent=load_bank(a.parent)
 with np.load(a.recovery,allow_pickle=False) as z:recovery={k:z[k].copy() for k in z.files if k!='metadata_json'};rmeta=json.loads(z['metadata_json'].item())
 if rmeta['parent_sha256']!=sha256(a.parent):raise ValueError('Recovery source-parent mismatch')
 import x2_style_mimic.tasks
 from x2_style_mimic.assets.x2_ultra_v140_cfg import X2_ULTRA_V140_USD as X2_ULTRA_USD
 root=X2_ULTRA_USD.parent;actual=asset_hashes(root);old=parent['metadata']['asset_hashes']
 provenance=json.loads((root/'contact_proxy.json').read_text())
 if provenance['source_sha256']!=sha256(root/'x2_ultra_v140.usda'):raise ValueError('Proxy source changed')
 if any(actual.get(k)!=v for k,v in old.items()):raise ValueError('Original asset payload changed')
 cfg,_=resolve_task_config('X2-V140-Prone-MultiMotion-v0','');cfg.scene.num_envs=a.num_envs
 if a.device:cfg.sim.device=a.device
 from isaaclab.sensors import SensorBaseCfg
 for key,value in list(vars(cfg.scene).items()):
  if isinstance(value,SensorBaseCfg):setattr(cfg.scene,key,None)
 a.output_dir.mkdir(parents=True)
 report=dict(complete=False,asset_hashes=actual,parent_source_sha256=sha256(a.parent),recovery_source_sha256=sha256(a.recovery),seconds=a.seconds,resettle_seconds=a.resettle_seconds,physics_dt=float(cfg.sim.dt),control='free root; optional passive resettle then actual velocity capture for parent; optional ground-clearance lift with unchanged velocity for recovery; PD replay; zero assist; all substeps checked',criteria=dict(settled_linear=.10,settled_angular=.30,settled_joint_rms=.30,settled_root_height=.35,settled_self_force=150.,captured_joint_velocity='named v1.4 limits + 1e-4',max_linear=3.,max_angular=12.,max_ground_force=6000.,max_penetration=.015,joint_tolerance=.003),banks={})
 reportpath=a.output_dir/'report.json'
 with launch_simulation(cfg,a):
  import isaaclab.sim as sim_utils
  from isaaclab.scene import InteractiveScene
  from checks.build_fallen_state_bank import Contacts
  from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.getup import _write_reference_state
  sim=sim_utils.SimulationContext(cfg.sim);scene=InteractiveScene(cfg.scene);sim.reset();robot=scene['robot'];geo=ActiveGeometry(sim.stage,list(robot.body_names),sim.device);contacts=Contacts(geo,a.num_envs,float(cfg.sim.dt),sim.device,1048576)
  try:
   selected={}; regenerated={'parent':{},'recovery':{}}; stiffness=robot.data.joint_stiffness.torch.clone(); damping=robot.data.joint_damping.torch.clone()
   for label,data in ([('parent',parent)] if a.probe_parent_rows else [('parent',parent),('recovery',recovery)]):
    count_all=min(len(data['root_pose']),a.probe_parent_rows) if a.probe_parent_rows else len(data['root_pose']);order=[data['joint_names'].tolist().index(n) for n in robot.joint_names];tested=[];kept=[];limits=robot.data.joint_pos_limits.torch;caps=json.loads((root/'joint_limits.json').read_text());velocity_caps=torch.tensor([caps[n]['velocity'] for n in robot.joint_names],device=sim.device);ids=torch.arange(a.num_envs,device=sim.device)
    for start in range(0,count_all,a.num_envs):
     count=min(a.num_envs,count_all-start);rows=np.minimum(np.arange(a.num_envs)+start,count_all-1)
     def tensor(k):return torch.as_tensor(data[k][rows],device=sim.device,dtype=torch.float32)
     pose=tensor('root_pose');pose[:,:2]=0.;pose[:,:3]+=scene.env_origins;velocity=tensor('root_velocity');q=tensor('joint_pos')[:,order];qd=tensor('joint_vel')[:,order]
     _write_reference_state(None,ids,robot,pose,velocity,q,qd);sim.forward();scene.update(cfg.sim.dt)
     if label=='parent' and a.resettle_seconds>0:
      # Regenerate under the new geometry, never merely relabel the old hashes.
      lift=(.003-(geo.minimum_z(robot)-scene.env_origins[:,2])).clamp_min(0.)
      pose[:,2]+=lift
      _write_reference_state(None,ids,robot,pose,torch.zeros_like(velocity),q,torch.zeros_like(qd))
      robot.write_joint_stiffness_to_sim_index(stiffness=torch.zeros_like(stiffness))
      robot.write_joint_damping_to_sim_index(damping=torch.ones_like(damping))
      for _ in range(round(a.resettle_seconds/cfg.sim.dt)):
       scene.write_data_to_sim();sim.step(render=False);scene.update(cfg.sim.dt)
      pose=robot.data.root_link_pose_w.torch.clone();velocity=robot.data.root_link_vel_w.torch.clone()
      q=robot.data.joint_pos.torch.clone();qd=robot.data.joint_vel.torch.clone()
      gravity=robot.data.projected_gravity_b.torch.clone()
      local=pose.clone();local[:,:3]-=scene.env_origins
      gforce,sforce,gdepth,sdepth=contacts.metrics()
      capture_quality=torch.stack((gforce,sforce,gdepth,sdepth,velocity[:,:3].norm(dim=-1),velocity[:,3:].norm(dim=-1),qd.square().mean(-1).sqrt(),torch.zeros_like(gforce),torch.zeros_like(gforce)),-1)
      for j in range(count):
       inverse=np.argsort(order)
       regenerated['parent'][start+j]=dict(root_pose=local[j].cpu().numpy(),root_velocity=velocity[j].cpu().numpy(),joint_pos=q[j,inverse].cpu().numpy(),joint_vel=qd[j,inverse].cpu().numpy(),root_gravity_b=gravity[j].cpu().numpy(),quality=capture_quality[j].cpu().numpy())
      robot.write_joint_stiffness_to_sim_index(stiffness=stiffness)
      robot.write_joint_damping_to_sim_index(damping=damping)
      _write_reference_state(None,ids,robot,pose,velocity,q,qd);sim.forward();scene.update(cfg.sim.dt)
     if label=='recovery' and a.resettle_seconds>0:
      # Dynamic states retain their velocities; only lift enough to clear new geometry.
      lift=(.003-(geo.minimum_z(robot)-scene.env_origins[:,2])).clamp_min(0.)
      pose[:,2]+=lift
      _write_reference_state(None,ids,robot,pose,velocity,q,qd);sim.forward();scene.update(cfg.sim.dt)
      local=pose.clone();local[:,:3]-=scene.env_origins
      for j in range(count):regenerated['recovery'][start+j]=dict(root_pose=local[j].cpu().numpy(),height_lift=float(lift[j]))
     ok=((q>=limits[:,:,0]-.003)&(q<=limits[:,:,1]+.003)&(qd.abs()<=velocity_caps[None]+1e-4)).all(-1)
     if label=='parent' and a.resettle_seconds>0:
      ok &= (velocity[:,:3].norm(dim=-1)<.10)&(velocity[:,3:].norm(dim=-1)<.30)&(qd.square().mean(-1).sqrt()<.30)&(local[:,2]<.35)&(sforce<150.)
     peaks=torch.zeros((a.num_envs,4),device=sim.device);depth=torch.zeros((a.num_envs,3),device=sim.device)
     for _ in range(round(a.seconds/cfg.sim.dt)):
      scene.write_data_to_sim();sim.step(render=False);scene.update(cfg.sim.dt)
      v=robot.data.root_link_vel_w.torch;positions=robot.data.joint_pos.torch;gf,sf,gd,sd=contacts.metrics();z=geo.minimum_z(robot)-scene.env_origins[:,2]
      lin=v[:,:3].norm(dim=-1);ang=v[:,3:].norm(dim=-1);peaks=torch.maximum(peaks,torch.stack((lin,ang,gf,sf),-1));depth=torch.minimum(depth,torch.stack((gd,sd,z),-1))
      ok &= (torch.isfinite(v).all(-1)&torch.isfinite(positions).all(-1)&(lin<3)&(ang<12)&(gf<6000)&(gd>=-.015)&(sd>=-.015)&(z>=-.015)&((positions>=limits[:,:,0]-.003)&(positions<=limits[:,:,1]+.003)).all(-1))
     # A zero force stream cannot validate ground-contact physics.
     if not bool((peaks[:count,2]>1.).any()):raise RuntimeError('Ground contact stream is zero; validation invalid')
     ok &= peaks[:,2]>1.
     if label=='recovery':ok &= torch.tensor([int(x) in selected['parent'] for x in data['parent_row'][rows]],device=sim.device)
     stats=torch.cat((ok[:,None].float(),peaks,depth),-1).cpu().numpy()
     for j,values in enumerate(stats[:count]):
      idx=start+j;row=dict(source_row=idx,accepted=bool(values[0]),peak_linear=float(values[1]),peak_angular=float(values[2]),peak_ground_force=float(values[3]),peak_self_force=float(values[4]),min_ground_separation=float(values[5]),min_self_separation=float(values[6]),min_geometry_height=float(values[7]));tested.append(row)
      if row['accepted']:kept.append(idx)
     print(f'[proxy bank] {label} {start+count}/{count_all} accepted={len(kept)} rejected={start+count-len(kept)}',flush=True)
     print('[proxy ranges]',stats[:count,1:].min(0).tolist(),stats[:count,1:].max(0).tolist(),flush=True)
    selected[label]=set(kept);report['banks'][label]=dict(total=count_all,accepted=len(kept),source_rows=kept,tested_rows=tested);reportpath.write_text(json.dumps(report,indent=2))
   if a.probe_parent_rows:
    report['probe_complete']=True;return
   if asset_hashes(root)!=actual:raise RuntimeError('Asset changed during replay')
   # Preserve original family IDs and train/holdout tags, remap only parent row indices.
   pi=np.array(sorted(selected['parent']),dtype=int);ri=np.array(sorted(selected['recovery']),dtype=int)
   if not len(pi) or not len(ri):raise RuntimeError('No surviving parent/recovery states')
   train=parent['split'][pi]==0;source=parent['source_type'][pi];motion=parent['motion_id'][pi]
   if not all(np.any((source==s)&(parent['split'][pi]==t)) for s in (0,1) for t in (0,1)):raise RuntimeError('Parent coverage lost')
   if not all(np.any(train&(source==0)&(motion==m)) for m in set(parent['motion_id'][parent['source_type']==0])):raise RuntimeError('Near-reference motion coverage lost')
   report['recovery_family_coverage']={'original':len(set(recovery['family_id'].tolist())),'retained':len(set(recovery['family_id'][ri].tolist()))}
   def subset(data,indices):
    n=len(data['root_pose']);return {k:(v[indices] if isinstance(v,np.ndarray) and v.ndim and len(v)==n and k!='joint_names' else v.copy()) for k,v in data.items() if k!='metadata'}
   pd=subset(parent,pi)
   if regenerated['parent']:
    for key in ('root_pose','root_velocity','joint_pos','joint_vel','root_gravity_b','quality'):pd[key]=np.stack([regenerated['parent'][int(i)][key] for i in pi])
   pm=copy.deepcopy(parent['metadata']);pm.update(asset_hashes=actual,contact_proxy_revalidation=dict(source_bank=str(a.parent.resolve()),source_sha256=report['parent_source_sha256'],source_rows=pi.tolist(),report=str(reportpath.resolve()),criteria=report['criteria']));pm['collection_report'].update(complete=True,training_ready=True,revalidated=True)
   from x2_style_mimic.tasks.manager_based.x2_style_mimic.x2_v140_getup_env_cfg import MOTION_MANIFEST
   birth=json.loads(MOTION_MANIFEST.read_text())
   refs=[str((MOTION_MANIFEST.parent/e['file']).resolve()) for e in birth['motions']]
   if len(refs)!=len(pm['reference_files']):raise ValueError('Birth motion identity changed')
   pm['reference_files']=refs;pm['reference_sha256']=[sha256(Path(f)) for f in refs]
   pm['collection_report'].update(count=len(pi),coverage={f'{s}/{t}':int(((pd['source_type']==s)&(pd['split']==t)).sum()) for s in (0,1) for t in (0,1)},near_coverage={f'{m}/{t}':int(((pd['source_type']==0)&(pd['motion_id']==m)&(pd['split']==t)).sum()) for m in sorted(set(pd['motion_id'][pd['source_type']==0].tolist())) for t in (0,1)})
   pd['quality'][:,-2:]=np.array([[report['banks']['parent']['tested_rows'][i]['peak_linear'],report['banks']['parent']['tested_rows'][i]['peak_angular']] for i in pi]);pd['metadata_json']=np.array(json.dumps(pm));pp=a.output_dir/'bank.npz';np.savez_compressed(pp,**pd)
   rd=subset(recovery,ri)
   if regenerated['recovery']:rd['root_pose']=np.stack([regenerated['recovery'][int(i)]['root_pose'] for i in ri])
   remap={int(old):new for new,old in enumerate(pi)};rd['parent_row']=np.array([remap[int(x)] for x in rd['parent_row']],dtype=recovery['parent_row'].dtype);rm=copy.deepcopy(rmeta);rm.update(parent_bank=str(pp.resolve()),parent_sha256=sha256(pp),asset_hashes=actual,replay_validated=True,contact_proxy_revalidation=dict(source_bank=str(a.recovery.resolve()),source_sha256=report['recovery_source_sha256'],source_rows=ri.tolist(),report=str(reportpath.resolve()),criteria=report['criteria']));rd['metadata_json']=np.array(json.dumps(rm));rp=a.output_dir/'train.npz';np.savez_compressed(rp,**rd)
   if sha256(a.parent)!=report['parent_source_sha256'] or sha256(a.recovery)!=report['recovery_source_sha256']:raise RuntimeError('Original bank changed')
   report['regeneration']={'parent_resettle_seconds':a.resettle_seconds,'recovery_height_lifts_m':{str(i):regenerated['recovery'][int(i)]['height_lift'] for i in ri} if regenerated['recovery'] else {}}
   report.update(complete=True,training_ready=True,parent_output=str(pp.resolve()),recovery_output=str(rp.resolve()));print('[proxy bank] COMPLETE',len(pi),len(ri),flush=True)
  finally:
   reportpath.write_text(json.dumps(report,indent=2));sim.clear_instance()

if __name__=='__main__':
 with torch.inference_mode():main()
