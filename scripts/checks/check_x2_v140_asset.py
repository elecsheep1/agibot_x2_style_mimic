"""GPU PhysX audit of the independent v1.4 asset; no old references or banks used."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--report',type=Path,default=Path('logs/migration_v140/asset_check.json'))
p.add_argument('--fk-manifest',type=Path,default=None)
AppLauncher.add_app_launcher_args(p);a=p.parse_args();app=AppLauncher(a).app
try:
 import torch
 from pxr import UsdGeom
 from isaaclab.sim import SimulationContext, SimulationCfg
 from isaaclab.scene import InteractiveScene
 from isaaclab_physx.physics.physx_manager_cfg import PhysxCfg
 from x2_style_mimic.assets.x2_ultra_v140_cfg import X2_ULTRA_V140_USD
 from x2_style_mimic.tasks.manager_based.x2_style_mimic.x2_v140_getup_env_cfg import GetUpSceneCfg
 from x2_style_mimic.tasks.manager_based.x2_style_mimic.joint_names import POLICY_JOINT_NAMES
 from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.amp import AMP_KEY_BODY_NAMES
 from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.getup import _write_reference_state
 with torch.inference_mode():
  sim=SimulationContext(SimulationCfg(dt=.002,device=a.device,physics=PhysxCfg(solver_type=0)))
  scene=InteractiveScene(GetUpSceneCfg(num_envs=16,env_spacing=3.));sim.reset();robot=scene['robot'];sensor=scene.sensors['self_contact'];n=16
  assert set(robot.joint_names)==set(POLICY_JOINT_NAMES)|{'head_yaw_joint','head_pitch_joint'}
  assert set(AMP_KEY_BODY_NAMES)<=set(robot.body_names)
  assert robot.body_names[0]=='pelvis',robot.body_names
  report=dict(complete=False,asset=str(X2_ULTRA_V140_USD),joints=list(robot.joint_names),bodies=list(robot.body_names),cases=[])
  ids=torch.arange(n,device=sim.device);nj=len(robot.joint_names);limits=robot.data.joint_pos_limits.torch[0]
  cases=[('zero',torch.zeros(nj,device=sim.device)),('default',robot.data.default_joint_pos.torch[0].clone())]
  for j,name in enumerate(robot.joint_names):
   for value in torch.linspace(float(limits[j,0]),float(limits[j,1]),7,device=sim.device):
    q=torch.zeros(nj,device=sim.device);q[j]=value;cases.append((f'{name}={float(value):.5f}',q))
  for start in range(0,len(cases),n):
   batch=cases[start:start+n];q=torch.stack([batch[min(e,len(batch)-1)][1] for e in range(n)])
   pose=torch.zeros(n,7,device=sim.device);pose[:,:3]=scene.env_origins;pose[:,2]+=3.;pose[:,6]=1.
   scene.reset();_write_reference_state(None,ids,robot,pose,torch.zeros(n,6,device=sim.device),q,torch.zeros_like(q));robot.set_joint_position_target(q);sim.forward();scene.update(.002)
   sensor.begin_control_window();scene.write_data_to_sim();sim.step(render=False);scene.update(.002);sensor.end_control_window()
   for e,(label,_) in enumerate(batch):
    hits=[]
    for k in (sensor.peak_force[e]>1.).nonzero().flatten().tolist():
     hits.append(dict(a=sensor.body_names[int(sensor._i[k])],b=sensor.body_names[int(sensor._j[k])],force_n=float(sensor.peak_force[e,k])))
    report['cases'].append(dict(label=label,contacts=hits,max_joint_displacement_rad=float((robot.data.joint_pos.torch[e]-q[e]).abs().max())))
   print('checked',len(report['cases']),flush=True)
  if a.fk_manifest is not None:
   import numpy as np
   from common.x2_motion_utils import load_motion
   report['fk_checks']=[]
   for entry in json.loads(a.fk_manifest.read_text())['motions']:
    path=(a.fk_manifest.parent/entry['file']).resolve();z=load_motion(path);frames=np.linspace(0,len(z['time_s'])-1,n).astype(int)
    order=[z['joint_names'].tolist().index(name) for name in robot.joint_names]
    q=torch.as_tensor(z['joint_pos'][frames][:,order],device=sim.device)
    pose=torch.as_tensor(np.c_[z['root_pos_w'][frames],z['root_quat_xyzw'][frames]],device=sim.device).clone();pose[:,:3]+=scene.env_origins;pose[:,2]+=3.
    _write_reference_state(None,ids,robot,pose,torch.zeros(n,6,device=sim.device),q,torch.zeros_like(q));sim.forward();scene.update(.002)
    body_ids=[robot.body_names.index(name) for name in z['body_names']]
    actual=robot.data.body_link_pose_w.torch[:,body_ids].clone();actual[:,:,:3]-=scene.env_origins[:,None];actual[:,:,2]-=3.
    expected=torch.as_tensor(z['body_pos_w'][frames],device=sim.device);expected_q=torch.as_tensor(z['body_quat_xyzw'][frames],device=sim.device)
    pos=float((actual[:,:,:3]-expected).norm(dim=-1).max());angle=float(2*torch.acos((actual[:,:,3:7]*expected_q).sum(-1).abs().clamp(max=1.)).max())
    report['fk_checks'].append(dict(file=entry['file'],max_position_error_m=pos,max_rotation_error_rad=angle))
   report['fk_passed']=all(x['max_position_error_m']<.001 and x['max_rotation_error_rad']<.003 for x in report['fk_checks'])
  report['complete']=True;report['contact_report']='air probes; forces are one-substep penetration responses, not equilibrium loads'
  a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2)+'\n')
  print('RESULT',str(a.report),json.dumps(report['cases'][:2]),flush=True)
  sim.clear_instance()
finally:app.close()
