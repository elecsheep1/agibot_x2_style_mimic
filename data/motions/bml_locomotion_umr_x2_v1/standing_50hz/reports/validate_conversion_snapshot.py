from pathlib import Path
import types,sys,importlib.util,json,numpy as np,torch,mujoco
root=Path.cwd();src=root/'source/x2_style_mimic/x2_style_mimic';base=root/'data/motions/bml_locomotion_umr_x2_v1/standing_50hz';sys.path.insert(0,str(root/'scripts'))
# Load real pure-torch source modules without executing the simulator task-registration __init__.
for name in ['x2_style_mimic','x2_style_mimic.utils','x2_style_mimic.tasks','x2_style_mimic.tasks.manager_based','x2_style_mimic.tasks.manager_based.x2_style_mimic','x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp']:
 mod=types.ModuleType(name);mod.__path__=[];sys.modules[name]=mod
prefix='x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp'
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod
rotation=module('x2_style_mimic.utils.rotation',src/'utils/rotation.py')
amp=module(prefix+'.amp',src/'tasks/manager_based/x2_style_mimic/mdp/amp.py');dataset=module(prefix+'.motion_dataset',src/'tasks/manager_based/x2_style_mimic/mdp/motion_dataset.py')
from common.x2_motion_utils import policy_joint_names,load_motion
manifest={'motions':[{'file':f'x2_bml_standing_{i}_umr_50hz.npz','weight':1.} for i in [1,2]]};mp=base/'motions_standing_candidates.json';mp.write_text(json.dumps(manifest,indent=2))
rows=[]
for i in [1,2]:
 p=base/f'x2_bml_standing_{i}_umr_50hz.npz';z=load_motion(p);names=z['joint_names'].tolist();m=mujoco.MjModel.from_xml_path(z['metadata']['mujoco_xml']);d=mujoco.MjData(m);heights=[];tilts=[];fk=[]
 sys.path.insert(0,str(root/'scripts/analysis'));from ground_bml_umr_contact import foot_lows
 for k in range(len(z['time_s'])):
  d.qpos[:3]=z['root_pos_w'][k];d.qpos[3:7]=z['root_quat_xyzw'][k,[3,0,1,2]]
  for j,n in enumerate(names):d.qpos[m.joint(n).qposadr[0]]=z['joint_pos'][k,j]
  mujoco.mj_forward(m,d);heights.append(foot_lows(m,d));fk.append([d.xpos[m.body(n).id].copy() for n in z['body_names']]);tilts.append(np.arccos(np.clip(d.xmat[m.body('pelvis').id].reshape(3,3)[2,2],-1,1)))
 features=amp.AMPReferenceMotion(str(p),policy_joint_names(),'cpu',.02);assert features.states.shape==(149,175);assert torch.isfinite(features.states).all()
 actual=amp.reference_body_velocity(torch.tensor(z['body_pos_w']),torch.tensor(z['body_quat_xyzw']),.02)
 with np.load(p,allow_pickle=False) as a:payload={key:a[key].copy() for key in a.files}
 # Store the exact body velocity convention used by the training loader.
 payload['body_lin_vel_w']=actual[...,:3].numpy();payload['body_ang_vel_w']=actual[...,3:].numpy();np.savez_compressed(p,**payload)
 h=np.array(heights);rows.append({'file':p.name,'frames':149,'dt_s':.02,'duration_s':float(z['time_s'][-1]),'amp_states_shape':list(features.states.shape),'joint_count':len(names),'policy_joint_count':len(policy_joint_names()),'body_count':len(z['body_names']),'fk_position_max_error_m':float(np.abs(np.array(fk)-z['body_pos_w']).max()),'foot_clearance_left_min_max_m':[float(h[:,0].min()),float(h[:,0].max())],'foot_clearance_right_min_max_m':[float(h[:,1].min()),float(h[:,1].max())],'root_tilt_max_deg':float(np.rad2deg(tilts).max()),'root_speed_max_mps':float(np.linalg.norm(z['root_lin_vel_w'],axis=1).max()),'joint_speed_max_rad_s':float(np.abs(z['joint_vel']).max()),'amp_body_linear_speed_max_mps':float(actual[...,:3].norm(dim=-1).max()),'amp_body_angular_speed_max_rad_s':float(actual[...,3:].norm(dim=-1).max()),'status':'schema_and_amp_load_pass_physics_pending'})
 print(json.dumps(rows[-1]),flush=True)
full=dataset.MotionDataset(str(mp),names,policy_joint_names(),'cpu',.02);print('REAL MotionDataset loaded',full.lengths.tolist(),flush=True)
(base/'reports/conversion_validation.json').write_text(json.dumps({'loader':'Actual source AMPReferenceMotion and MotionDataset, task-registration initialization bypassed; CPU','motions':rows},indent=2))
