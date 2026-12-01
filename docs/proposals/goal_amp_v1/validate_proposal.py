import sys,types,importlib.util,json,ast,math
from pathlib import Path
import numpy as np,torch
root=Path(__file__).resolve().parents[3];src=root/'source/x2_style_mimic/x2_style_mimic';prop=root/'docs/proposals/goal_amp_v1';sys.path.insert(0,str(root/'scripts'))
for n in ['x2_style_mimic','x2_style_mimic.utils','x2_style_mimic.algorithms','x2_style_mimic.algorithms.amp','x2_style_mimic.tasks','x2_style_mimic.tasks.manager_based','x2_style_mimic.tasks.manager_based.x2_style_mimic','x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp']:
 m=types.ModuleType(n);m.__path__=[];sys.modules[n]=m
prefix='x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp';ap='x2_style_mimic.algorithms.amp'
def load(n,p):
 spec=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(spec);sys.modules[n]=m;spec.loader.exec_module(m);return m
load('x2_style_mimic.utils.rotation',src/'utils/rotation.py');load(prefix+'.amp',src/'tasks/manager_based/x2_style_mimic/mdp/amp.py');load(prefix+'.motion_dataset',src/'tasks/manager_based/x2_style_mimic/mdp/motion_dataset.py');load(ap+'.style_rewards',src/'algorithms/amp/style_rewards.py');load(ap+'.discriminator',src/'algorithms/amp/discriminator.py');poolmod=load(ap+'.phase_reference',prop/'phase_reference.py');discmod=load(ap+'.conditional_discriminator',prop/'conditional_discriminator.py')
from common.x2_motion_utils import policy_joint_names
c=dict(manifest_file=str(root/'data/motions/prone_getup2/motions.json'),robot_joint_names=policy_joint_names()+['head_yaw_joint','head_pitch_joint'],joint_names=policy_joint_names(),step_dt=.02,num_steps=5,reference_phase=dict(height=.58,root_tilt_deg=25.,torso_tilt_deg=25.))
pool=poolmod.PhaseReference(c,'cpu');print('REFERENCE COUNTS',json.dumps(pool.report));p=torch.cat([pool.sample(i,8) for i in (0,1)]);mode=torch.tensor([0]*8+[1]*8);assert p.shape==(16,5,175);assert torch.isfinite(p).all()
d=discmod.GoalAMPDiscriminator(reference_states=p.flatten(0,1),num_steps=5);loss=d.update(p,p+.01*torch.randn_like(p),mode);assert all(math.isfinite(v) for v in loss.values());assert d.network[0].in_features==877;print('CONDITIONAL D PASS',loss)
# Execute pure state-machine class directly; simulator-specific helpers are not imported.
tree=ast.parse((prop/'goal_mode.py').read_text());cl=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='GoalModeState');scope=dict(torch=torch,math=math,RECOVERY=0,STANDING=1);exec(compile(ast.Module(body=[cl],type_ignores=[]),'goal_state','exec'),scope);S=scope['GoalModeState'];s=S(2,'cpu');cfg=dict(enter_height=.58,exit_height=.45,enter_tilt_deg=25.,exit_tilt_deg=55.,enter_duration_s=.2,exit_duration_s=.3,enter_speed=.5,enter_spin=.8,min_progress=.02)
h=torch.tensor([.64,.1]);up=torch.ones(2);feet=torch.ones(2,dtype=torch.bool);zero=torch.zeros(2)
for _ in range(9):s.update(h,up,up,feet,zero,zero,.02,cfg)
assert s.mode.tolist()==[0,0]
s.update(h,up,up,feet,zero,zero,.02,cfg);assert s.mode.tolist()==[1,0];assert s.reward_mode.tolist()==[0,0]
s.update(h,up,up,feet,zero,zero,.02,cfg);assert s.reward_mode.tolist()==[1,0]
h[0]=.3
for _ in range(15):s.update(h,up,up,feet,zero,zero,.02,cfg)
assert s.mode.tolist()==[0,0] and s.recovery_age[0]==0
s.next_mode[0]=1;s.reset(torch.tensor([0]),torch.tensor([.64]),torch.tensor([True]));assert s.next_mode[0]==1
print('STATE MACHINE PASS; pre/post snapshots and recovery reset')
# Regression: cross-mode windows are rejected until five same-mode frames.
H=load(ap+'.history',src/'algorithms/amp/history.py').AMPHistory(1,175,5);H.begin(torch.zeros(1,175));m=torch.tensor([[-1,-1,-1,-1,0]]);dones=torch.tensor([False]);valids=[]
for val in [0,0,1,1,1,1,1]:
 _,v=H.advance(torch.zeros(1,175),dones);m[:,:-1]=m[:,1:].clone();m[:,-1]=val;valids.append(bool((v&(m==val).all(-1)).item()))
assert valids==[False,False,False,False,False,False,True];print('MODE WINDOW PASS',valids)
(prop/'validation_summary.json').write_text(json.dumps(dict(reference_windows=pool.report,conditional_discriminator_update=loss,state_machine='pass',cross_mode_windows='pass',simulation='NOT RUN: proposals not installed'),indent=2)+'\n')
