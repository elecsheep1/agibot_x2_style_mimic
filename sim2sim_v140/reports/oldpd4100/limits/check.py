"""Run from sim2sim_v140. Decompose constraint torques at the beginning of each step."""
import sys,json,csv,numpy as np
from pathlib import Path
sys.path.insert(0,'scripts')
from sim2sim_native_pd_candidate import NativePdRobot,load_candidate_model,app
mj=app.mujoco
meta=app.load_bundle(app.ROOT/'policies/oldpd4100')
m=load_candidate_model(app.DEFAULT_MODEL)
r=NativePdRobot(m,meta)
d=mj.MjData(m)
l,h=np.array(meta['position_limits']).T
out=Path(__file__).parent
f=open(out/'events.csv','w')
w=csv.writer(f)
w.writerow('id time_s joint excess_deg ground_N self_N ground_Nm self_Nm limit_Nm motor_Nm contacts'.split())
def project(mask,j):
 v=np.zeros(m.nv)
 mj.mj_mulJacTVec(m,d,v,np.where(mask,d.efc_force,0.))
 return v[r.vids[j]]
for i in range(8):
 t=json.load(open(f'reports/oldpd4100/m{i}.json'))['traces']
 r.reset_state(d,*app.initial_state(app.argparse.Namespace(init='motion',motion_id=i,frame=0),meta))
 events=[]
 for k in range(250):
  r.target[:]=t[k]['joint_target']
  for step in range(10):
   q=d.qpos[r.qids];x=q-q.clip(l,h)
   r.apply_pd(d);mj.mj_step(m,d)
   for j in np.where(abs(x)>1e-7)[0]:
    name=meta['joint_names'][j]
    if 'elbow' not in name and 'wrist' not in name:continue
    sign=np.sign(x[j]);typ=d.efc_type;contact=typ>=int(mj.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
    ground=np.zeros_like(contact);forces=[{},{}]
    for ic,c in enumerate(d.contact):
     a,b=m.geom_bodyid[[c.geom1,c.geom2]]
     own=int(a!=0 and b!=0)
     mask=contact & (d.efc_id==ic)
     if not own:ground|=mask
     if abs(project(mask,j))<1e-7:continue
     force=np.zeros(6);mj.mj_contactForce(m,d,ic,force)
     pair=m.body(a).name+'-'+m.body(b).name
     forces[own][pair]=forces[own].get(pair,0)+c.frame.reshape(3,3).T@force[:3]
    torques=[sign*project(mask,j) for mask in (ground,contact&~ground,typ==int(mj.mjtConstraint.mjCNSTR_LIMIT_JOINT))]
    row=[i,round(d.time-.002,3),name,abs(np.rad2deg(x[j])),*[sum(np.linalg.norm(v) for v in g.values()) for g in forces],*torques,sign*d.actuator_force[r.actuators[j]],' '.join(p for g in forces for p in g)]
    w.writerow(row);events.append(row)
  mj.mj_forward(m,d)
  assert np.max(abs(d.qpos[r.qids]-t[k]['joint_pos']))<1e-5
 b=max(events,key=lambda a:a[3]);print(i,b[1],b[2],np.round(b[3:10],2),b[-1])
