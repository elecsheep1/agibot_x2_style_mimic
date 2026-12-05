"""Source-aware stance yaw/sole IK; preserve swing feet, whole-body tilt and source arm paths."""
from pathlib import Path
import json,sys,os,subprocess
import numpy as np,mujoco
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d,binary_closing,binary_opening
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
from retarget.convert_umr_x2_reference import convert
from checks.check_x2_retarget import geometry_lowest
OUT=ROOT/'data/motions/lafan_standingandrecovery';DEST=OUT/'support_twist_v3';DEST.mkdir(exist_ok=True)
wrap=lambda a:(a+np.pi)%(2*np.pi)-np.pi

def main():
 sources={r['review_id']:r for r in json.load(open(OUT/'source_playlist.json'))};records=[];entries=json.load(open(OUT/'motions.json'))['motions']
 for item in entries:
  rid=item['review_id'];folder=next((OUT/'work').glob(f'clip{rid:02d}_*'));source=folder/'final50/repaired50.npz'
  with np.load(source,allow_pickle=True) as z:payload={k:z[k].copy() for k in z.files}
  q=payload['qpos'].astype(float);original=q.copy();m=mujoco.MjModel.from_xml_path(str(payload['robot_xml'].item()));d=mujoco.MjData(m)
  if rid not in [1,8,10,11,12,27,33]:
   records.append({**item,'file':'../'+item['file']});continue
  z=np.load(sources[rid]['file']);p=z['positions'];st=np.arange(len(p))/float(z['fps']);tt=np.arange(len(q))/50
  human=np.stack([np.stack([np.interp(tt,st,p[:,j,k]) for k in range(3)],-1) for j in range(p.shape[1])],1)
  feet=[m.body(s+'_ankle_roll_link').id for s in ['left','right']];soles=[np.array([g for g in range(m.ngeom) if m.geom_bodyid[g]==b and m.geom_type[g]==mujoco.mjtGeom.mjGEOM_SPHERE and m.geom_pos[g,2]<-.067]) for b in feet]
  original_feet=[];rootyaw=[]
  for pose in q:
   d.qpos[:]=pose;mujoco.mj_forward(m,d);original_feet.append(d.xpos[feet].copy());rootyaw.append(Rotation.from_quat(pose[[4,5,6,3]]).as_euler('xyz')[2])
  original_feet=np.array(original_feet);contact=[];targetyaw=[]
  for side,(a,b) in enumerate([(3,4),(7,8)]):
   foot=human[:,a];speed=np.linalg.norm(np.gradient(foot[:,:2],axis=0)*50,axis=-1);mask=(foot[:,2]<np.percentile(foot[:,2],10)+.035)&(speed<.65);mask=binary_opening(binary_closing(mask,structure=np.ones(3)),structure=np.ones(3));contact.append(mask)
   v=human[:,b,:2]-foot[:,:2];targetyaw.append(gaussian_filter1d(np.unwrap(np.arctan2(v[:,1],v[:,0])),1))
  contact=np.array(contact).T;targetyaw=np.array(targetyaw).T
  # Heading from the pelvis side axis. Only use heading correction for upright #33.
  side=human[:,1,:2]-human[:,5,:2];hy=np.unwrap(np.arctan2(-side[:,0],side[:,1]));hy-=hy[0]
  rootyaw=np.unwrap(rootyaw);baseyaw=rootyaw.copy();targetroot=baseyaw[0]+hy
  if rid==33:
   for i in range(len(q)):
    delta=wrap(targetroot[i]-baseyaw[i]);r=Rotation.from_euler('z',delta)*Rotation.from_quat(q[i,[4,5,6,3]]);q[i,3:7]=r.as_quat()[[3,0,1,2]]
  # Preserve original foot yaw baseline; reproduce source changes rather than forcing toes forward.
  d.qpos[:]=original[0];mujoco.mj_forward(m,d)
  initialyaw=np.array([np.arctan2(d.xmat[b].reshape(3,3)[1,0],d.xmat[b].reshape(3,3)[0,0]) for b in feet]);targetyaw=targetyaw-targetyaw[0]+initialyaw
  joints=[j for j in range(1,m.njnt) if any(k in m.joint(j).name for k in ('hip','knee','ankle'))];adr=np.array([2]+[int(m.jnt_qposadr[j]) for j in joints]);previous=np.zeros(len(adr));audit=[]
  geoms=[g for g in range(m.ngeom) if m.geom_bodyid[g] and (m.geom_contype[g] or m.geom_conaffinity[g])]
  for i,pose in enumerate(q.copy()):
   if not contact[i].any() or pose[2]<.43:continue
   lo=np.r_[max(.02,pose[2]-.025),np.maximum(m.jnt_range[joints,0],pose[adr[1:]]-.30)];hi=np.r_[pose[2]+.08,np.minimum(m.jnt_range[joints,1],pose[adr[1:]]+.30)]
   for k,j in enumerate(joints,1):
    if m.joint(j).name=='left_hip_roll_joint':lo[k]=max(lo[k],0.)
    if m.joint(j).name=='right_hip_roll_joint':hi[k]=min(hi[k],0.)
   def residual(x):
    d.qpos[:]=pose;d.qpos[adr]=x;mujoco.mj_forward(m,d);terms=[]
    for s,b in enumerate(feet):
     if not contact[i,s]:continue
     gaps=d.geom_xpos[soles[s],2]-m.geom_size[soles[s],0];yaw=np.arctan2(d.xmat[b].reshape(3,3)[1,0],d.xmat[b].reshape(3,3)[0,0]);terms.extend((gaps-.001)/.004);terms.extend((d.xpos[b,:2]-original_feet[i,s,:2])/.025);terms.append(wrap(yaw-targetyaw[i,s])/.06)
    minimum=min(geometry_lowest(m,d,g)[2] for g in geoms)-float(np.asarray(payload['ground_z']).reshape(-1)[0]);terms.append(min(minimum-.002,0)/.001)
    terms.extend((x-pose[adr])/.3);terms.extend(((x-pose[adr])-previous)/.15);return np.array(terms)
   fit=least_squares(residual,np.clip(pose[adr]+previous,lo+1e-8,hi-1e-8),bounds=(lo,hi),max_nfev=50,diff_step=1e-3)
   q[i,adr]=fit.x;previous=fit.x-pose[adr];audit.append(dict(frame=i,contact=contact[i].tolist(),cost=float(fit.cost)))
  if rid==12:
   # Refit right arm directions with anatomical segment lengths; retain low support phase.
   ids=[m.joint('right_'+n+'_joint').id for n in ['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow']];cols=np.array([int(m.jnt_qposadr[j]) for j in ids]);bs=[m.body('right_'+n+'_link').id for n in ['shoulder_pitch','elbow','wrist_roll']];prior=q[0,cols].copy()
   for i,pose in enumerate(q.copy()):
    if pose[2]<.32:continue
    d.qpos[:]=pose;mujoco.mj_forward(m,d);anchor=d.xpos[bs[0]].copy();l1=np.linalg.norm(d.xpos[bs[1]]-anchor);l2=np.linalg.norm(d.xpos[bs[2]]-d.xpos[bs[1]]);upper=human[i,20]-human[i,19];lower=human[i,21]-human[i,20];te=anchor+upper/max(np.linalg.norm(upper),1e-6)*l1;tw=te+lower/max(np.linalg.norm(lower),1e-6)*l2
    def arm(x):
     d.qpos[:]=pose;d.qpos[cols]=x;mujoco.mj_forward(m,d);return np.r_[(d.xpos[bs[1]]-te)/.03,(d.xpos[bs[2]]-tw)/.03,(x-pose[cols])/.7,(x-prior)/.3]
    fit=least_squares(arm,np.clip(prior,m.jnt_range[ids,0]+1e-6,m.jnt_range[ids,1]-1e-6),bounds=(m.jnt_range[ids,0]+1e-6,m.jnt_range[ids,1]-1e-6),max_nfev=50,diff_step=1e-3);q[i,cols]=fit.x;prior=fit.x
  payload['qpos']=q.astype(np.float32);payload['source_support_contact']=contact;dest=DEST/f'clip{rid:02d}_support.npz';np.savez_compressed(dest,**payload)
  record=dict(id=rid,contact_frames=contact.sum(0).tolist(),max_joint_change=float(abs(q[:,7:]-original[:,7:]).max()),root_height_change=float(abs(q[:,2]-original[:,2]).max()));(DEST/f'clip{rid:02d}_repair.json').write_text(json.dumps(dict(summary=record,frames=audit),indent=2));print('REPAIRED',record,flush=True)
  records.append(dict(item))
 (DEST/'working_manifest.json').write_text(json.dumps(dict(motions=records),indent=2))
if __name__=='__main__':main()
