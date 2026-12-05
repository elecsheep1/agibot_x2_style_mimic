"""Smooth the repair displacement over the whole clip, then reproject geometry.
Retains the original motion's timing; never overwrites v1/v3 or training manifests.
"""
from pathlib import Path
import json,os,subprocess,sys
import numpy as np,mujoco
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'));from retarget.convert_umr_x2_reference import convert
BASE=ROOT/'data/motions/lafan_standingandrecovery';OLD=BASE/'support_twist_v3';OUT=BASE/'support_twist_v4';OUT.mkdir(exist_ok=True)
env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MUJOCO_GL='egl')

def metrics(m,q):
 d=mujoco.MjData(m);feet=[m.body(s+'_ankle_roll_link').id for s in ['left','right']];p=[];yaw=[]
 for pose in q:
  d.qpos[:]=pose;mujoco.mj_forward(m,d);p.append(d.xpos[feet].copy());yaw.append([np.arctan2(d.xmat[b].reshape(3,3)[1,0],d.xmat[b].reshape(3,3)[0,0]) for b in feet])
 p=np.array(p);yaw=np.unwrap(yaw,axis=0)
 return dict(max_joint_step_rad=float(abs(np.diff(q[:,7:],axis=0)).max()),joint_acc_rms=float(np.sqrt(np.mean((np.diff(q[:,7:],n=2,axis=0)*2500)**2))),foot_acc_p99_m_s2=float(np.percentile(np.linalg.norm(np.diff(p,n=2,axis=0)*2500,axis=-1),99)),foot_yaw_step_max_deg=float(np.degrees(abs(np.diff(yaw,axis=0))).max()))

def main():
 manifest=json.load(open(OLD/'motions.json'));reports=[]
 for item in manifest['motions']:
  rid=item['review_id']
  if rid not in [1,8,10,11,12,27,33]:item['file']='../'+Path(item['file']).name;continue
  folder=next((BASE/'work').glob(f'clip{rid:02d}_*'));original=np.load(folder/'final50/repaired50.npz',allow_pickle=True)['qpos'].astype(float);source=OLD/f'clip{rid:02d}_geometry.npz'
  with np.load(source,allow_pickle=True) as z:a={k:z[k].copy() for k in z.files}
  q=a['qpos'].astype(float);assert len(q)==len(original)
  corrected=q.copy();displacement=q-original
  corrected[:,:3]=original[:,:3]+gaussian_filter1d(displacement[:,:3],4.,axis=0,mode='nearest')
  corrected[:,7:]=original[:,7:]+gaussian_filter1d(displacement[:,7:],4.,axis=0,mode='nearest')
  # Smooth only the root rotation correction on SO(3), keeping baseline tilt/motion.
  base_r=Rotation.from_quat(original[:,[4,5,6,3]]);new_r=Rotation.from_quat(q[:,[4,5,6,3]]);rv=(new_r*base_r.inv()).as_rotvec();rr=Rotation.from_rotvec(gaussian_filter1d(rv,4.,axis=0,mode='nearest'))*base_r;corrected[:,3:7]=rr.as_quat()[:,[3,0,1,2]]
  a['qpos']=corrected.astype(np.float32);a['temporal_support_repair']=np.array('whole_sequence_80ms_repair_displacement_smoothing_then_temporal_collision_projection');smooth=OUT/f'clip{rid:02d}_smooth.npz';np.savez_compressed(smooth,**a);repaired=OUT/f'clip{rid:02d}_geometry.npz'
  if not repaired.exists():
   with open(OUT/f'clip{rid:02d}_geometry.log','w') as log:r=subprocess.run([sys.executable,str(ROOT/'scripts/retarget/project_lafan_temporal_geometry.py'),'--input',str(smooth),'--output',str(repaired)],env=env,stdout=log,stderr=subprocess.STDOUT)
   if r.returncode:raise RuntimeError(f'Projection failed {rid}; inspect log')
  with np.load(repaired,allow_pickle=True) as z:finalq=z['qpos'];m=mujoco.MjModel.from_xml_path(str(z['robot_xml'].item()))
  final=OUT/Path(item['file']).name;np.savez_compressed(final,**convert(repaired,50));item['file']=final.name
  qa=OUT/f'qa{rid:02d}'
  if not qa.exists():
   with open(OUT/f'qa{rid:02d}.log','w') as log:subprocess.run([sys.executable,str(ROOT/'scripts/checks/check_x2_retarget.py'),'--motion',str(final),'--output-dir',str(qa)],env=env,stdout=log,stderr=subprocess.STDOUT)
  result=json.load(open(qa/'summary.json'))[0];errors=[e for e in result['events'] if e['severity']=='error'];record=dict(id=rid,baseline=metrics(m,original),v3=metrics(m,q),v4=metrics(m,finalq),hard_errors=errors);reports.append(record);print(json.dumps(record),flush=True);(OUT/'comparison.json').write_text(json.dumps(reports,indent=2))
  if errors:raise RuntimeError(f'Hard errors in {rid}')
 (OUT/'motions.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
