"""50Hz temporal refinement with collision reprojection and FK regeneration."""
from pathlib import Path
import json,sys,os,subprocess,shutil
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'));from retarget.convert_umr_x2_reference import convert
OUT=ROOT/'data/motions/lafan_standingandrecovery';UMR=Path('/home/panda/robotics_ws/retarget/UMR')
env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MUJOCO_GL='egl')
def run(cmd,log,allowed=(0,)):
 with open(log,'w') as f:r=subprocess.run([str(x) for x in cmd],env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
 if r.returncode not in allowed:raise RuntimeError(str(log))
 return r.returncode

def main():
 report=[]
 for item in json.loads((OUT/'source_playlist.json').read_text()):
  name=f"clip{item['review_id']:02d}_{item['name']}";folder=OUT/'work'/name;work=folder/'final50';work.mkdir(exist_ok=True);source=folder/'refined/repaired.npz'
  if not source.exists():raise FileNotFoundError(source)
  with np.load(source,allow_pickle=True) as z:a={k:z[k].copy() for k in z.files}
  q=a['qpos'].astype(float);fps=float(np.asarray(a['fps']).reshape(-1)[0]);t=np.arange(len(q))/fps;tt=np.arange(int(np.floor(t[-1]*50+1e-6))+1)/50
  raw=np.column_stack([np.interp(tt,t,q[:,j]) for j in range(q.shape[1])]);raw[:,3:7]=Slerp(t,Rotation.from_quat(q[:,[4,5,6,3]]))(tt).as_quat()[:,[3,0,1,2]]
  fixed=raw.copy();fixed[:,7:]=gaussian_filter1d(raw[:,7:],.075*50,axis=0,mode='nearest');fixed[:,:3]=gaussian_filter1d(raw[:,:3],.045*50,axis=0,mode='nearest')
  rot=raw[:,3:7].copy()
  for i in range(1,len(rot)):
   if np.dot(rot[i],rot[i-1])<0:rot[i]*=-1
  rot=gaussian_filter1d(rot,.06*50,axis=0,mode='nearest');fixed[:,3:7]=rot/np.linalg.norm(rot,axis=1,keepdims=True)
  a['qpos']=fixed.astype(np.float32);a['fps']=np.array([50.],np.float32);a['frame_ids']=tt*fps;a['temporal_refinement']=np.array('joint_gaussian_75ms_root_xyz45ms_quaternion60ms_then_collision_reprojection')
  smooth=work/'smooth50.npz'
  if not smooth.exists():np.savez_compressed(smooth,**a)
  repaired=work/'repaired50.npz'
  if not repaired.exists():
   code=run([sys.executable,UMR/'scripts/repair_x2_reference_collisions.py','--input',smooth,'--output',repaired],work/'repair50.log',allowed=(0,1))
   if code:
    local=work/'local50.npz'
    if not local.exists():run([sys.executable,ROOT/'scripts/retarget/repair_lafan_push_local.py',smooth,local],work/'local50.log')
    # Test nonlinear result directly; do not rerun unstable linear correction on a valid pose.
    code=run([sys.executable,ROOT/'scripts/checks/check_x2_retarget.py','--motion',local,'--output-dir',work/'local50_qa'],work/'local50_qa.log',allowed=(0,1))
    if code:raise RuntimeError('Unresolved geometric errors: '+str(work/'local50_qa'))
    shutil.copy2(local,repaired)
  target=OUT/('x2_'+name+'_umr_50hz.npz');backup=folder/'converted_before_final50.npz'
  if not backup.exists() and target.exists():shutil.copy2(target,backup)
  payload=convert(repaired,50);np.savez_compressed(target,**payload)
  qa=work/'qa';code=run([sys.executable,ROOT/'scripts/checks/check_x2_retarget.py','--motion',target,'--output-dir',qa],work/'qa.log',allowed=(0,1))
  r=json.loads((qa/'summary.json').read_text())[0];errors=[e for e in r['events'] if e['severity']=='error'];warnings=[e for e in r['events'] if e['severity']=='warning']
  record=dict(review_id=item['review_id'],file=target.name,mode=item['mode'],frames=len(payload['time_s']),fps=50.,status=r['status'],hard_errors=len(errors),warnings=len(warnings),max_joint_smoothing_change=float(abs(fixed[:,7:]-raw[:,7:]).max()),qa=str(qa/'report.md'))
  report.append(record);(OUT/'quality_report.json').write_text(json.dumps(report,indent=2));print('FINAL',record,flush=True)
 if any(r['hard_errors'] for r in report):raise RuntimeError('Final QA has hard errors')
 (OUT/'motions.json').write_text(json.dumps(dict(motions=[dict(file=r['file'],mode=r['mode'],weight=1.,review_id=r['review_id']) for r in report]),indent=2))
if __name__=='__main__':main()
