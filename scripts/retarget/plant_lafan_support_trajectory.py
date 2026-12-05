"""Whole-trajectory source-contact XY planting with analytic Jacobians.
Optimizes smooth corrections rather than independently locking each frame.
"""
from pathlib import Path
import sys,json,os,subprocess,argparse
import numpy as np,mujoco
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.ndimage import binary_closing,binary_opening
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts'))
from checks.check_x2_retarget import load_input
from retarget.convert_umr_x2_reference import convert
BASE=ROOT/'data/motions/lafan_standingandrecovery';OLD=BASE/'support_twist_v4';OUT=BASE/'support_plant_v5';OUT.mkdir(exist_ok=True)
env=os.environ.copy();env.update(MUJOCO_GL='egl',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')

def runs(mask):
 e=np.diff(np.r_[False,mask,False].astype(int));return list(zip(np.where(e==1)[0],np.where(e==-1)[0]))
def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--only',type=int,nargs='+');parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--strong-plant',action='store_true');args=parser.parse_args()
 output=args.output_dir;output.mkdir(parents=True,exist_ok=True)
 sources={x['review_id']:x for x in json.load(open(BASE/'source_playlist.json'))};manifest=json.load(open(OLD/'motions.json'));report=[]
 selected=[]
 for item in manifest['motions']:
  rid=item['review_id']
  if args.only and rid not in args.only:continue
  selected.append(item)
  src=(OLD/item['file']).resolve();m,q,t,*rest=load_input(src);q=q.astype(float);original=q.copy();d=mujoco.MjData(m);ground=rest[3];n=len(q)
  z=np.load(sources[rid]['file']);p=z['positions'];st=np.arange(len(p))/float(z['fps']);human=np.stack([np.stack([np.interp(t,st,p[:,j,k]) for k in range(3)],-1) for j in range(p.shape[1])],1)
  feet=[m.body(s+'_ankle_roll_link').id for s in ['left','right']];position=[];up=[]
  for pose in q:
   d.qpos[:]=pose;mujoco.mj_forward(m,d);position.append(d.xpos[feet].copy());up.append([d.xmat[b].reshape(3,3)[2,2] for b in feet])
  position=np.array(position);up=np.array(up);weights=np.zeros((n,2));anchors=position[:,:,:2].copy();segments=[]
  for side,j in enumerate([3,7]):
   h=human[:,j,2];speed=np.linalg.norm(np.gradient(human[:,j,:2],axis=0)*50,axis=-1)
   mask=(h<np.percentile(h,10)+(.055 if args.strong_plant else .035))&(speed<.45)&(up[:,side]>.85)&(q[:,2]>(.30 if args.strong_plant else .43));mask=binary_opening(binary_closing(mask,structure=np.ones(3)),structure=np.ones(3))
   for a,b in runs(mask):
    if b-a<7:continue
    anchor=np.median(position[a:b,side,:2],axis=0);anchors[a:b,side]=anchor
    depth=np.minimum(np.arange(b-a)+1,np.arange(b-a,0,-1));w=np.clip(depth/4,0,1);weights[a:b,side]=np.ones(b-a) if args.strong_plant else w*w*(3-2*w);segments.append(dict(side=side,start=int(a),end=int(b)))
  joints=[j for j in range(1,m.njnt) if any(k in m.joint(j).name for k in ['hip','knee','ankle'])];adr=np.r_[0:3,[int(m.jnt_qposadr[j]) for j in joints]];dofs=np.r_[0:3,[int(m.jnt_dofadr[j]) for j in joints]];w=len(adr);size=n*w
  scales=np.r_[np.full(3,.08),np.full(w-3,.35)];metric=sp.diags(1/scales**2)
  D1=sp.diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n));D2=sp.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n))
  regular=(sp.kron(sp.eye(n),metric)+20*sp.kron(D1.T@D1,metric)+300*sp.kron(D2.T@D2,metric)).tocsc()
  for it in range(24 if args.strong_plant else 8):
   rows=[];cols=[];vals=[];res=[]
   for f in range(n):
    d.qpos[:]=q[f];mujoco.mj_forward(m,d)
    for side,body in enumerate(feet):
     if weights[f,side]<=0:continue
     jac=np.zeros((3,m.nv));mujoco.mj_jac(m,d,jac,None,d.xpos[body],body);factor=weights[f,side]/(.0005 if args.strong_plant else .0025)
     for axis in [0,1]:
      row=len(res);res.append((d.xpos[body,axis]-anchors[f,side,axis])*factor);rows.extend([row]*w);cols.extend((f*w+np.arange(w)).tolist());vals.extend((jac[axis,dofs]*factor).tolist())
   if not res:break
   A=sp.coo_matrix((vals,(rows,cols)),shape=(len(res),size)).tocsc();correction=(q[:,adr]-original[:,adr]).reshape(-1);delta=spsolve(A.T@A+regular,-A.T@np.asarray(res)-regular@correction).reshape(n,w)
   q[:,adr]+=np.clip(delta,np.r_[np.full(3,-.02),np.full(w-3,-.08)],np.r_[np.full(3,.02),np.full(w-3,.08)])
   q[:,:3]=np.clip(q[:,:3],original[:,:3]-.15,original[:,:3]+.15)
   for j in joints:
    col=int(m.jnt_qposadr[j]);lo,hi=m.jnt_range[j];name=m.joint(j).name
    if name=='left_hip_roll_joint':lo=max(lo,0.)
    if name=='right_hip_roll_joint':hi=min(hi,0.)
    q[:,col]=np.clip(q[:,col],lo,hi)
  # Standalone raw wrapper with original model and timing, allowing FK regeneration.
  raw=dict(qpos=q.astype(np.float32),fps=np.array([50.]),frame_ids=np.arange(n,dtype=float),robot_xml=np.array(str(rest[-1])),robot_joint_names=np.asarray([m.joint(j).name for j in range(1,m.njnt)]),ground_z=np.array([ground]));rawfile=output/f'clip{rid:02d}_plant.npz';np.savez_compressed(rawfile,**raw)
  projected=output/f'clip{rid:02d}_geometry.npz'
  if not projected.exists():
   with open(output/f'clip{rid:02d}_geometry.log','w') as log:r=subprocess.run([sys.executable,str(ROOT/'scripts/retarget/project_lafan_temporal_geometry.py'),'--input',str(rawfile),'--output',str(projected)],env=env,stdout=log,stderr=subprocess.STDOUT)
   if r.returncode:raise RuntimeError(f'Geometry failed {rid}')
  with np.load(projected,allow_pickle=True) as z:finalq=z['qpos'].copy()
  def measure(poses):
   positions=[]
   for pose in poses:
    d.qpos[:]=pose;mujoco.mj_forward(m,d);positions.append(d.xpos[feet,:2].copy())
   positions=np.array(positions);values=[];travel=[]
   for seg in segments:
    a,b,s=seg['start'],seg['end'],seg['side'];v=np.diff(positions[a:b,s],axis=0)*50;values.extend(np.linalg.norm(v,axis=-1));travel.append(float(np.linalg.norm(np.ptp(positions[a:b,s],axis=0))))
   return dict(support_speed_rms=float(np.sqrt(np.mean(np.square(values)))) if values else 0.,max_support_travel_m=max(travel,default=0.),max_joint_step=float(abs(np.diff(poses[:,7:],axis=0)).max()))
  dest=output/Path(item['file']).name;np.savez_compressed(dest,**convert(projected,50));item['file']=dest.name;qa=output/f'qa{rid:02d}'
  if not qa.exists():
   with open(output/f'qa{rid:02d}.log','w') as log:subprocess.run([sys.executable,str(ROOT/'scripts/checks/check_x2_retarget.py'),'--motion',str(dest),'--output-dir',str(qa)],env=env,stdout=log,stderr=subprocess.STDOUT)
  sr=json.load(open(qa/'summary.json'))[0];errors=[e for e in sr['events'] if e['severity']=='error'];rec=dict(id=rid,segments=segments,before=measure(original),after=measure(finalq),hard_errors=errors);report.append(rec);(output/'comparison.json').write_text(json.dumps(report,indent=2));print(json.dumps(rec),flush=True)
  if errors:raise RuntimeError(f'Hard errors {rid}')
 manifest['motions']=selected
 (output/'motions.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
