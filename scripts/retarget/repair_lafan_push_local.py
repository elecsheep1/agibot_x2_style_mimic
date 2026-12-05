"""Finite-difference nonlinear collision repair for contact-rich UMR clips.
Keeps root orientation and leg targets; only arms/waist and root height may change.
"""
import sys,json,itertools
from pathlib import Path
import numpy as np,mujoco
from scipy.optimize import least_squares
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'checks'))
from check_x2_retarget import geometry_lowest

def main():
 source,output=map(Path,sys.argv[1:]);z=np.load(source,allow_pickle=True);payload={k:z[k].copy() for k in z.files};m=mujoco.MjModel.from_xml_path(str(payload['robot_xml'].item()));d=mujoco.MjData(m);q=payload['qpos'].astype(float);original=q.copy();ground=float(np.asarray(payload['ground_z']).reshape(-1)[0]);meta=json.load(open('/home/panda/robotics_ws/retarget/UMR/data/validation/x2_collision_exclusions.json'));blocked={tuple(sorted(v)) for key in ['adjacent_pairs','filtered_pairs'] for v in meta[key]}
 def body(g):
  n=m.body(int(m.geom_bodyid[g])).name;return 'base_link' if n=='pelvis' else n
 geoms=[i for i in range(m.ngeom) if m.geom_bodyid[i] and (m.geom_contype[i] or m.geom_conaffinity[i])];pairs=[(a,b) for a,b in itertools.combinations(geoms,2) if m.geom_bodyid[a]!=m.geom_bodyid[b] and tuple(sorted([body(a),body(b)])) not in blocked]
 ids=[i for i in range(1,m.njnt) if any(k in m.joint(i).name for k in ('shoulder','elbow','wrist','waist'))];adr=np.array([2]+[int(m.jnt_qposadr[i]) for i in ids]);prev=None;aud=[]
 for frame,pose in enumerate(q):
  d.qpos[:]=pose;mujoco.mj_forward(m,d);near=[(a,b) for a,b in pairs if mujoco.mj_geomDistance(m,d,a,b,.04,None)<.04]
  lo=np.r_[pose[2]-.04,np.maximum(m.jnt_range[ids,0],pose[adr[1:]]-1.2)];hi=np.r_[pose[2]+.12,np.minimum(m.jnt_range[ids,1],pose[adr[1:]]+1.2)]
  def residual(x):
   d.qpos[:]=pose;d.qpos[adr]=x;mujoco.mj_forward(m,d)
   pen=[min(mujoco.mj_geomDistance(m,d,a,b,.04,None)-.001,0)/.001 for a,b in near]
   low=min(geometry_lowest(m,d,g)[2] for g in geoms)-ground
   terms=pen+[min(low-.002,0)/.001,(x[0]-pose[2])/.08]+((x[1:]-pose[adr[1:]])/.7).tolist()
   if prev is not None:terms+=((x-pose[adr]-prev)/.25).tolist()
   return np.asarray(terms)
  x0=pose[adr].copy() if prev is None else pose[adr]+prev
  fit=least_squares(residual,np.clip(x0,lo+1e-8,hi-1e-8),bounds=(lo,hi),max_nfev=100,ftol=1e-6,diff_step=1e-3)
  correction=fit.x-pose[adr].copy();q[frame,adr]=fit.x;prev=correction;aud.append(dict(frame=frame,cost=float(fit.cost),max_change=float(np.max(abs(prev)))))
  if frame%25==0:print('local',frame,len(q),aud[-1],flush=True)
 payload['qpos']=q.astype(np.float32);payload['local_collision_repair']=np.array('nonlinear_arm_waist_root_height_v1');np.savez_compressed(output,**payload);output.with_suffix('.json').write_text(json.dumps(aud,indent=2))
if __name__=='__main__':main()
