"""Recompute reference FK and velocities for v1.4, preserving timing and weights.

This is a kinematic migration, not a declaration of physics acceptance.
Original NPZ files are never modified. Uses the v1.4 model XML produced locally.
"""
import argparse,hashlib,json,os,pickle,sys,tempfile
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from retarget.convert_x2_reference import convert_reference
from common.x2_motion_utils import policy_joint_names,load_motion
ROOT=Path(__file__).resolve().parents[2]
DEFAULT_XML=ROOT/'source/x2_style_mimic/x2_style_mimic/assets/robots/x2_ultra_v140/mujoco/x2_v140.xml'

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,default=DEFAULT_XML);p.add_argument('--output-dir',type=Path,default=ROOT/'data/motions/x2_v140');a=p.parse_args()
 if a.output_dir.exists():raise FileExistsError(a.output_dir)
 a.output_dir.mkdir(parents=True);(a.output_dir/'clips').mkdir()
 m=mujoco.MjModel.from_xml_path(str(a.model));limits={m.joint(i).name:m.jnt_range[i].copy() for i in range(1,m.njnt)}
 manifests={'motions.json':ROOT/'data/motions/lafan_standingandrecovery/amp_pools_v1/motions.json','motions_birth.json':ROOT/'data/motions/prone_getup2/motions_birth.json'}
 report=[];mapping={}
 for outname,manifest in manifests.items():
  data=json.loads(manifest.read_text())
  for entry in data['motions']:
   source=(manifest.parent/entry['file']).resolve();digest=hashlib.sha256(source.read_bytes()).hexdigest()
   if source not in mapping:
    z=load_motion(source);names=z['joint_names'].tolist();q=z['joint_pos'].astype(float);bounds=np.array([limits[n] for n in names]);clipped=np.clip(q,bounds[:,0],bounds[:,1]);correction=abs(q-clipped)
    if correction.max()>.05:raise ValueError(f'{source.name}: limit violation {correction.max()} too large for automatic migration')
    raw=dict(quat_order='xyzw',fps=50.,joint_names=names,dof_pos=clipped,root_pos=z['root_pos_w'],root_rot=z['root_quat_xyzw'],ground_z=z['metadata'].get('ground_z',0.))
    with tempfile.TemporaryDirectory(prefix='v140_ref_') as td:
     tmp=Path(td)/'input.pkl'
     with tmp.open('wb') as stream:pickle.dump(raw,stream)
     converted=convert_reference(tmp,50.,policy_joint_names(),a.model)
    dt=.02;body=converted['body_pos_w'].astype(float);quat=converted['body_quat_xyzw'].astype(float)
    converted['body_lin_vel_w']=np.gradient(body,dt,axis=0).astype(np.float32)
    n=len(body);prev=np.maximum(np.arange(n)-1,0);following=np.minimum(np.arange(n)+1,n-1)
    converted['body_ang_vel_w']=np.stack([((Rotation.from_quat(quat[following,j])*Rotation.from_quat(quat[prev,j]).inv()).as_rotvec()/((following-prev)*dt)[:,None]) for j in range(quat.shape[1])],axis=1).astype(np.float32)
    metadata=json.loads(converted['metadata_json'].item());metadata.update(source=str(source.relative_to(ROOT)),source_sha256=digest,asset_version='X2-Ultra v1.4.0',mujoco_xml=str(a.model.resolve()),status='v140_kinematic_migration_pending_physics_validation',body_velocity_method='FK after resampling; central spanning world rotation increments',limit_correction_max_rad=float(correction.max()))
    converted['metadata_json']=np.array(json.dumps(metadata));dest=a.output_dir/'clips'/f'{digest[:10]}_{source.name}';np.savez_compressed(dest,**converted);load_motion(dest);mapping[source]=dest
    rec=dict(source=str(source.relative_to(ROOT)),output=str(dest.relative_to(a.output_dir)),sha256=digest,frames=len(body),limit_correction_max_rad=float(correction.max()),max_fk_position_change_m=float(np.linalg.norm(converted['body_pos_w']-z['body_pos_w'],axis=-1).max()) if converted['body_names'].tolist()==z['body_names'].tolist() else None);report.append(rec);print(json.dumps(rec),flush=True)
   entry['file']=str(mapping[source].relative_to(a.output_dir))
  (a.output_dir/outname).write_text(json.dumps(data,indent=2)+'\n')
 (a.output_dir/'migration_report.json').write_text(json.dumps(dict(complete=True,training_ready=False,model=str(a.model),clips=report),indent=2)+'\n')
if __name__=='__main__':main()
