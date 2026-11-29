"""Convert trusted local UMR qpos candidates to the existing 50 Hz X2 schema.

Uses the existing converter's interpolation, name mapping and FK. Outputs contain
no object arrays. Does not alter the source, rescale time, or enable a manifest.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import hashlib
import json
import pickle
import tempfile
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from retarget.convert_x2_reference import convert_reference
from common.x2_motion_utils import policy_joint_names,load_motion


def convert(source,fps=50.,model_xml=None):
    source=Path(source).resolve()
    # robot_joint_names in locally produced UMR files is an object array.
    with np.load(source,allow_pickle=True) as z:
        q=np.asarray(z['qpos'],dtype=float);source_fps=float(np.asarray(z['fps']).reshape(-1)[0])
        names=[str(x) for x in z['robot_joint_names'].tolist()]
        xml=Path(model_xml or str(z['robot_xml'].item()))
        ground=float(np.asarray(z.get('ground_z',0.)).reshape(-1)[0])
        frame_ids=np.asarray(z['frame_ids']).copy()
    if not xml.is_absolute():xml=(source.parent/xml).resolve()
    m=mujoco.MjModel.from_xml_path(str(xml))
    if m.jnt_type[0]!=mujoco.mjtJoint.mjJNT_FREE or m.jnt_qposadr[0]!=0:
        raise ValueError('Expected pelvis free joint first')
    ids=[j for j in range(m.njnt) if m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE]
    model_names=[m.joint(j).name for j in ids]
    if len(names)!=len(set(names)) or names!=model_names:
        raise ValueError('UMR robot_joint_names order differs from the embedded qpos model')
    if q.ndim!=2 or q.shape[1]!=m.nq or not np.isfinite(q).all():raise ValueError('Invalid UMR qpos')
    raw={'quat_order':'xyzw','fps':source_fps,'joint_names':model_names,
         'dof_pos':q[:,[int(m.jnt_qposadr[j]) for j in ids]],'root_pos':q[:,:3],
         'root_rot':q[:,[4,5,6,3]],'ground_z':ground}
    # A private temporary bridge preserves the existing converter semantics.
    with tempfile.TemporaryDirectory(prefix='umr_x2_convert_') as temp:
        path=Path(temp)/'trusted_source.pkl'
        with path.open('wb') as stream:pickle.dump(raw,stream)
        result=convert_reference(path,fps,policy_joint_names(),xml)
    dt=1/fps;body=result['body_pos_w'].astype(float);quat=result['body_quat_xyzw'].astype(float)
    result['body_lin_vel_w']=np.gradient(body,dt,axis=0,edge_order=1).astype(np.float32)
    def body_angular(rot):
        n=len(rot);previous=np.maximum(np.arange(n)-1,0);following=np.minimum(np.arange(n)+1,n-1)
        duration=(following-previous)*dt
        return (rot[following]*rot[previous].inv()).as_rotvec()/duration[:,None]
    result['body_ang_vel_w']=np.stack([body_angular(Rotation.from_quat(quat[:,i])) for i in range(quat.shape[1])],axis=1).astype(np.float32)
    metadata=json.loads(result['metadata_json'].item())
    metadata.update(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_format='UMR qpos with wxyz free-root quaternion',source_frame_id_start=int(frame_ids[0]),source_frame_id_end_inclusive=int(frame_ids[-1]),
        status='converted_reference_candidate_not_physics_accepted',
        body_velocity_method='FK after resampling, central spanning world rotation increments matching AMP; AMP loader recalculates body velocities')
    result['metadata_json']=np.array(json.dumps(metadata,ensure_ascii=False))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--fps',type=float,default=50.);ap.add_argument('--model',type=Path);args=ap.parse_args()
    if args.output.exists():ap.error('Output exists; choose a new filename')
    result=convert(args.input,args.fps,args.model);args.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(args.output,**result)
    z=load_motion(args.output)
    with np.load(args.output,allow_pickle=False) as archive:
        for key in archive.files:assert archive[key].dtype.kind!='O'
    print(json.dumps({'output':str(args.output.resolve()),'frames':len(z['time_s']),'duration_s':float(z['time_s'][-1]),'fps':args.fps,'joints':len(z['joint_names']),'bodies':len(z['body_names']),'pickle_free':True},indent=2))

if __name__=='__main__':main()
