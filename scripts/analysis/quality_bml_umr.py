"""Audit temporal artifacts and generate independently checked smoothing candidates.

Inspired by VideoMimic's separate smoothness/contact costs and robot_retargeter's
contact-interval checks; uses the existing local UMR fixed-interval smoother.
No robot dynamics, impact forces, or physical feasibility are inferred here.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

PROJECT=Path(__file__).resolve().parents[2]
SOURCE=PROJECT/'logs/retarget/bml_umr_x2_v3_20261129'
OUTPUT=PROJECT/'logs/retarget/bml_umr_x2_quality_20261129'
UMR=Path('/home/panda/robotics_ws/retarget/UMR')
sys.path.insert(0,str(UMR/'scripts'))
sys.path.insert(0,str(PROJECT/'scripts/analysis'))
from smpl_surface_retarget_common import lqr_smooth_qpos_sequence
from ground_bml_umr_contact import foot_lows


def contact_labels(item, fps):
    with np.load(item['cache']) as z:
        human=z['positions'];assert abs(float(z['fps'])-fps)<1e-4
    ankle=human[:,[7,8]];toe=human[:,[10,11]]
    # World translation can be suppressed in treadmill clips; estimate belt speed.
    # This is only a heuristic and remains explicitly marked in the audit.
    clearance=np.maximum(toe[:,:,2]-np.quantile(toe[:,:,2],.02,axis=0),0)
    v=np.gradient(ankle,1/fps,axis=0)
    low=clearance<.035
    belt=np.zeros(2)
    if 'inplace' in item['id']:
        x=v[:,:,:2][low]
        if len(x):belt=np.median(x,axis=0)
    relative=v.copy();relative[:,:,:2]-=belt
    speed=np.linalg.norm(relative,axis=2)
    raw=low & (speed<.8)
    if item['id'].startswith('standing'):raw[:]=True
    # Three-frame majority, replicate boundaries, independently per clip.
    padded=np.pad(raw.astype(float),((1,1),(0,0)),mode='edge')
    contact=(padded[:-2]+padded[1:-1]+padded[2:])>=2
    return contact,belt,human


def summary(values):
    a=np.asarray(values)
    if not a.size:return {'p95':None,'max':None,'rms':None}
    return {'p95':float(np.quantile(np.abs(a),.95)),'max':float(np.abs(a).max()),'rms':float(np.sqrt(np.mean(a*a)))}


def audit(path,item,reference=None):
    with np.load(path,allow_pickle=True) as z:payload={k:z[k].copy() for k in z.files}
    q=payload['qpos'].astype(float);fps=float(payload['fps'].reshape(-1)[0]);dt=1/fps
    m=mujoco.MjModel.from_xml_path(str(payload['robot_xml'].item()));d=mujoco.MjData(m)
    contacts,belt,human=contact_labels(item,fps);assert len(q)==len(contacts)
    v=[];feet=[];clear=[];body=[]
    for i,pose in enumerate(q):
        d.qpos[:]=pose;mujoco.mj_forward(m,d)
        feet.append([d.xpos[m.body(side+'_ankle_roll_link').id].copy() for side in ['left','right']]);clear.append(foot_lows(m,d));body.append(d.xpos.copy())
        if i:
            vel=np.zeros(m.nv);mujoco.mj_differentiatePos(m,vel,dt,q[i-1],pose);v.append(vel)
    v=np.asarray(v);a=np.diff(v,axis=0)/dt;jerk=np.diff(a,axis=0)/dt
    feet=np.asarray(feet);clear=np.asarray(clear);fv=np.diff(feet,axis=0)/dt
    scale=float(payload['smpl_scale'].reshape(-1)[0]);fv[:,:,:2]-=belt*scale
    continuous=contacts[1:]&contacts[:-1]
    slide=np.linalg.norm(fv[:,:,:2],axis=2)[continuous]
    source_vel=np.diff(human[:,[7,8],:2],axis=0)/dt*scale
    foot_velocity_error=np.linalg.norm(np.diff(feet[:,:,:2],axis=0)/dt-source_vel,axis=2)[continuous]
    limits=[]
    for j in range(m.njnt):
        if m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_HINGE,mujoco.mjtJoint.mjJNT_SLIDE) and m.jnt_limited[j]:
            vals=q[:,m.jnt_qposadr[j]];limits.append(np.maximum(np.maximum(m.jnt_range[j,0]-vals,vals-m.jnt_range[j,1]),0))
    result={'id':item['id'],'path':str(path),'frames':len(q),'fps':fps,'finite':bool(np.isfinite(q).all()),
        'quaternion_norm_error':float(np.abs(np.linalg.norm(q[:,3:7],axis=1)-1).max()),
        'joint_speed_rad_s':summary(v[:,6:]),'joint_acc_rad_s2':summary(a[:,6:]),'joint_jerk_rad_s3':summary(jerk[:,6:]),
        'root_vertical_acc_m_s2':summary(a[:,2]),'root_angular_speed_rad_s':summary(v[:,3:6]),
        'joint_limit_violation_rad':float(np.max(limits)),
        'estimated_contact_fraction':contacts.mean(0).tolist(),'treadmill_belt_xy_mps':belt.tolist(),
        'support_foot_speed_mps':summary(slide),'support_foot_velocity_error_vs_scaled_source_mps':summary(foot_velocity_error),
        'support_foot_clearance_m':summary(clear[contacts]),'lowest_foot_clearance_m':summary(clear.min(1)),
        'endpoint_joint_step_rad':summary(np.diff(q[:,7:],axis=0)[[0,-1]]),
        'loop_seam_joint_step_rad':float(np.abs(q[-1,7:]-q[0,7:]).max()),
        'loopable':False,'contact_scope':'Heuristic source labels; in-place uses estimated belt velocity. Not ground-truth contact or dynamics.'}
    if reference is not None:
        with np.load(reference,allow_pickle=True) as z:old=z['qpos']
        result['max_joint_change_rad']=float(np.abs(q[:,7:]-old[:,7:]).max())
        result['max_root_translation_change_m']=float(np.linalg.norm(q[:,:3]-old[:,:3],axis=1).max())
        result['max_root_orientation_change_deg']=float(np.rad2deg((Rotation.from_quat(old[:,[4,5,6,3]]).inv()*Rotation.from_quat(q[:,[4,5,6,3]])).magnitude()).max())
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path,default=SOURCE);ap.add_argument('--output',type=Path,default=OUTPUT);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    items=json.loads((args.source/'source_playlist.json').read_text());(out/'source_playlist.json').write_text(json.dumps(items,indent=2));results=[]
    env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
    for item in items:
        name=item['id'];source=args.source/name/(name+'_umr_x2_30hz_repaired.npz');folder=out/name;folder.mkdir(exist_ok=True)
        before=audit(source,item)
        with np.load(source,allow_pickle=True) as z:payload={k:z[k].copy() for k in z.files}
        m=mujoco.MjModel.from_xml_path(str(payload['robot_xml'].item()));q=payload['qpos'].astype(float)
        filtered=lqr_smooth_qpos_sequence(m,q,range(7,m.nq),data_cost=1.,acceleration_cost=2.,jerk_cost=1.,include_root_translation=True)
        payload['qpos']=filtered.astype(np.float32);payload['quality_source']=np.array(str(source));payload['quality_filter']=np.array('UMR fixed interval: data1 acc2 jerk1, root rotation unchanged')
        candidate=folder/(name+'_umr_x2_30hz_smooth.npz');np.savez_compressed(candidate,**payload)
        final=folder/(name+'_umr_x2_30hz_repaired.npz')
        if not final.exists():
            with (folder/'repair.log').open('w') as log:
                proc=subprocess.run(['/home/panda/miniconda3/envs/umr/bin/python',str(UMR/'scripts/repair_x2_reference_collisions.py'),'--input',str(candidate),'--output',str(final)],env=env,stdout=log,stderr=subprocess.STDOUT)
            if proc.returncode:
                print('REPAIR FAILED',name,flush=True);results.append({'id':name,'before':before,'status':'repair_failed'});continue
        after=audit(final,item,source)
        # Do not accept smoothing just because it looks slower. Bound pose change and reject regressions.
        accepted=(after['finite'] and after['joint_limit_violation_rad']<1e-5 and after['max_joint_change_rad']<.15
            and after['joint_jerk_rad_s3']['rms']<before['joint_jerk_rad_s3']['rms']
            and after['joint_acc_rad_s2']['rms']<before['joint_acc_rad_s2']['rms']
            and (after['support_foot_velocity_error_vs_scaled_source_mps']['rms'] or 0)<=(before['support_foot_velocity_error_vs_scaled_source_mps']['rms'] or 0)*1.10+.01
            and (after['support_foot_clearance_m']['rms'] or 0)<=(before['support_foot_clearance_m']['rms'] or 0)+.005)
        record={'id':name,'before':before,'after':after,'accepted_temporal_candidate':accepted,'selected_path':str(final if accepted else source)};results.append(record)
        (folder/'quality.json').write_text(json.dumps(record,indent=2));(out/'quality_comparison.json').write_text(json.dumps(results,indent=2))
        print(name,'accepted',accepted,'acc RMS',round(before['joint_acc_rad_s2']['rms'],2),'->',round(after['joint_acc_rad_s2']['rms'],2),'jerk RMS',round(before['joint_jerk_rad_s3']['rms'],2),'->',round(after['joint_jerk_rad_s3']['rms'],2),'max joint change',round(after['max_joint_change_rad'],4),flush=True)
    (out/'quality_comparison.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':main()
