"""Standing-only foot-plant and torso correction; never apply to walking/get-up.
Inspired by NVIDIA soma-retargeter foot-contact.md: plant position + sole normal.
Original motion is retained; independent output required.
"""
import argparse,json
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares


def repair(source, output):
    source,output=Path(source),Path(output)
    if output.exists():raise FileExistsError(output)
    with np.load(source,allow_pickle=True) as z:payload={k:z[k].copy() for k in z.files}
    m=mujoco.MjModel.from_xml_path(str(payload['robot_xml'].item()));d=mujoco.MjData(m)
    q=np.asarray(payload['qpos'],float);feet=[m.body(s+'_ankle_roll_link').id for s in ('left','right')];torso=m.body('torso_link').id
    # The ten coplanar sole spheres exclude the raised toe/upper-foot probes.
    soles=[np.array([g for g in range(m.ngeom) if m.geom_bodyid[g]==b and m.geom_type[g]==mujoco.mjtGeom.mjGEOM_SPHERE and m.geom_pos[g,2]<-.067]) for b in feet]
    if any(len(g)!=10 for g in soles):raise ValueError('Unexpected sole geometry')
    joints=[j for j in range(m.njnt) if m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE and (any(m.joint(j).name.startswith(s) for s in ('left_hip','right_hip','left_knee','right_knee','left_ankle','right_ankle','waist_')))]
    adr=np.array([2]+[int(m.jnt_qposadr[j]) for j in joints]);lo=np.r_[.45,m.jnt_range[joints,0]];hi=np.r_[.80,m.jnt_range[joints,1]]
    anchors=[]
    for pose in q:
        d.qpos[:]=pose;mujoco.mj_forward(m,d);anchors.append(d.xpos[feet,:2].copy())
    anchor=np.median(anchors,axis=0);out=[];stats=[];previous=None
    def metrics(pose):
        d.qpos[:]=pose;mujoco.mj_forward(m,d)
        tilt=[float(np.degrees(np.arccos(np.clip(d.xmat[b].reshape(3,3)[2,2],-1,1)))) for b in feet+[torso]]
        sole=[(d.geom_xpos[g,2]-m.geom_size[g,0]).copy() for g in soles]
        return dict(tilt_deg=tilt,sole_min_m=[float(x.min()) for x in sole],sole_max_m=[float(x.max()) for x in sole])
    for frame,pose in enumerate(q):
        def residual(x):
            d.qpos[:]=pose;d.qpos[adr]=x;mujoco.mj_forward(m,d)
            terms=[]
            for b,g,a in zip(feet,soles,anchor):
                terms.extend((d.geom_xpos[g,2]-m.geom_size[g,0]-.0005)/.001)
                terms.extend((d.xpos[b,:2]-a)/.008)
                terms.extend(d.xmat[b].reshape(3,3)[:2,2]/.01)
            terms.extend(d.xmat[torso].reshape(3,3)[:2,2]/.015)
            terms.extend((x-pose[adr])/.25)
            if previous is not None:terms.extend((x-previous)/.10)
            return np.array(terms)
        initial=pose[adr] if previous is None else previous
        result=least_squares(residual,np.clip(initial,lo+1e-9,hi-1e-9),bounds=(lo,hi),max_nfev=100,ftol=1e-8,xtol=1e-8,gtol=1e-8)
        fixed=pose.copy();fixed[adr]=result.x;previous=result.x.copy();out.append(fixed)
        stats.append(dict(frame=frame,before=metrics(pose),after=metrics(fixed),cost=float(result.cost),converged=bool(result.success)))
    payload['qpos']=np.asarray(out,dtype=np.float32)
    payload['standing_contact_repair_json']=np.array(json.dumps(dict(source=str(source.resolve()),sole_target_m=.0005,method='standing-only bounded IK, planted soles, torso upright, pose and temporal regularization')))
    output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(output,**payload)
    output.with_suffix('.repair.json').write_text(json.dumps(stats,indent=2)+'\n')
    for label in ('before','after'):
        print(label,'max foot/torso tilt',np.max([s[label]['tilt_deg'] for s in stats],axis=0),'sole height range',np.min([s[label]['sole_min_m'] for s in stats]),np.max([s[label]['sole_max_m'] for s in stats]))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',required=True);p.add_argument('--output',required=True);a=p.parse_args();repair(a.input,a.output)
