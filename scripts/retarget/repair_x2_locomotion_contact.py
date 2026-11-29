"""Experimental locomotion-only plant correction, separate outputs; source flight retained.
Source contact labels/belt estimate are heuristic and reported, not force contacts.
"""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'analysis'))
import numpy as np,mujoco
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
from scipy.ndimage import distance_transform_edt
from quality_bml_umr import contact_labels
from ground_bml_umr_contact import foot_lows


def run(root,out):
    out.mkdir(parents=True,exist_ok=False);playlist=json.loads((root/'source_playlist.json').read_text());reports=[]
    for item in playlist:
        name=item['id']
        if not name.startswith(('walk_','jog_')):continue
        source=root/(name+'_umr_x2_30hz.npz')
        with np.load(source,allow_pickle=True) as z:a={k:z[k].copy() for k in z.files}
        q=a['qpos'].astype(float);fps=float(a['fps'].reshape(-1)[0]);n=len(q);contact,belt,human=contact_labels(item,fps);scale=float(a['smpl_scale'].reshape(-1)[0]);belt=belt*scale
        m=mujoco.MjModel.from_xml_path(str(a['robot_xml'].item()));d=mujoco.MjData(m)
        feet=[m.body(s+'_ankle_roll_link').id for s in ('left','right')]
        ids=[j for j in range(m.njnt) if m.jnt_type[j]==mujoco.mjtJoint.mjJNT_HINGE and m.joint(j).name.startswith(('left_hip','right_hip','left_knee','right_knee','left_ankle','right_ankle'))]
        adr=np.array([2]+[int(m.jnt_qposadr[j]) for j in ids]);lower=np.r_[.20,m.jnt_range[ids,0]];upper=np.r_[1.0,m.jnt_range[ids,1]]
        soles=[np.array([g for g in range(m.ngeom) if m.geom_bodyid[g]==b and m.geom_type[g]==mujoco.mjtGeom.mjGEOM_SPHERE and m.geom_pos[g,2]<-.067]) for b in feet]
        positions=[];low=[]
        for pose in q:
            d.qpos[:]=pose;mujoco.mj_forward(m,d);positions.append(d.xpos[feet].copy());low.append(foot_lows(m,d))
        positions=np.array(positions);low=np.array(low);target=positions[:,:,:2].copy();weight=np.zeros((n,2))
        for s in range(2):
            starts=np.where(contact[:,s]&~np.r_[False,contact[:-1,s]])[0];ends=np.where(contact[:,s]&~np.r_[contact[1:,s],False])[0]
            for first,last in zip(starts,ends):
                t=np.arange(first,last+1)/fps;anchor=np.median(positions[first:last+1,s,:2]-t[:,None]*belt,axis=0)
                target[first:last+1,s]=anchor+t[:,None]*belt
                # Smoothly release the plant at toe-off/landing; short labels weak.
                depth=np.minimum(np.arange(last-first+1)+1,np.arange(last-first+1,0,-1))
                weight[first:last+1,s]=np.minimum(depth/3.,1.)
        smoothed=q.copy();smoothed[:,7:]=gaussian_filter1d(q[:,7:],.7,axis=0,mode='nearest');fixed=[];previous=None
        for i,pose in enumerate(smoothed):
            def residual(x):
                d.qpos[:]=pose;d.qpos[adr]=x;mujoco.mj_forward(m,d);terms=[]
                for s,(bid,g) in enumerate(zip(feet,soles)):
                    w=weight[i,s]
                    bottom=d.geom_xpos[g,2]-m.geom_size[g,0]
                    terms.extend((d.xpos[bid,:2]-target[i,s])/.012*w)
                    # Flatten progressively, with lower weight at plant boundaries.
                    terms.extend((bottom-.0005)/.004*w)
                    terms.extend(np.minimum(bottom-.0002,0)/.001)
                terms.extend((x-pose[adr])/.20)
                if previous is not None:terms.extend(((x-previous)-(pose[adr]-smoothed[max(i-1,0),adr]))/.12)
                if not contact[i].any():
                    # Preserve airborne root/foot clearance instead of grounding it.
                    terms.append((x[0]-pose[2])/.004)
                return np.array(terms)
            x0=pose[adr] if previous is None else pose[adr]+previous-smoothed[i-1,adr]
            result=least_squares(residual,np.clip(x0,lower+1e-8,upper-1e-8),bounds=(lower,upper),max_nfev=60)
            p=pose.copy();p[adr]=result.x;previous=result.x.copy();fixed.append(p)
        a['qpos']=np.array(fixed,dtype=np.float32);a['source_foot_contact']=contact;a['contact_plant_weight']=weight;a['contact_repair_method']=np.array('source_contact_belt_aware_soft_plant_v1');a['contact_repair_source']=np.array(str(source.resolve()))
        dest=out/(name+'_contact_30hz.npz');np.savez_compressed(dest,**a)
        from quality_bml_umr import audit
        before=audit(source,item);after=audit(dest,item)
        report=dict(id=name,before=before,after=after,contact_method='source height/velocity heuristic; belt compensated for inplace',flight_frames=int((~contact.any(1)).sum()))
        reports.append(report);(out/(name+'_comparison.json')).write_text(json.dumps(report,indent=2)+'\n');print(name,'slide rms',before['support_foot_speed_mps']['rms'],'->',after['support_foot_speed_mps']['rms'],'acc rms',before['joint_acc_rad_s2']['rms'],'->',after['joint_acc_rad_s2']['rms'],flush=True)
    (out/'comparison.json').write_text(json.dumps(reports,indent=2)+'\n')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.root.resolve(),a.output.resolve())
