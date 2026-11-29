"""Source-contact-aware vertical placement; preserves source running flight intervals."""
import json,sys
from pathlib import Path
import numpy as np,mujoco
PROJECT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(PROJECT/'scripts/analysis'))
from preview_bml_mujoco import prepare,load
ROOT=PROJECT/'logs/retarget/bml_umr_x2_v3_20261129'

def foot_lows(m,d):
    lows=[]
    for side in ['left','right']:
        vals=[];bid=m.body(side+'_ankle_roll_link').id
        for g in np.flatnonzero(m.geom_bodyid==bid):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):continue
            if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
                mi=m.geom_dataid[g];v=m.mesh_vert[m.mesh_vertadr[mi]:m.mesh_vertadr[mi]+m.mesh_vertnum[mi]];vals.append((v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g])[:,2].min())
            elif m.geom_type[g]==mujoco.mjtGeom.mjGEOM_SPHERE:vals.append(d.geom_xpos[g,2]-m.geom_size[g,0])
        lows.append(min(vals))
    return np.array(lows)

if __name__=='__main__':
    items=json.loads((ROOT/'source_playlist.json').read_text());report=[]
    for item in items:
        name=item['id'];p=ROOT/name/(name+'_umr_x2_30hz.npz')
        if not p.exists():continue
        with np.load(p,allow_pickle=True) as z:a={k:z[k].copy() for k in z.files}
        # Cached source is original SMPL-X FK, same frame stride and clip boundaries.
        with np.load(item['cache']) as z:human=z['positions']
        q=a['qpos'].astype(float);assert len(human)==len(q)
        feet=human[:,[10,11],2];baseline=np.quantile(feet,.02,axis=0);clearance=np.maximum(feet-baseline,0)
        speed=np.linalg.norm(np.diff(human[:,[7,8]],axis=0),axis=2)*30
        speed=np.vstack([speed[:1],speed]);contact=(clearance<.025)&(speed<.6)
        if name.startswith('standing'):contact[:]=True
        m=mujoco.MjModel.from_xml_path(str(a['robot_xml'].item()));d=mujoco.MjData(m);scale=float(a['smpl_scale'].reshape(-1)[0]);shifts=[]
        for i,pose in enumerate(q):
            d.qpos[:]=pose;mujoco.mj_forward(m,d);low=foot_lows(m,d)
            if contact[i].any():
                # The lowest supporting foot touches; preserve relative foot placement.
                target=.002;delta=target-low[contact[i]].min()
            else:
                # Do not collapse genuine flight to a grounded frame.
                target=.002+clearance[i].min()*scale;delta=target-low.min()
            delta=max(delta,.001-low.min());q[i,2]+=delta;shifts.append(delta)
        a['qpos']=q.astype(np.float32);a['source_foot_contact']=contact;a['vertical_placement_delta']=np.asarray(shifts)
        a['placement_method']=np.array('source_contact_vertical_placement_v1')
        dest=p.with_name(p.stem+'_grounded.npz');np.savez_compressed(dest,**a)
        report.append({'id':name,'output':str(dest),'contact_fraction':contact.mean(0).tolist(),'max_vertical_adjustment_m':float(np.abs(shifts).max()),'no_physics':True})
    (ROOT/'grounding_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
