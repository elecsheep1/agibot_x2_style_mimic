"""Audit, render and play UMR BML -> X2 candidates (kinematic replay)."""
import argparse
import json
import os
from pathlib import Path
import time
import subprocess
import numpy as np

PROJECT=Path(__file__).resolve().parents[2]
ROOT=PROJECT/'logs/retarget/bml_umr_x2_20261129'


def motions(root, raw=False):
    playlist=json.loads((root/'source_playlist.json').read_text());items=[]
    for source in playlist:
        path=root/source['id']/(source['id']+'_umr_x2_30hz.npz')
        repaired=path.with_name(path.stem+'_repaired.npz')
        if not raw and repaired.exists():path=repaired
        if not path.exists():
            path=root/(source['id']+'_umr_x2_30hz.npz')
        if not path.exists():continue
        with np.load(path,allow_pickle=True) as z:payload={k:z[k].copy() for k in z.files}
        items.append((source['id'],payload,path))
    return items


def model_data(payload):
    import mujoco
    model=mujoco.MjModel.from_xml_path(str(payload['robot_xml'].item()))
    model.vis.global_.offwidth=960;model.vis.global_.offheight=720
    return model,mujoco.MjData(model)


def audit(items,root,raw=False):
    import mujoco
    from collections import Counter
    exclusion=json.loads(Path('/home/panda/robotics_ws/retarget/UMR/data/validation/x2_collision_exclusions.json').read_text())
    excluded={tuple(sorted(pair)) for value in exclusion.values() if isinstance(value,list) for pair in value if isinstance(pair,list) and len(pair)==2}
    # This asset names the base pelvis; the old exclusion manifest calls it base_link.
    excluded|={tuple(sorted(('pelvis' if a=='base_link' else a,'pelvis' if b=='base_link' else b))) for a,b in list(excluded)}
    results=[]
    for name,z,path in items:
        m,d=model_data(z);q=np.asarray(z['qpos'],dtype=float);fps=float(z['fps'].reshape(-1)[0]);finite=bool(np.isfinite(q).all())
        assert q.shape[1]==m.nq and finite
        joint_ids=[i for i in range(m.njnt) if m.jnt_type[i] in (mujoco.mjtJoint.mjJNT_HINGE,mujoco.mjtJoint.mjJNT_SLIDE)]
        addresses=np.array([m.jnt_qposadr[i] for i in joint_ids]);ranges=m.jnt_range[joint_ids];limited=m.jnt_limited[joint_ids].astype(bool)
        violation=np.maximum(np.maximum(ranges[:,0]-q[:,addresses],q[:,addresses]-ranges[:,1]),0)[:,limited]
        velocities=[];ground=[];self_pen=[];pairs=Counter();feet=[]
        foot_ids=[m.body('left_ankle_roll_link').id,m.body('right_ankle_roll_link').id]
        for i,pose in enumerate(q):
            d.qpos[:]=pose;mujoco.mj_forward(m,d);feet.append(d.xpos[foot_ids].copy())
            for contact in d.contact:
                if contact.dist>=-.001:continue
                b1,b2=(int(m.geom_bodyid[contact.geom1]),int(m.geom_bodyid[contact.geom2]))
                if b1==0 or b2==0:ground.append(float(contact.dist));continue
                pair=tuple(sorted((m.body(b1).name,m.body(b2).name)))
                if pair in excluded:continue
                self_pen.append(float(contact.dist));pairs[pair]+=1
            if i:
                v=np.zeros(m.nv);mujoco.mj_differentiatePos(m,v,1/fps,q[i-1],pose);velocities.append(v)
        velocities=np.asarray(velocities);feet=np.asarray(feet)
        result={'id':name,'file':str(path),'frames':len(q),'fps':fps,'duration_s':len(q)/fps,'finite':finite,
            'quaternion_norm_max_error':float(np.abs(np.linalg.norm(q[:,3:7],axis=1)-1).max()),
            'joint_limit_max_violation_rad':float(violation.max()),
            'root_height_min_max_m':[float(q[:,2].min()),float(q[:,2].max())],
            'joint_speed_abs_p95_max_rad_s':[float(np.quantile(np.abs(velocities[:,6:]),.95)),float(np.abs(velocities[:,6:]).max())],
            'ground_contact_min_distance_m':min(ground,default=0.),
            'nonexcluded_self_contact_min_distance_m':min(self_pen,default=0.),
            'nonexcluded_penetration_pairs':[{'bodies':list(pair),'contact_count':n} for pair,n in pairs.most_common(8)],
            'validation_scope':'Kinematic, model collision-filter dependent. Contact count is not impact force or unique frame count. No dynamics/AMP acceptance.'}
        results.append(result);print(json.dumps(result),flush=True)
    (root/('audit_raw.json' if raw else 'audit.json')).write_text(json.dumps(results,indent=2))


def render(items,root):
    import mujoco
    import imageio.v2 as imageio
    from PIL import Image,ImageDraw
    output=root/'renders';output.mkdir(exist_ok=True)
    for name,z,path in items:
        m,d=model_data(z);fps=float(z['fps'].reshape(-1)[0]);q=z['qpos'];renderer=mujoco.Renderer(m,height=540,width=720)
        cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam);cam.distance=2.6;cam.azimuth=135;cam.elevation=-15
        # Original assets are rather dark; increase illumination for inspection.
        if m.nlight:m.light_diffuse[:]=.9
        with imageio.get_writer(output/(name+'.mp4'),fps=30,codec='libx264',macro_block_size=2) as writer:
            for i in np.arange(0,len(q),fps/30):
                f=min(int(i),len(q)-1);d.qpos[:]=q[f];mujoco.mj_forward(m,d)
                cam.lookat[:]=q[f,:3];cam.lookat[2]=.7
                renderer.update_scene(d,camera=cam);im=Image.fromarray(renderer.render());draw=ImageDraw.Draw(im);draw.text((12,12),name+' | UMR -> X2 | kinematic',fill='white');writer.append_data(np.asarray(im))
                if f==len(q)//2:im.save(output/(name+'.png'))
        renderer.close();print('rendered',name,flush=True)


def render_stills(items,root):
    import mujoco
    from PIL import Image,ImageDraw
    output=root/'screenshots';output.mkdir(exist_ok=True)
    cards=[]
    for name,z,path in items:
        m,d=model_data(z);renderer=mujoco.Renderer(m,height=540,width=720)
        cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam);cam.distance=2.6;cam.azimuth=135;cam.elevation=-15
        if m.nlight:m.light_diffuse[:]=.9
        row=Image.new('RGB',(1440,360))
        for col,f in enumerate([0,len(z['qpos'])//2,len(z['qpos'])-1]):
            d.qpos[:]=z['qpos'][f];mujoco.mj_forward(m,d);cam.lookat[:]=d.qpos[:3];cam.lookat[2]=.7
            renderer.update_scene(d,camera=cam);im=Image.fromarray(renderer.render());ImageDraw.Draw(im).text((12,12),name+' | frame '+str(f)+' | UMR X2',fill='white')
            im.save(output/(name+'_'+str(col)+'.png'));row.paste(im.resize((480,360)),(col*480,0))
        renderer.close();cards.append(row);print('screenshots',name,flush=True)
    canvas=Image.new('RGB',(1440,360*len(cards)))
    for i,row in enumerate(cards):canvas.paste(row,(0,360*i))
    canvas.save(root/'contact_sheet.png')


def view(items,index):
    import mujoco
    import mujoco.viewer
    state={'index':index,'frame':0.,'paused':False,'change':False}
    def key(k):
        if k==32:state['paused']=not state['paused']
        elif k in (78,80):state.update(index=(state['index']+(1 if k==78 else -1))%len(items),frame=0.,change=True)
        elif 49<=k<=57 and k-49<len(items):state.update(index=k-49,frame=0.,change=True)
        elif k==82:state['frame']=0.
        elif k in (262,263):state['paused']=True;state['frame']=max(0.,state['frame']+(1 if k==262 else -1))
    print('Space pause | N/P next/previous | 1-7 select | arrows step | R restart',flush=True)
    while True:
        name,z,_=items[state['index']];m,d=model_data(z);fps=float(z['fps'].reshape(-1)[0]);q=z['qpos'];state['change']=False
        print('PLAY',state['index']+1,name,flush=True)
        with mujoco.viewer.launch_passive(m,d,key_callback=key) as viewer:
            viewer.cam.distance=2.6;viewer.cam.azimuth=135;viewer.cam.elevation=-15;previous=time.monotonic()
            while viewer.is_running() and not state['change']:
                now=time.monotonic()
                if not state['paused']:state['frame']+=(now-previous)*fps
                previous=now;state['frame']%=len(q);f=min(int(state['frame']),len(q)-1)
                d.qpos[:]=q[f];mujoco.mj_forward(m,d)
                with viewer.lock():viewer.cam.lookat[:]=q[f,:3]
                viewer.sync();time.sleep(1/120)
            if not state['change']:return


def repair_all(root):
    for name,z,path in motions(root,raw=True):
        target=path.with_name(path.stem+'_repaired.npz')
        if target.exists():continue
        cmd=['/home/panda/miniconda3/envs/umr/bin/python','/home/panda/robotics_ws/retarget/UMR/scripts/repair_x2_reference_collisions.py','--input',str(path),'--output',str(target)]
        with (path.parent/'repair.log').open('w') as log:
            proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        print('repair',name,proc.returncode,flush=True)
        if proc.returncode:print('Inspect',path.parent/'repair.log',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=ROOT);ap.add_argument('--audit',action='store_true');ap.add_argument('--repair',action='store_true');ap.add_argument('--raw',action='store_true');ap.add_argument('--render',action='store_true');ap.add_argument('--stills',action='store_true');ap.add_argument('--index',type=int,default=1);ap.add_argument('--only',nargs='+');args=ap.parse_args()
    if args.repair:repair_all(args.root)
    items=motions(args.root,args.raw)
    if args.only:items=[i for i in items if i[0] in args.only]
    if not items:ap.error('No completed motions')
    if args.audit:audit(items,args.root,args.raw)
    if args.render:render(items,args.root)
    if args.stills:render_stills(items,args.root)
    if not args.audit and not args.render and not args.repair and not args.stills:view(items,args.index-1)

if __name__=='__main__':main()
