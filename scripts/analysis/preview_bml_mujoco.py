"""Preview original AMASS SMPL-X motions in MuJoCo; no robot retargeting."""
import argparse
import json
import os
from pathlib import Path
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT = PROJECT / 'logs/analysis/bml_preview_20261129/playlist.json'
MODELS = Path('/home/panda/robotics_ws/retarget/GMR/assets/body_models')


def prepare(manifest, model_dir):
    import smplx
    import torch
    torch.set_num_threads(2)
    playlist = json.loads(manifest.read_text())
    models = {}
    for item in playlist:
        path = Path(item['file'])
        with np.load(path) as z:
            fps = float(z['mocap_frame_rate'])
            start = max(0, round(item.get('start', 0) * fps))
            stop = min(len(z['trans']), round(item.get('end', len(z['trans']) / fps) * fps))
            ids = np.arange(start, stop, max(1, round(fps / 30)))
            gender = str(z['gender'])
            if gender not in models:
                models[gender] = smplx.create(str(model_dir), model_type='smplx', gender=gender,
                    use_pca=False, num_betas=16, flat_hand_mean=True)
            model = models[gender]
            pose = z['poses'][ids].astype(np.float32)
            trans = z['trans'][ids].astype(np.float32)
            betas = np.asarray(z['betas'], dtype=np.float32).reshape(1, -1)[:, :16]
            chunks = []
            with torch.no_grad():
                for s in range(0, len(ids), 32):
                    a = torch.from_numpy(pose[s:s+32]);n=len(a)
                    result = model(global_orient=a[:,:3], body_pose=a[:,3:66],
                        jaw_pose=a[:,66:69], leye_pose=a[:,69:72], reye_pose=a[:,72:75],
                        left_hand_pose=a[:,75:120], right_hand_pose=a[:,120:165],
                        transl=torch.from_numpy(trans[s:s+32]),
                        betas=torch.from_numpy(betas).expand(n,-1),return_verts=False)
                    chunks.append(result.joints[:,:55].cpu().numpy())
            joints = np.concatenate(chunks)
            # Display-only XY translation; preserve all relative motion and original Z.
            joints[:,:,:2] -= joints[0,0,:2].copy()
            cache = manifest.parent / (item['id'] + '.npz')
            np.savez_compressed(cache,positions=joints,parents=model.parents[:55].cpu().numpy(),
                fps=fps/(ids[1]-ids[0]) if len(ids)>1 else 30.,source_frame_ids=ids)
            item['cache']=str(cache.resolve())
            item['source_fps']=fps
            item['frames']=len(ids)
            print(item['id'], 'frames',len(ids),'source',path.name,flush=True)
    manifest.write_text(json.dumps(playlist,indent=2))


def draw(scene, points, parents, reset=True):
    import mujoco
    if reset: scene.ngeom=0
    for i,parent in enumerate(parents):
        if parent<0 or i in (22,23,24): continue
        g=scene.geoms[scene.ngeom]
        left=i in (1,4,7,10,13,16,18,20) or 25<=i<40
        right=i in (2,5,8,11,14,17,19,21) or i>=40
        color=[.95,.65,.20,1.] if left else [.2,.7,.95,1.] if right else [.8,.85,.9,1.]
        mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array(color))
        mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,.025 if i<22 else .008,points[parent],points[i])
        scene.ngeom+=1
    g=scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_SPHERE,np.array([.09]*3),points[15]+np.array([0.,0.,.04]),np.eye(3).ravel(),np.array([.8,.85,.9,1.]))
    scene.ngeom+=1


def load(items):
    result=[]
    for item in items:
        with np.load(item['cache']) as z:
            result.append((z['positions'],z['parents'],float(z['fps'])))
    return result


def make_model():
    import mujoco
    return mujoco.MjModel.from_xml_string('''<mujoco><visual><global offwidth="960" offheight="720"/></visual><asset><texture name="checker" type="2d" builtin="checker" rgb1=".15 .17 .2" rgb2=".23 .25 .28" width="512" height="512"/><material name="floor" texture="checker" texrepeat="12 12"/></asset><worldbody><light pos="1 -2 5"/><geom type="plane" size="12 12 .01" material="floor"/></worldbody></mujoco>''')


def render(items, arrays, output):
    import mujoco
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    model=make_model();data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    renderer=mujoco.Renderer(model,height=540,width=720)
    cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam);cam.distance=3.3;cam.azimuth=135;cam.elevation=-15
    output.mkdir(parents=True,exist_ok=True)
    for item,(p,parents,fps) in zip(items,arrays):
        with imageio.get_writer(output/(item['id']+'.mp4'),fps=30,codec='libx264',macro_block_size=2) as writer:
            for frame in np.arange(0,len(p),fps/30):
                f=min(int(frame),len(p)-1);cam.lookat[:]=[p[f,0,0],p[f,0,1],.9]
                renderer.update_scene(data,camera=cam);draw(renderer.scene,p[f],parents,reset=False)
                im=Image.fromarray(renderer.render());d=ImageDraw.Draw(im);d.text((12,12),item['id']+' | original SMPL-X | '+str(round(f/fps,2))+' s',fill='white');writer.append_data(np.asarray(im))
                if f==len(p)//2: im.save(output/(item['id']+'.png'))
        print('rendered',item['id'],flush=True)
    renderer.close()


def view(items,arrays,index,autoplay):
    import mujoco
    import mujoco.viewer
    model=make_model();data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    state={'index':index,'frame':0.,'paused':False,'speed':1.,'changed':True}
    def key(k):
        if k==32:state['paused']=not state['paused']
        elif k in (78,80):state.update(index=(state['index']+(1 if k==78 else -1))%len(items),frame=0.,changed=True)
        elif 49<=k<=57 and k-49<len(items):state.update(index=k-49,frame=0.,changed=True)
        elif k==82:state['frame']=0.
        elif k in (262,263):state['paused']=True;state['frame']=max(0,state['frame']+(1 if k==262 else -1))
        elif k in (61,334):state['speed']=min(4,state['speed']*1.25)
        elif k in (45,333):state['speed']=max(.1,state['speed']/1.25)
    print('Space pause | N/P next/previous | 1-7 select | arrows frame | R restart | +/- speed',flush=True)
    with mujoco.viewer.launch_passive(model,data,key_callback=key) as viewer:
        viewer.cam.distance=3.3;viewer.cam.azimuth=135;viewer.cam.elevation=-15
        previous=time.monotonic();repeat=0
        while viewer.is_running():
            now=time.monotonic();elapsed=now-previous;previous=now
            p,parents,fps=arrays[state['index']]
            if state['changed']:print('PLAY',state['index']+1,items[state['index']]['id'],items[state['index']]['file'],flush=True);state['changed']=False;repeat=0
            if not state['paused']:state['frame']+=elapsed*fps*state['speed']
            if state['frame']>=len(p):
                state['frame']%=len(p);repeat+=1
                if autoplay and repeat>=2:
                    state.update(index=(state['index']+1)%len(items),frame=0.,changed=True);continue
            f=min(int(state['frame']),len(p)-1)
            with viewer.lock():
                viewer.cam.lookat[:]=[p[f,0,0],p[f,0,1],.9]
                draw(viewer.user_scn,p[f],parents)
            viewer.sync();time.sleep(1/120)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--playlist',type=Path,default=DEFAULT)
    parser.add_argument('--model-dir',type=Path,default=MODELS)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--render',action='store_true')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--index',type=int,default=1,help='1-based clip index')
    parser.add_argument('--autoplay',action='store_true')
    args=parser.parse_args()
    if args.prepare:prepare(args.playlist,args.model_dir)
    items=json.loads(args.playlist.read_text());arrays=load(items)
    for item,(p,parents,fps) in zip(items,arrays):
        assert np.isfinite(p).all() and p.shape[1:]==(55,3) and len(parents)==55 and fps>0
        print(item['id'],len(p)/fps,'seconds',flush=True)
    if args.check:return
    if args.render:render(items,arrays,args.playlist.parent/'renders');return
    if not 1<=args.index<=len(items):parser.error('index outside playlist')
    view(items,arrays,args.index-1,args.autoplay)

if __name__=='__main__':main()
