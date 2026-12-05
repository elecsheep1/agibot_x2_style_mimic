"""Preview original LAFAN push/recovery skeletons. N/B: clip, arrows: step, PgUp/PgDn: seek 10s."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import mujoco


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speed',type=float,default=1.)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--playlist',type=Path,default=Path(__file__).resolve().parents[2]/'logs/analysis/lafan_push_preview/playlist.json')
    args=parser.parse_args()
    if not np.isfinite(args.speed) or args.speed<=0:parser.error('speed must be positive')
    items=json.loads(args.playlist.read_text());clips=[]
    for item in items:
        with np.load(item['file']) as z:clips.append((z['positions'].copy(),z['parents'].copy(),z['bones'].tolist(),float(z['fps'])))
    model=mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 4"/><geom type="plane" size="0 0 .1" rgba=".2 .24 .3 1"/></worldbody></mujoco>')
    data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    state=dict(index=0,frame=0.,paused=False)
    def draw(scene):
        points,parents,names,fps=clips[state['index']];f=min(int(state['frame']),len(points)-1);scene.ngeom=0
        for i,parent in enumerate(parents):
            if parent<0:continue
            color=[.97,.76,.27,1] if names[i].startswith('Left') else [.29,.76,.93,1] if names[i].startswith('Right') else [.9,.9,.9,1]
            geom=scene.geoms[scene.ngeom];mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.asarray(color));mujoco.mjv_connector(geom,mujoco.mjtGeom.mjGEOM_CAPSULE,.018,points[f,parent],points[f,i]);scene.ngeom+=1
        return points[f,0],fps
    def announce():print(f"[{state['index']+1}/{len(items)}] {items[state['index']]['name']}",flush=True)
    def key(k):
        if k==32:state['paused']=not state['paused']
        elif k in (78,66):state.update(index=(state['index']+(1 if k==78 else -1))%len(items),frame=0.);announce()
        elif k==82:state['frame']=0.
        elif k in (262,263,266,267):
            fps=clips[state['index']][3];delta={262:1,263:-1,266:10*fps,267:-10*fps}[k];state['frame']=float(np.clip(state['frame']+delta,0,len(clips[state['index']][0])-1))
            if k in (262,263):state['paused']=True
    if args.check:
        scene=mujoco.MjvScene(model,maxgeom=200)
        for i,clip in enumerate(clips):
            state['index']=i
            for f in (0,len(clip[0])//2,len(clip[0])-1):state['frame']=f;draw(scene)
            print('PASS',items[i]['name'],len(clip[0]))
        return
    from mujoco import viewer
    print('Space pause; N next; B previous; arrows single frame; PgUp +10s; PgDn -10s; R restart. Original human motion, no robot retargeting.',flush=True);announce()
    with viewer.launch_passive(model,data,key_callback=key) as v:
        v.cam.distance=4.;v.cam.azimuth=135;v.cam.elevation=-18;previous=time.monotonic()
        while v.is_running():
            now=time.monotonic();clip=clips[state['index']]
            if not state['paused']:state['frame']=(state['frame']+(now-previous)*clip[3]*args.speed)%len(clip[0])
            previous=now
            with v.lock():
                root,_=draw(v.user_scn);v.cam.lookat[:]=[root[0],root[1],.8]
            item=items[state['index']]
            number=item.get('review_id',state['index']+1)
            v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150,
                         mujoco.mjtGridPos.mjGRID_TOPLEFT,
                         f"CLIP #{number:02d} | {item.get('mode','original').upper()}\n{item['name']}\nTime {state['frame']/clip[3]:.2f} / {(len(clip[0])-1)/clip[3]:.2f} s",
                         "N: next | B: previous\nSpace: pause | R: replay\nLeft/Right: frame"))
            v.sync();time.sleep(1/120)

if __name__=='__main__':main()
