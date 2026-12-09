"""Inspect the exact active manifest, one reference at a time (kinematic only)."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mujoco
import mujoco.viewer
import numpy as np
from checks.check_x2_retarget import load_input


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--index',type=int,default=1)
    parser.add_argument('--speed',type=float,default=1.)
    parser.add_argument('--validate-only',action='store_true')
    parser.add_argument('--no-grid',action='store_true',help='Hide the display-only 25cm world ground grid')
    args=parser.parse_args();manifest=args.manifest.resolve();entries=json.loads(manifest.read_text())['motions']
    if not 1<=args.index<=len(entries) or not np.isfinite(args.speed) or args.speed<=0:parser.error('Invalid index/speed')
    # Validate every referenced file and its exact joint mapping before opening.
    for number,e in enumerate(entries,1):
        p=manifest.parent/e['file'];m,q,t,*_=load_input(p)
        print(f'{number:2d}/{len(entries)} {p.name} | {len(t)} frames | {t[-1]:.2f}s | {p.parent.name}',flush=True)
    if args.validate_only:return
    state=dict(index=args.index-1,frame=0.,paused=False,change=False,speed=args.speed)
    def key(k):
        if k==32:state['paused']=not state['paused']
        elif k in (78,80,266,267):
            state.update(index=(state['index']+(1 if k in (78,267) else -1))%len(entries),frame=0.,change=True)
        elif k in (262,263):state.update(paused=True,frame=max(0.,int(state['frame'])+(1 if k==262 else -1)))
        elif k in (82,268):state['frame']=0.
        elif k==91:state['speed']=max(.125,state['speed']/2)
        elif k==93:state['speed']=min(4.,state['speed']*2)
        elif 49<=k<=57 and k-49<len(entries):state.update(index=k-49,frame=0.,change=True)
    while True:
        p=manifest.parent/entries[state['index']]['file'];m,q,t,*_=load_input(p);d=mujoco.MjData(m);dt=float(t[1]-t[0]);state['change']=False
        with np.load(p,allow_pickle=False) as z:meta=json.loads(z['metadata_json'].item())
        offset=float(meta.get('amp_idle_trim',{}).get('original_time_start_s',0.))
        entry=entries[state['index']]
        version=meta.get('asset_version',p.parent.name)
        review=f" | clip{int(entry['review_id']):02d}" if 'review_id' in entry else ''
        label=f"{version} | {state['index']+1}/{len(entries)} | {entry.get('mode','reference')}{review}"
        print(f"PLAY {state['index']+1}/{len(entries)} {p} | trimmed {offset:.2f}s",flush=True)
        with mujoco.viewer.launch_passive(m,d,key_callback=key) as viewer:
            viewer.cam.distance=2.4;viewer.cam.azimuth=135;viewer.cam.elevation=-18
            viewer.cam.lookat[:]=q[0,:3]+[0,0,.10]
            previous=time.monotonic()
            while viewer.is_running() and not state['change']:
                now=time.monotonic()
                if not state['paused']:state['frame']+=(now-previous)*state['speed']/dt
                previous=now
                if state['paused']:state['frame']=min(state['frame'],len(t)-1)
                else:state['frame']%=len(t)
                frame=int(state['frame']);d.qpos[:]=q[frame];mujoco.mj_forward(m,d)
                with viewer.lock():
                    scene=viewer.user_scn;scene.ngeom=0
                    if not args.no_grid:
                        ground=float(meta.get('ground_z',0.))+0.001
                        center=np.floor(q[0,:2]/.25)*.25
                        for axis in (0,1):
                            for index in range(-16,17):
                                a=np.array([center[0]-4,center[1]-4,ground]);b=np.array([center[0]+4,center[1]+4,ground])
                                a[axis]=b[axis]=center[axis]+index*.25
                                g=scene.geoms[scene.ngeom]
                                major=abs(round(a[axis]*4))%4==0
                                color=np.array([.25,.28,.32,1.]) if major else np.array([.43,.46,.50,1.])
                                mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_LINE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),color)
                                mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_LINE,2. if major else 1.,a,b)
                                scene.ngeom+=1
                viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_100,mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    f"{label}\n{p.name}\nFrame {frame}/{len(t)-1}  t={t[frame]:.2f}/{t[-1]:.2f}s\n{'PAUSED' if state['paused'] else 'PLAY'} {state['speed']:.3g}x",
                    'N/P next/previous | Space pause\nLeft/Right step | R restart | [ / ] speed\n1-9 direct select | PgUp/PgDn previous/next')])
                viewer.sync();time.sleep(1/120)
            if not state['change']:return

if __name__=='__main__':main()
