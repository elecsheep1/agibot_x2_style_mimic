"""Reusable local SMPL-X -> X2 UMR retarget, refine and offline QA pipeline.

Requires the local UMR checkout and its Python environment. All outputs are new;
source motions, UMR code, robot assets and training manifests are not modified.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

PROJECT=Path(__file__).resolve().parents[2]
DEFAULT_UMR=Path('/home/panda/robotics_ws/retarget/UMR')


def run(cmd,log,env,allowed=(0,)):
    log=Path(log)
    with log.open('w') as stream:
        result=subprocess.run([str(x) for x in cmd],env=env,cwd=PROJECT,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode not in allowed:
        raise RuntimeError(f'Command exited {result.returncode}; inspect {log}\n'+log.read_text()[-1800:])
    return result.returncode


def new_directory(path):
    path=path.expanduser().resolve()
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {path}; choose a new directory')
    path.mkdir(parents=True,exist_ok=True)
    return path


def heading_patch(text):
    """Fail closed if local UMR changes, rather than silently using a stale patch."""
    begin='        if qpos_prev is not None and root_rotation_cost > 0.0:'
    end='            # Measure rotation error'
    call='            q_opt, cost = solve_frame_body_segment_qp('
    if text.count(begin)!=1 or text.count(end)!=1 or text.count(call)!=1:
        raise ValueError('UMR solver layout changed; source-heading adapter needs review')
    start=text.index(begin);stop=text.index(end,start)
    text=text[:start]+'''        if root_rotation_cost > 0.0:
            target = qpos.copy()
            target[3:7] = args._pipeline_source_heading

'''+text[stop:]
    return text.replace(call,'''            args._pipeline_source_heading = common.source_qpos_body_heading(
                joints_scaled[out_idx], source_joint_names)
'''+call)


def worker(args):
    umr=args.umr_root.resolve();script=umr/'scripts/retarget_smpl_to_humanoid_surface_vector_x2.py'
    sys.path[:0]=[str(umr/'scripts'),str(umr)]
    source=script.read_text()
    if args.source_heading:source=heading_patch(source)
    sys.argv=[str(script),'--config',str(args.config.resolve())]
    exec(compile(source,str(script),'exec'),{'__name__':'__main__','__file__':str(script)})


def isolate_xml(source,out):
    from x2_model_preparation import absolutize_asset_paths
    folder=out/'model';folder.mkdir();resources=folder/'resources';resources.mkdir()
    tree=ET.parse(source);absolutize_asset_paths(tree.getroot(),source)
    # Avoid the legacy UMR loader's absolute '/assets/' rewrite.
    for i,element in enumerate(tree.getroot().findall('./asset/*')):
        if element.get('file'):
            src=Path(element.get('file'));dest=resources/(str(i)+'_'+src.name)
            shutil.copy2(src,dest);element.set('file',str(dest))
    if tree.getroot().findall('./include'):
        raise ValueError('Included MJCF files require manual flattening before isolation')
    dest=folder/'robot.xml';tree.write(dest,encoding='unicode');return dest


def motion_slice(path,start,end,target_fps):
    import numpy as np
    with np.load(path,allow_pickle=False) as z:
        if 'poses' not in z or z['poses'].ndim!=2 or z['poses'].shape[1]!=165:
            raise ValueError('This entry accepts AMASS SMPL-X poses [T,165]; convert other formats explicitly')
        key='mocap_frame_rate' if 'mocap_frame_rate' in z else 'mocap_framerate'
        fps=float(z[key]);frames=len(z['poses'])
    if not math.isfinite(fps) or fps<=0 or not math.isfinite(target_fps) or target_fps<=0:
        raise ValueError('Source and target FPS must be positive finite values')
    ratio=fps/target_fps;stride=round(ratio)
    if stride<1 or abs(stride-ratio)>1e-6:
        raise ValueError('Target FPS must divide source FPS exactly; interpolation is not implicit')
    if not math.isfinite(start) or start<0 or (end is not None and (not math.isfinite(end) or end<=start)):
        raise ValueError('Require finite 0 <= start < end')
    if end is not None and end>frames/fps+1e-6:raise ValueError('End time exceeds source duration')
    first=round(start*fps);last=frames if end is None else round(end*fps)
    if len(range(first,last,stride))<5:raise ValueError('Clip needs at least 5 output frames')
    return {'start':first,'end':last,'stride':stride},fps


def native_audit(p,out,env,contacts=None):
    cmd=[sys.executable,PROJECT/'scripts/checks/check_x2_retarget.py','--motion',p,'--output-dir',out]
    if contacts:cmd+=['--contacts',contacts]
    code=run(cmd,Path(out).parent/(Path(out).name+'.log'),env,allowed=(0,1))
    return {'exit_code':code,'report':str(Path(out)/'report.md')}


def temporal(q,fps):
    import numpy as np
    # Scalar hinge joints only; no quaternion-component differencing.
    v=np.diff(q[:,7:],axis=0)*fps;a=np.diff(v,axis=0)*fps;j=np.diff(a,axis=0)*fps
    return {name:{'rms':float(np.sqrt(np.mean(x*x))),'max':float(np.abs(x).max())} for name,x in [('velocity',v),('acceleration',a),('jerk',j)]}


def refine(source,out,args,env):
    import numpy as np
    import mujoco
    from smpl_surface_retarget_common import lqr_smooth_qpos_sequence
    with np.load(source,allow_pickle=True) as z:payload={k:z[k].copy() for k in z.files}
    q=np.asarray(payload['qpos'],dtype=float);fps=float(np.asarray(payload['fps']).reshape(-1)[0]);xml=Path(str(payload['robot_xml'].item()))
    if not xml.is_absolute():xml=(source.parent/xml).resolve()
    payload['robot_xml']=np.array(str(xml))
    m=mujoco.MjModel.from_xml_path(str(xml))
    if q.ndim!=2 or q.shape[1]!=m.nq or len(q)<5 or not np.isfinite(q).all() or fps<=0 or not math.isfinite(fps):raise ValueError('Invalid raw UMR qpos/FPS')
    if m.jnt_type[0]!=mujoco.mjtJoint.mjJNT_FREE or any(m.jnt_type[k]!=mujoco.mjtJoint.mjJNT_HINGE for k in range(1,m.njnt)):raise ValueError('Expected X2 free root followed by hinge joints')
    if not np.allclose(np.linalg.norm(q[:,3:7],axis=1),1,atol=1e-4):raise ValueError('Root quaternion must be unit length')
    payload['qpos']=lqr_smooth_qpos_sequence(m,q,range(7,m.nq),data_cost=1.,acceleration_cost=args.acceleration_cost,jerk_cost=args.jerk_cost,include_root_translation=True).astype(np.float32)
    payload['smoothing_source']=np.array(str(source));smooth=out/'smooth.npz';np.savez_compressed(smooth,**payload)
    final=out/'repaired.npz'
    run([sys.executable,args.umr_root/'scripts/repair_x2_reference_collisions.py','--input',smooth,'--output',final],out/'repair.log',env)
    with np.load(final,allow_pickle=True) as z:after=z['qpos'].copy()
    b=temporal(q,fps);a=temporal(after,fps)
    change=float(np.abs(after[:,7:]-q[:,7:]).max())
    record={'before':b,'after':a,'max_joint_change_rad':change,'root_rotation_unchanged':bool(np.allclose(q[:,3:7],after[:,3:7])),
        'temporal_improvement':a['jerk']['rms']<b['jerk']['rms'] and a['acceleration']['rms']<b['acceleration']['rms'],
        'pose_change_within_budget':change<=args.max_joint_change,'source':str(source),'candidate':str(final),'smoothing_acceleration_cost':args.acceleration_cost,'smoothing_jerk_cost':args.jerk_cost,
        'warning':'Temporal improvement is not contact or dynamics acceptance. Review both QA reports.'}
    record['before_qa']=native_audit(source,out/'qa_before',env,args.contacts)
    record['after_qa']=native_audit(final,out/'qa_after',env,args.contacts)
    record['eligible_for_manual_review']=record['temporal_improvement'] and record['pose_change_within_budget'] and record['after_qa']['exit_code']==0
    (out/'comparison.json').write_text(json.dumps(record,indent=2));return record


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['retarget','refine','check','_worker'])
    ap.add_argument('--input',type=Path);ap.add_argument('--output',type=Path)
    ap.add_argument('--umr-root',type=Path,default=DEFAULT_UMR)
    ap.add_argument('--config',type=Path);ap.add_argument('--model-dir',type=Path)
    ap.add_argument('--start',type=float,default=0.);ap.add_argument('--end',type=float)
    ap.add_argument('--fps',type=float,default=30.);ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--source-heading',action='store_true',help='Upright locomotion only; locks root tilt upright and tracks heading, not full root orientation')
    ap.add_argument('--heading-cost',type=float,default=100000.)
    ap.add_argument('--contacts',type=Path,help='Explicit left/right stance intervals in seconds for QA')
    ap.add_argument('--acceleration-cost',type=float,default=2.);ap.add_argument('--jerk-cost',type=float,default=1.)
    ap.add_argument('--max-joint-change',type=float,default=.15)
    args=ap.parse_args();args.umr_root=args.umr_root.expanduser().resolve()
    if args.stage=='_worker':worker(args);return
    if args.input is None or args.output is None:ap.error('--input and --output are required')
    source=args.input.expanduser().resolve()
    if not source.is_file():ap.error(f'Input does not exist: {source}')
    if not args.umr_root.is_dir():ap.error('UMR root does not exist')
    for value in [args.acceleration_cost,args.jerk_cost,args.heading_cost,args.max_joint_change]:
        if not math.isfinite(value) or value<0:ap.error('Costs and budgets must be finite and nonnegative')
    sys.path[:0]=[str(args.umr_root/'scripts'),str(args.umr_root)]
    out=new_directory(args.output);env=os.environ.copy();env.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MUJOCO_GL='egl',PYTHONUNBUFFERED='1')
    (out/'request.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},indent=2))
    if args.stage=='check':
        record=native_audit(source,out/'qa',env,args.contacts);print(json.dumps(record,indent=2));raise SystemExit(record['exit_code'])
    if args.stage=='refine':
        print(json.dumps(refine(source,out,args,env),indent=2));return
    if args.config is None or args.model_dir is None:ap.error('retarget requires --config and --model-dir')
    from humanoid_retarget_config import load_config,resolve_path
    cfg=load_config(args.config.resolve());robot_xml=resolve_path(cfg['robot']['xml'],cfg)
    selection,fps=motion_slice(source,args.start,args.end,args.fps)
    if cfg['robot']['name']!='agibot_x2':raise ValueError('This pipeline and geometry repair are X2-specific')
    xml=isolate_xml(robot_xml,out)
    runtime={'extends':str(args.config.resolve()),'smplx_model_dir':str(args.model_dir.resolve()),'robot':{'xml':str(xml)},
        'motion':{'data':str(source),'seq_key':source.stem,**selection,'max_frames':0},
        'correspondence':{'dataset':{'out':str(out/'correspondence.npz')},'train':{'out_dir':str(out/'correspondence'),'device':args.device},'slots':str(out/'correspondence/correspondence_slots_final.npz')},
        'retarget':{'out':str(out/'raw.npz'),'smplx_device':'cpu','smplx_batch_size':32},'view':{'enabled':False}}
    if args.source_heading:runtime['solver']={'root_rotation_prediction_cost':args.heading_cost,'iters':8}
    config=out/'config.json';config.write_text(json.dumps(runtime,indent=2))
    for stage in ['build','train']:
        print('START',stage,flush=True);run([sys.executable,args.umr_root/'scripts/humanoid_retarget_pipeline.py','--config',config,'--stage',stage],out/(stage+'.log'),env)
    cmd=[sys.executable,Path(__file__).resolve(),'_worker','--umr-root',args.umr_root,'--config',config]
    if args.source_heading:cmd+=['--source-heading']
    run(cmd,out/'retarget.log',env)
    record=refine(out/'raw.npz',out,args,env)
    record['source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest();record['umr_solver_sha256']=hashlib.sha256((args.umr_root/'scripts/retarget_smpl_to_humanoid_surface_vector_x2.py').read_bytes()).hexdigest()
    (out/'result.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))


if __name__=='__main__':
    try:main()
    except (ValueError,FileNotFoundError,FileExistsError,RuntimeError) as e:raise SystemExit(str(e))
