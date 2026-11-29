"""UMR candidate with explicit source-heading target, inspired by GMR frame tasks."""
import os,sys,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
UMR=Path('/home/panda/robotics_ws/retarget/UMR');OLD=ROOT/'logs/retarget/bml_umr_x2_20261129';OUT=ROOT/'logs/retarget/bml_umr_x2_v2_20261129'
PY='/home/panda/miniconda3/envs/umr/bin/python'
if '--solve' in sys.argv:
    sys.path.insert(0,str(UMR/'scripts'));sys.path.insert(0,str(UMR))
    source=(UMR/'scripts/retarget_smpl_to_humanoid_surface_vector_x2.py').read_text()
    start=source.index('        if qpos_prev is not None and root_rotation_cost > 0.0:')
    stop=source.index('            # Measure rotation error',start)
    source=source[:start]+'''        if root_rotation_cost > 0.0:
            target = qpos.copy()
            target[3:7] = args._bml_source_heading

'''+source[stop:]
    needle='            q_opt, cost = solve_frame_body_segment_qp('
    assert source.count(needle)==1
    source=source.replace(needle,'''            args._bml_source_heading = common.source_qpos_body_heading(
                joints_scaled[out_idx], source_joint_names)
'''+needle)
    sys.argv=[str(UMR/'scripts/retarget_smpl_to_humanoid_surface_vector_x2.py'),*sys.argv[sys.argv.index('--solve')+1:]]
    ns={'__name__':'__main__','__file__':str(UMR/'scripts/retarget_smpl_to_humanoid_surface_vector_x2.py')}
    exec(compile(source,ns['__file__'],'exec'),ns)
else:
    OUT.mkdir(exist_ok=True,parents=True)
    items=json.loads((OLD/'source_playlist.json').read_text());(OUT/'source_playlist.json').write_text(json.dumps(items,indent=2))
    env=os.environ.copy();env.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MUJOCO_GL='egl',PYTHONUNBUFFERED='1')
    for item in items:
        name=item['id'];folder=OUT/name;folder.mkdir(exist_ok=True)
        cfg=json.loads((OLD/name/'config.json').read_text())
        cfg['retarget']['out']=str(folder/(name+'_umr_x2_30hz.npz'))
        cfg['retarget']['source_ground_align']='global_foot_joint'
        cfg['solver']={'root_rotation_prediction_cost':1000.,'ground_contact_anchor_cost':100.,'ground_contact_map_cost':100.,'ground_contact_map_snap_threshold':.03,'iters':4}
        path=folder/'config.json';path.write_text(json.dumps(cfg,indent=2))
        print('START',name,flush=True)
        with (folder/'retarget.log').open('w') as log:r=subprocess.run([PY,str(Path(__file__).resolve()),'--solve','--config',str(path)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        print('END',name,r.returncode,flush=True)
        if r.returncode:print((folder/'retarget.log').read_text()[-1500:],flush=True)
