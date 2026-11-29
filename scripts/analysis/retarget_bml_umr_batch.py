"""Run the official local UMR X2 surface-vector workflow on the BML shortlist."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time
import xml.etree.ElementTree as ET
import numpy as np

PROJECT=Path(__file__).resolve().parents[2]
UMR=Path('/home/panda/robotics_ws/retarget/UMR')
PYTHON=Path('/home/panda/miniconda3/envs/umr/bin/python')
DEFAULT_OUT=PROJECT/'logs/retarget/bml_umr_x2_20261129'


def initialize(out):
    out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(UMR/'scripts'))
    from x2_model_preparation import absolutize_asset_paths
    source=Path('/home/panda/robotics_ws/retarget/GMR/assets/agibot_x2/x2_mocap.xml')
    modeldir=out/'models';modeldir.mkdir(exist_ok=True)
    tree=ET.parse(source);absolutize_asset_paths(tree.getroot(),source)
    resources=modeldir/'resources';resources.mkdir(exist_ok=True)
    # UMR's legacy loader rewrites absolute /assets/ paths. Use an isolated copy.
    for index,element in enumerate(tree.getroot().findall('./asset/*')):
        if element.get('file'):
            original=Path(element.get('file'));target=resources/(str(index)+'_'+original.name)
            if not target.exists():shutil.copy2(original,target)
            element.set('file',str(target))
    xml=modeldir/'x2_source.xml';tree.write(xml,encoding='unicode')
    playlist=json.loads((PROJECT/'logs/analysis/bml_preview_20261129/playlist.json').read_text())
    configs=[]
    for item in playlist:
        name=item['id'];folder=out/name;folder.mkdir(exist_ok=True)
        with np.load(item['file']) as z:
            fps=float(z['mocap_frame_rate']);n=len(z['trans'])
        cfg={
            'extends':str(UMR/'robot_configs/humanoid_retarget_agibot_x2.json'),
            'smplx_model_dir':'/home/panda/robotics_ws/retarget/GMR/assets/body_models/smplx',
            'robot':{'xml':str(xml)},
            'motion':{'data':item['file'],'seq_key':Path(item['file']).stem,
                'start':round(item.get('start',0)*fps),
                'end':min(n,round(item.get('end',n/fps)*fps)),
                'stride':4,'max_frames':0},
            'correspondence':{'dataset':{'out':str(folder/'correspondence.npz')},
                'train':{'out_dir':str(folder/'correspondence'),'device':'cuda'},
                'slots':str(folder/'correspondence/correspondence_slots_final.npz')},
            'retarget':{'out':str(folder/(name+'_umr_x2_30hz.npz')),
                'smplx_device':'cpu','smplx_batch_size':32},
            'view':{'enabled':False},
        }
        path=folder/'config.json';path.write_text(json.dumps(cfg,indent=2));configs.append((name,path))
    (out/'source_playlist.json').write_text(json.dumps(playlist,indent=2))
    return configs


def run(out,only=None):
    configs=initialize(out);env=os.environ.copy()
    env.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MUJOCO_GL='egl',MPLCONFIGDIR='/tmp/bml_umr_matplotlib',PYTHONUNBUFFERED='1')
    state={}
    status=out/'status.json'
    if status.exists():state=json.loads(status.read_text())
    for name,cfg in configs:
        if only and name not in only:continue
        folder=cfg.parent;result=folder/(name+'_umr_x2_30hz.npz')
        stages=[('build',[str(PYTHON),str(UMR/'scripts/humanoid_retarget_pipeline.py'),'--config',str(cfg),'--stage','build']),
                ('train',[str(PYTHON),str(UMR/'scripts/humanoid_retarget_pipeline.py'),'--config',str(cfg),'--stage','train']),
                ('retarget',[str(PYTHON),str(UMR/'scripts/retarget_smpl_to_humanoid_surface_vector_x2.py'),'--config',str(cfg)])]
        state.setdefault(name,{})
        for stage,cmd in stages:
            if stage=='retarget' and result.exists():
                with np.load(result,allow_pickle=True) as z:
                    if 'qpos' in z and np.isfinite(z['qpos']).all():
                        print(name,stage,'existing',flush=True);continue
            print('START',name,stage,flush=True)
            state[name].update(stage=stage,status='running');status.write_text(json.dumps(state,indent=2));t=time.time()
            with (folder/(stage+'.log')).open('w') as log:
                proc=subprocess.run(cmd,cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT)
            state[name].update(seconds=round(time.time()-t,2),returncode=proc.returncode,status='ok' if proc.returncode==0 else 'failed')
            status.write_text(json.dumps(state,indent=2))
            print('END',name,stage,proc.returncode,state[name]['seconds'],flush=True)
            if proc.returncode:break
        else:
            state[name]['status']='complete';status.write_text(json.dumps(state,indent=2))
    print(json.dumps(state,indent=2),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,default=DEFAULT_OUT);ap.add_argument('--only',nargs='+');args=ap.parse_args();run(args.out.resolve(),args.only)
