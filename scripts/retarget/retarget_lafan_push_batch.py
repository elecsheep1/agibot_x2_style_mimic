"""Retarget selected LAFAN BVH through reviewed SMPL-X mapping and existing UMR slots.
Resume at file boundaries; sources and training manifests never overwritten.
"""
from pathlib import Path
import json,os,subprocess,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'data/motions/lafan_standingandrecovery';WORK=OUT/'work';UMR=Path('/home/panda/robotics_ws/retarget/UMR');OLD=Path('/home/panda/robotics_ws/retarget/motion_data/lafan1/umr_getup')
ENV=os.environ.copy();ENV.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MUJOCO_GL='egl',PYTHONUNBUFFERED='1')
def run(cmd,log,allowed=(0,)):
 with Path(log).open('w') as f:r=subprocess.run([str(x) for x in cmd],cwd=ROOT,env=ENV,stdout=f,stderr=subprocess.STDOUT)
 if r.returncode not in allowed:raise RuntimeError(f'{log}: exit {r.returncode}\n'+Path(log).read_text()[-1800:])
 return r.returncode

def main():
 sys.path[:0]=[str(UMR/"scripts"),str(ROOT/"scripts/retarget")]
 from umr_x2_pipeline import isolate_xml
 records=[]
 for item in json.loads((OUT/'source_playlist.json').read_text()):
  if '--skip08' in sys.argv and item['review_id']==8:continue
  name=f"clip{item['review_id']:02d}_{item['name']}";folder=WORK/name;folder.mkdir(exist_ok=True)
  frames=item['frames'];smplname=name+f'_0_{frames-1}';smpl=folder/(smplname+'.npz')
  if not smpl.exists():run([sys.executable,ROOT/'scripts/retarget/prepare_lafan_push_smplx.py',smplname,'--bvh',Path(item['file']).with_suffix('.bvh'),'--out-dir',folder],folder/'smplx.log')
  xml=folder/"model/robot.xml"
  if not xml.exists():xml=isolate_xml(Path("/home/panda/robotics_ws/retarget/GMR/assets/agibot_x2/x2_mocap.xml"),folder)
  config=dict(extends=str(UMR/'robot_configs/humanoid_retarget_agibot_x2.json'),smplx_model_dir=str(UMR/'smpl'),robot=dict(xml=str(xml)),motion=dict(data=str(smpl),seq_key=smplname,start=0,end=-1,stride=1,max_frames=0),correspondence=dict(slots=str(OLD/'correspondence/correspondence_slots_final.npz')),retarget=dict(out=str(folder/'raw.npz'),smplx_device='cpu',smplx_batch_size=32,smplx_batch_size_max=64),view=dict(enabled=False))
  cfg=folder/'config.json';cfg.write_text(json.dumps(config,indent=2))
  print('START',name,frames,flush=True)
  if not (folder/'raw.npz').exists():run([sys.executable,UMR/'scripts/retarget_smpl_to_humanoid_surface_vector_x2.py','--config',cfg],folder/'retarget.log')
  if '--raw-only' in sys.argv:continue
  refined=folder/'refined'
  if not (refined/'smooth.npz').exists():
   try:run([sys.executable,ROOT/'scripts/retarget/umr_x2_pipeline.py','refine','--input',folder/'raw.npz','--output',refined],folder/'refine.log')
   except RuntimeError:
    if not (refined/'smooth.npz').exists():raise
  if not (refined/'repaired.npz').exists():
   local=refined/'local.npz'
   if not local.exists():run([sys.executable,ROOT/'scripts/retarget/repair_lafan_push_local.py',refined/'smooth.npz',local],folder/'repair_local.log')
   run([sys.executable,UMR/'scripts/repair_x2_reference_collisions.py','--input',local,'--output',refined/'repaired.npz'],folder/'repair_local_final.log')
  final=OUT/('x2_'+name+'_umr_50hz.npz')
  if not final.exists():run([sys.executable,ROOT/'scripts/retarget/convert_umr_x2_reference.py','--input',refined/'repaired.npz','--output',final,'--fps','50'],folder/'convert.log')
  qa=folder/'qa50'
  code=run([sys.executable,ROOT/'scripts/checks/check_x2_retarget.py','--motion',final,'--output-dir',qa],folder/'qa50.log',allowed=(0,1)) if not qa.exists() else None
  records.append(dict(review_id=item['review_id'],mode=item['mode'],file=final.name,source=item,work=str(folder),qa_exit_code=code,status='offline_candidate_not_dynamic_accepted'))
  (OUT/'conversion_report.json').write_text(json.dumps(records,indent=2));print('DONE',name,final,flush=True)
 if '--raw-only' in sys.argv:return
 (OUT/'motions.json').write_text(json.dumps(dict(motions=[dict(file=r['file'],mode=r['mode'],weight=1.0,review_id=r['review_id']) for r in records]),indent=2))
if __name__=='__main__':main()
