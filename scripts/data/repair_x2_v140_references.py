"""Project migrated v1.4 references onto floor/self-collision constraints.

Writes a separate corrected dataset; never changes the kinematic inputs.
"""
import json,os,subprocess,sys,argparse
from pathlib import Path
import numpy as np,mujoco
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from checks.check_x2_retarget import load_input
from retarget.convert_umr_x2_reference import convert
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'data/motions/x2_v140'
OUT=ROOT/'data/motions/x2_v140_repaired'

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,default=SOURCE);parser.add_argument('--output-dir',type=Path,default=OUT);parser.add_argument('--model',type=Path,default=ROOT/'source/x2_style_mimic/x2_style_mimic/assets/robots/x2_ultra_v140/mujoco/x2_v140.xml');a=parser.parse_args()
 a.source=a.source.resolve();output=a.output_dir.resolve();work=output/'work';output.mkdir(exist_ok=True);work.mkdir(exist_ok=True)
 asset=ROOT/'source/x2_style_mimic/x2_style_mimic/assets/robots/x2_ultra_v140'
 xml=a.model.resolve();model=mujoco.MjModel.from_xml_path(str(xml));names=[model.joint(j).name for j in range(1,model.njnt)]
 def name(i):return 'base_link' if model.body(i).name=='pelvis' else model.body(i).name
 adjacency=[[name(i),name(int(model.body_parentid[i]))] for i in range(1,model.nbody) if model.body_parentid[i]]
 filters=[[('base_link' if p[k]=='pelvis' else p[k]) for k in ('body_a','body_b')] for p in json.loads((asset/'assembly_filters.json').read_text())['pairs']]
 exclusions=work/'exclusions.json';exclusions.write_text(json.dumps(dict(adjacent_pairs=adjacency,filtered_pairs=filters)))
 env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MUJOCO_GL='egl')
 report=[];done={}
 for manifest_path in sorted(a.source.glob('motions*.json')):
  manifest_name=manifest_path.name
  manifest=json.loads((a.source/manifest_name).read_text())
  for entry in manifest['motions']:
   source=a.source/entry['file'];dest=output/entry['file'];dest.parent.mkdir(exist_ok=True)
   if entry['file'] not in done:
    m,q,t,*_=load_input(source,xml);raw=work/(source.stem+'_raw.npz');projected=work/(source.stem+'_projected.npz')
    np.savez_compressed(raw,qpos=q,fps=np.array([50.]),frame_ids=np.arange(len(q)),robot_xml=np.array(str(xml)),robot_joint_names=np.asarray(names),ground_z=np.array([0.]))
    if not projected.exists():
     with (work/(source.stem+'.log')).open('w') as log:
      r=subprocess.run([sys.executable,str(ROOT/'scripts/retarget/project_lafan_temporal_geometry.py'),'--input',str(raw),'--output',str(projected),'--exclusions',str(exclusions),'--allow-inward-hip-roll','--minimum-ground-clearance','0.0'],env=env,stdout=log,stderr=subprocess.STDOUT)
     if r.returncode:raise RuntimeError(f'Projection failed: {source.name}; see work log')
    converted=convert(projected,50.)
    meta=json.loads(converted['metadata_json'].item());meta.update(asset_version='X2-Ultra v1.4.0'+(' contact proxy' if 'proxy' in xml.name else ''),isaac_root_frame='pelvis',migration_source=str(source.relative_to(ROOT)),status='geometry_projected_pending_physics_validation');converted['metadata_json']=np.array(json.dumps(meta));np.savez_compressed(dest,**converted)
    result=json.loads(projected.with_suffix('.repair.json').read_text());report.append(result);done[entry['file']]=True
    (output/'repair_report.json').write_text(json.dumps(dict(complete=False,clips=report),indent=2)+'\n');print('REPAIRED',len(done),source.name,flush=True)
  (output/manifest_name).write_text(json.dumps(manifest,indent=2)+'\n')
 (output/'repair_report.json').write_text(json.dumps(dict(complete=True,training_ready=False,clips=report),indent=2)+'\n')
if __name__=='__main__':main()
