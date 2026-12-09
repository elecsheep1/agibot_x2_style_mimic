"""Apply measured assembly-neighbour filters to the v1.4 composition layer only."""
import argparse,json,hashlib
from pathlib import Path
from isaaclab.app import AppLauncher
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--evidence',type=Path,default=ROOT/'logs/migration_v140/asset_check.json')
AppLauncher.add_app_launcher_args(p);a=p.parse_args();app=AppLauncher(a).app
try:
 from pxr import Usd,UsdPhysics,UsdGeom
 asset=ROOT/'source/x2_style_mimic/x2_style_mimic/assets/robots/x2_ultra_v140/x2_ultra_v140.usda'
 report=json.loads(a.evidence.read_text());assert report['complete']
 pairs=[('pelvis','left_hip_roll_link'),('pelvis','right_hip_roll_link'),
        ('left_knee_link','left_ankle_roll_link'),('right_knee_link','right_ankle_roll_link'),
        ('waist_yaw_link','torso_link'),('torso_link','head_pitch_link'),
        ('left_wrist_yaw_link','left_wrist_roll_link'),('right_wrist_yaw_link','right_wrist_roll_link')]
 backup=asset.with_name('x2_ultra_v140.before_assembly_filters.usda')
 if backup.exists():raise FileExistsError(backup)
 backup.write_bytes(asset.read_bytes())
 stage=Usd.Stage.Open(str(asset));UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z);UsdGeom.SetStageMetersPerUnit(stage,1.)
 bodies={prim.GetName():prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)};evidence=[]
 for x,y in pairs:
  hits=[dict(case=c['label'],force_n=h['force_n']) for c in report['cases'] for h in c['contacts'] if {h['a'],h['b']}=={x,y}]
  if not hits:raise ValueError(f'Pair not confirmed by GPU audit: {x}, {y}')
  UsdPhysics.FilteredPairsAPI.Apply(bodies[x]).CreateFilteredPairsRel().AddTarget(bodies[y].GetPath())
  evidence.append(dict(body_a=x,body_b=y,observed_cases=len(hits),examples=hits[:4]))
 stage.GetRootLayer().Save()
 (asset.parent/'assembly_filters.json').write_text(json.dumps(dict(evidence_file=str(a.evidence),before_sha256=hashlib.sha256(backup.read_bytes()).hexdigest(),after_sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),pairs=evidence,note='Measured short-chain assembly interference; non-neighbour collisions remain enabled'),indent=2)+'\n')
 print('Applied',len(pairs),'measured assembly filters',flush=True)
finally:app.close()
