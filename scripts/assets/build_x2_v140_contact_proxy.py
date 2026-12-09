"""Fit independent v1.4 hand/foot proxies; preserve stock visuals and inertia."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/supermimic_local'))
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__);AppLauncher.add_app_launcher_args(p);a=p.parse_args();app=AppLauncher(a).app
try:
 from pxr import Usd,UsdGeom,UsdPhysics
 from collision_proxy import TARGETS,body_meshes,mesh_points_in_body,segmented_boxes,define_boxes
 asset=ROOT/'source/x2_style_mimic/x2_style_mimic/assets/robots/x2_ultra_v140';src=asset/'x2_ultra_v140.usda';dest=asset/'x2_ultra_v140_proxy.usda'
 if dest.exists():raise FileExistsError(dest)
 original=Usd.Stage.Open(str(src));cache=UsdGeom.XformCache();stage=Usd.Stage.CreateNew(str(dest));root=stage.DefinePrim('/Robot','Xform');root.GetReferences().AddReference(src.name);stage.SetDefaultPrim(root);UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z);UsdGeom.SetStageMetersPerUnit(stage,1.)
 changes=[]
 for name in TARGETS:
  body=next(x for x in original.Traverse() if x.GetName()==name and x.HasAPI(UsdPhysics.RigidBodyAPI));meshes=[m for m in body_meshes(original,body,True) if UsdPhysics.CollisionAPI(m).GetCollisionEnabledAttr().Get()]
  points=np.concatenate([mesh_points_in_body(cache,m,body) for m in meshes]);boxes=segmented_boxes(points,name)
  if len(boxes)!=3:raise ValueError(name)
  for mesh in meshes:
   target=stage.GetPrimAtPath(mesh.GetPath())
   while target.IsInstanceProxy():
    parent=target
    while parent.IsInstanceProxy():parent=parent.GetParent()
    parent.SetInstanceable(False);target=stage.GetPrimAtPath(mesh.GetPath())
   UsdPhysics.CollisionAPI(target).CreateCollisionEnabledAttr().Set(False)
  define_boxes(stage,str(body.GetPath()),boxes)
  changes.append(dict(body=name,path=str(body.GetPath()),disabled_meshes=[str(m.GetPath()) for m in meshes],boxes=boxes,source_vertices=len(points),source_point_sha256=hashlib.sha256(points.tobytes()).hexdigest()))
 for body in original.Traverse():
  if body.HasAPI(UsdPhysics.RigidBodyAPI):
   other=stage.GetPrimAtPath(body.GetPath())
   for key in ('physics:mass','physics:centerOfMass','physics:diagonalInertia','physics:principalAxes'):
    assert body.GetAttribute(key).Get()==other.GetAttribute(key).Get(),(body.GetPath(),key)
 stage.GetRootLayer().Save();report=dict(source=str(src),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),output=str(dest),settings=dict(segments=3,margin_m=.0005,contact_offset_m=.002,rest_offset_m=0.),changes=changes,preserved='visual meshes, joints, explicit mass/COM/inertia and assembly filters')
 # Keep the reference viewer/projector geometry consistent with PhysX.
 import xml.etree.ElementTree as ET
 tree=ET.parse(asset/'mujoco/x2_v140.xml')
 for change in changes:
  body=next(b for b in tree.getroot().iter('body') if b.get('name')==change['body'])
  for geom in body.findall('geom'):
   geom.set('contype','0');geom.set('conaffinity','0');geom.set('group','1')
  for i,box in enumerate(change['boxes']):
   ET.SubElement(body,'geom',name=f"{change['body']}_ContactProxy_{i}",type='box',pos=' '.join(map(str,box['center'])),size=' '.join(map(str,box['half_size'])),contype='1',conaffinity='1',group='3',density='0',margin='.002',gap='0')
 ET.indent(tree,space='  ');tree.write(asset/'mujoco/x2_v140_proxy.xml',encoding='unicode')
 report['mujoco_model']=str(asset/'mujoco/x2_v140_proxy.xml')
 (asset/'contact_proxy.json').write_text(json.dumps(report,indent=2)+'\n');print('BUILT',dest,flush=True)
finally:app.close()
