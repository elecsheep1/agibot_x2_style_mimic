"""Isolated v1.4 hand/foot contact audit: raw surface AND actual cooked shape.
No policy, joints, assistance, asset modification, or training. Mirrors the old
750 x 2 ms, 1 kg free-fall/100 N pressure protocol; negative-clearance seeds are
reported separately and must not be mistaken for newly developed penetration.
"""
import argparse,json,sys,hashlib,itertools
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/supermimic_local'))
from train_aligned import launcher_api

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--orientations',type=Path,default=ROOT/'scripts/supermimic_local/fixtures/ground_contact_orientations.json')
 p.add_argument('--usd',type=Path,default=ROOT/'source/x2_style_mimic/x2_style_mimic/assets/robots/x2_ultra_v140/x2_ultra_v140.usda')
 p.add_argument('--position-iterations',type=int,default=8);p.add_argument('--velocity-iterations',type=int,default=4)
 p.add_argument('--solver',choices=['pgs','tgs'],default='pgs');p.add_argument('--ground',choices=['plane','box'],default='plane');p.add_argument('--shape',choices=['convex','box','proxy'],default='convex');p.add_argument('--lock-rotation',action='store_true');p.add_argument('--orientation-grid',action='store_true');p.add_argument('--random-directions',type=int,default=0);p.add_argument('--output',type=Path,required=True)
 launcher=launcher_api();launcher.add_launcher_args(p);a=launcher.parse_args(p)
 import torch,warp as wp
 import omni.usd
 from omni.physx import get_physx_cooking_interface
 from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,Gf,UsdUtils,PhysicsSchemaTools
 from scipy.spatial import ConvexHull
 from scipy.spatial.transform import Rotation
 import isaaclab.sim as sim_utils
 from isaaclab_physx.physics import PhysxManager,PhysxCfg
 from x2_style_mimic.utils.rotation import rotate_vector
 if a.output.exists():raise FileExistsError(a.output)
 source_sha=hashlib.sha256(a.usd.read_bytes()).hexdigest()
 cfg=sim_utils.SimulationCfg(dt=.002,device=a.device or 'cuda:0',physics=PhysxCfg(solver_type=0 if a.solver=='pgs' else 1))
 with launcher.launch_simulation(SimpleNamespace(sim=cfg),a):
  sim=sim_utils.SimulationContext(cfg)
  try:
   stage=omni.usd.get_context().get_stage()
   if a.ground=='plane':ground=sim_utils.GroundPlaneCfg(size=(100.,100.));ground.func('/World/ground',ground)
   else:
    ground=sim_utils.CuboidCfg(size=(100.,100.,.1),collision_props=sim_utils.CollisionPropertiesCfg(),rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True));ground.func('/World/ground',ground,translation=(0.,0.,-.05))
   fixtures=json.loads(a.orientations.read_text());source=Usd.Stage.Open(str(a.usd));cache=UsdGeom.XformCache();cases=[];raw=[];cooked=[];targets=[]
   for fixture in fixtures:
    name=fixture['body'];body=next(x for x in source.Traverse() if x.GetName()==name and x.HasAPI(UsdPhysics.RigidBodyAPI))
    meshes=[]
    for mesh in Usd.PrimRange(body,Usd.TraverseInstanceProxies()):
     if not mesh.IsA(UsdGeom.Mesh) or not mesh.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Get():continue
     owner=mesh.GetParent()
     while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
     if owner==body:meshes.append(mesh)
    if len(meshes)!=1:raise ValueError(f'{name}: expected one active mesh, got {len(meshes)}')
    mesh=meshes[0];matrix=cache.GetLocalToWorldTransform(mesh)*cache.GetLocalToWorldTransform(body).GetInverse();local=np.asarray([list(matrix.Transform(Gf.Vec3d(*v))) for v in UsdGeom.Mesh(mesh).GetPointsAttr().Get()],dtype=np.float32);hull=local[ConvexHull(local).vertices]
    orientations=[(fixture.get('label','old_failure_direction'),fixture['quaternion_xyzw'])]
    if a.orientation_grid:
     orientations += [(label,Rotation.from_euler('xyz',angles,degrees=True).as_quat().tolist()) for label,angles in [('identity',[0,0,0]),('roll45',[45,0,0]),('roll90',[90,0,0]),('pitch45',[0,45,0]),('pitch90',[0,90,0]),('inverted',[180,0,0])]]
    orientations += [(f'random_{i:02d}',q.tolist()) for i,q in enumerate(Rotation.random(a.random_directions,random_state=np.random.default_rng(42+len(cases))).as_quat())] if a.random_directions else []
    for label,qvalue in orientations:
     q=torch.tensor(qvalue,dtype=torch.float32);q/=q.norm();rotated=rotate_vector(q[None].expand(len(hull),-1),torch.tensor(hull))
     for clearance,force in itertools.product((.05,-.04),(0.,100.)):
      i=len(cases);root=f'/World/Probe_{i:03d}';xf=UsdGeom.Xform.Define(stage,root);xf.AddTranslateOp().Set(Gf.Vec3d((i%32-16)*1.2,(i//32-16)*1.2,-float(rotated[:,2].min())+clearance));xf.AddOrientOp().Set(Gf.Quatf(float(q[3]),Gf.Vec3f(*q[:3].tolist())))
      UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim());UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(1.);rb=PhysxSchema.PhysxRigidBodyAPI.Apply(xf.GetPrim());rb.CreateSolverPositionIterationCountAttr(a.position_iterations);rb.CreateSolverVelocityIterationCountAttr(a.velocity_iterations);rb.CreateMaxDepenetrationVelocityAttr(1.)
      if a.lock_rotation:rb.CreateLockedRotAxisAttr(7)
      if a.shape=='convex':
       shape=UsdGeom.Mesh.Define(stage,root+'/Collision');shape.CreatePointsAttr([Gf.Vec3f(*v) for v in local.tolist()]);shape.CreateFaceVertexCountsAttr(UsdGeom.Mesh(mesh).GetFaceVertexCountsAttr().Get());shape.CreateFaceVertexIndicesAttr(UsdGeom.Mesh(mesh).GetFaceVertexIndicesAttr().Get());UsdPhysics.CollisionAPI.Apply(shape.GetPrim());UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr('convexHull')
       # Preserve authored contact offsets when present, otherwise use backend defaults.
       for key in ('physxCollision:contactOffset','physxCollision:restOffset'):
        attr=mesh.GetAttribute(key)
        if attr and attr.HasAuthoredValueOpinion():shape.GetPrim().CreateAttribute(key,attr.GetTypeName()).Set(attr.Get())
       cooked.append(None);targets.append(shape.GetPath())
      elif a.shape=='box':
       lo,hi=local.min(0),local.max(0);shape=UsdGeom.Cube.Define(stage,root+'/Box');shape.CreateSizeAttr(2.);shape.AddTranslateOp().Set(Gf.Vec3d(*((lo+hi)/2).tolist()));shape.AddScaleOp().Set(Gf.Vec3f(*((hi-lo)/2).tolist()));UsdPhysics.CollisionAPI.Apply(shape.GetPrim());cooked.append(np.asarray(list(itertools.product(*zip(lo,hi))),dtype=np.float32));targets.append(None)
      else:
       from collision_proxy import define_boxes
       proxy=json.loads((a.usd.parent/'contact_proxy.json').read_text())
       if proxy['source_sha256']!=source_sha:raise ValueError('Proxy source mismatch')
       specs=next(x['boxes'] for x in proxy['changes'] if x['body']==name)
       define_boxes(stage,root,specs)
       cooked.append(np.concatenate([np.asarray(b['center'])+np.asarray(list(itertools.product((-1.,1.),repeat=3)))*np.asarray(b['half_size']) for b in specs]).astype(np.float32));targets.append(None)
      raw.append(hull);cases.append(dict(body=name,orientation=label,quaternion_xyzw=q.tolist(),clearance_m=clearance,down_force_n=force,path=root))
   sim.reset();stage_id=UsdUtils.StageCache.Get().Insert(stage).ToLongInt()
   for i,path in enumerate(targets):
    if path is None:continue
    result={}
    def callback(status,convexes):result.update(status=str(status),points=[list(v) for c in convexes for v in c.vertices])
    get_physx_cooking_interface().request_convex_collision_representation(stage_id=stage_id,collision_prim_id=PhysicsSchemaTools.sdfPathToInt(path),run_asynchronously=False,on_result=callback)
    if not result.get('points'):raise RuntimeError(f'No cooked geometry: {path}: {result}')
    cooked[i]=np.asarray(result['points'],dtype=np.float32);cases[i]['cook_status']=result['status']
   view=PhysxManager.get_physics_sim_view().create_rigid_body_view([c['path'] for c in cases]);order=[next(i for i,c in enumerate(cases) if c['path']==path) for path in view.prim_paths];cases=[cases[i] for i in order];raw=[raw[i] for i in order];cooked=[cooked[i] for i in order]
   def padded(values):
    count=max(len(v) for v in values);return torch.tensor(np.stack([np.concatenate([v,np.repeat(v[:1],count-len(v),axis=0)]) for v in values]),device=cfg.device)
   raw_points=padded(raw);cooked_points=padded(cooked);ids=wp.from_torch(torch.arange(len(cases),dtype=torch.int32,device=cfg.device),dtype=wp.int32);forces=torch.zeros(len(cases),3,device=cfg.device);forces[:,2]=torch.tensor([-c['down_force_n'] for c in cases],device=cfg.device);forces=wp.from_torch(forces,dtype=wp.float32)
   initial=wp.to_torch(view.get_transforms())[:,3:].clone();max_rotation=torch.zeros(len(cases),device=cfg.device);trace=[]
   for tick in range(750):
    view.apply_forces(forces,ids,True);sim.step(render=False);pose=wp.to_torch(view.get_transforms()).clone();max_rotation=torch.maximum(max_rotation,2*torch.acos((pose[:,3:]*initial).sum(-1).abs().clamp(0,1)));inverse=pose[:,3:].clone();inverse[:,:3]*=-1;up=rotate_vector(inverse,torch.tensor([0.,0.,1.],device=cfg.device).expand(len(cases),-1));raw_z=(raw_points*up[:,None]).sum(-1).amin(1)+pose[:,2];cooked_z=(cooked_points*up[:,None]).sum(-1).amin(1)+pose[:,2];trace.append(torch.stack((raw_z,cooked_z),-1).cpu())
   trace=torch.stack(trace);assert torch.isfinite(trace).all()
   for i,c in enumerate(cases):
    for j,label in enumerate(('source','cooked')):
     z=trace[:,i,j];c[label]=dict(minimum_overall_m=float(z.min()),minimum_after_0p5s_m=float(z[250:].min()),final_minimum_z_m=float(z[-1]),frames_below_minus_1cm=int((z<-.01).sum()))
    c['max_rotation_change_rad']=float(max_rotation[i])
   result=dict(complete=True,usd=str(a.usd.resolve()),usd_sha256=source_sha,device=cfg.device,solver=a.solver,position_iterations=a.position_iterations,velocity_iterations=a.velocity_iterations,dt=.002,steps=750,mass_kg=1.,ground=a.ground,shape=a.shape,lock_rotation=a.lock_rotation,orientation_grid=a.orientation_grid,random_directions=a.random_directions,cases=cases,note='Raw source surface and actual cooked shape measured separately. Initial -4cm cases intentionally start penetrating; compare positive-clearance cases for spontaneous penetration.')
   assert hashlib.sha256(a.usd.read_bytes()).hexdigest()==source_sha
   a.output.parent.mkdir(parents=True,exist_ok=True);torch.save(trace,a.output.with_suffix('.pt'));a.output.write_text(json.dumps(result,indent=2)+'\n');print('SAVED',a.output,flush=True)
  finally:sim.clear_instance()
if __name__=='__main__':main()
