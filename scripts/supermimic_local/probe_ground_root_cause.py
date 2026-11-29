"""不运行策略：同一手脚碰撞网格在平面/薄箱上的独立自由落体与受压对照。"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from train_aligned import launcher_api, PROJECT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solver',choices=('pgs','tgs'),default='tgs')
    parser.add_argument('--ground',choices=('plane','box'),required=True)
    parser.add_argument('--shape',choices=('convex','box','proxy'),default='convex')
    parser.add_argument('--lock-rotation',action='store_true')
    parser.add_argument('--samples',type=Path,help='可选：从整机诊断样本中提取方向')
    parser.add_argument('--orientations',type=Path,default=Path(__file__).parent/'fixtures/ground_contact_orientations.json')
    parser.add_argument('--output',type=Path,required=True)
    launcher=launcher_api();launcher.add_launcher_args(parser);args=launcher.parse_args(parser)
    import torch
    import warp as wp
    import omni.usd
    import isaaclab.sim as sim_utils
    from isaaclab_physx.physics import PhysxManager
    from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,Gf
    from x2_style_mimic.utils.rotation import rotate_vector
    from isaaclab_physx.physics import PhysxCfg
    cfg=sim_utils.SimulationCfg(dt=.002,device=args.device or 'cuda:0',
        physics=PhysxCfg(solver_type=0 if args.solver=='pgs' else 1))
    with launcher.launch_simulation(SimpleNamespace(sim=cfg),args):
        sim=sim_utils.SimulationContext(cfg)
        try:
            stage=omni.usd.get_context().get_stage()
            if args.ground=='plane':
                ground=sim_utils.GroundPlaneCfg(size=(100.,100.))
                ground.func('/World/ground',ground)
            else:
                ground=sim_utils.CuboidCfg(size=(100.,100.,.1),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True))
                ground.func('/World/ground',ground,translation=(0.,0.,-.05))
            samples=torch.load(args.samples,map_location='cpu',weights_only=False) if args.samples else None
            orientations=json.loads(args.orientations.read_text())
            names=samples['names'] if samples else [x['body'] for x in orientations]
            usd=PROJECT/'source/x2_style_mimic/x2_style_mimic/assets/robots/x2_ultra/x2_ultra/x2_ultra.usda'
            source=Usd.Stage.Open(str(usd));cache=UsdGeom.XformCache();cases=[];points=[]
            for k,name in enumerate(names):
                body=next(p for p in source.Traverse() if p.GetName()==name and p.HasAPI(UsdPhysics.RigidBodyAPI))
                mesh=next(p for p in Usd.PrimRange(body,Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI))
                matrix=cache.GetLocalToWorldTransform(mesh)*cache.GetLocalToWorldTransform(body).GetInverse()
                local=torch.tensor([list(matrix.Transform(Gf.Vec3d(*v))) for v in UsdGeom.Mesh(mesh).GetPointsAttr().Get()],dtype=torch.float32)
                # 保留最严重接触时的真实方向；初始高度重新设定。
                if samples:
                    worst=min(((float(r['minimum_z'][e,k,0]),r['actual_poses'][e,k]) for r in samples['samples'] for e in range(len(r['valid'])) if r['valid'][e]),key=lambda x:x[0])
                    q=worst[1][3:].clone()
                else:
                    q=torch.tensor(next(x['quaternion_xyzw'] for x in orientations if x['body']==name))
                rotated=rotate_vector(q[None].expand(len(local),-1),local)
                for clearance in (.05,-.04):
                    for force in (0.,100.):
                        index=len(cases);root=f'/World/Probe_{index:02d}'
                        xf=UsdGeom.Xform.Define(stage,root)
                        xf.AddTranslateOp().Set(Gf.Vec3d(index*1.0,0.,-float(rotated[:,2].min())+clearance))
                        xf.AddOrientOp().Set(Gf.Quatf(float(q[3]),Gf.Vec3f(*q[:3].tolist())))
                        UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
                        UsdPhysics.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(1.)
                        body_api=PhysxSchema.PhysxRigidBodyAPI.Apply(xf.GetPrim())
                        body_api.CreateSolverPositionIterationCountAttr(8)
                        body_api.CreateSolverVelocityIterationCountAttr(4)
                        body_api.CreateMaxDepenetrationVelocityAttr(1.)
                        if args.lock_rotation:
                            body_api.CreateLockedRotAxisAttr(7)
                        target=UsdGeom.Mesh.Define(stage,root+'/Collision')
                        target.CreatePointsAttr([Gf.Vec3f(*x) for x in local.tolist()])
                        for attr in ('faceVertexCounts','faceVertexIndices'):
                            target.GetPrim().CreateAttribute(attr,mesh.GetAttribute(attr).GetTypeName()).Set(mesh.GetAttribute(attr).Get())
                        if args.shape == 'convex':
                            UsdPhysics.CollisionAPI.Apply(target.GetPrim())
                            UsdPhysics.MeshCollisionAPI.Apply(target.GetPrim()).CreateApproximationAttr('convexHull')
                        elif args.shape == 'box':
                            lo,hi=local.amin(0),local.amax(0)
                            cube=UsdGeom.Cube.Define(stage,root+'/AnalyticBox')
                            cube.CreateSizeAttr(2.)
                            cube.AddTranslateOp().Set(Gf.Vec3d(*((lo+hi)/2).tolist()))
                            cube.AddScaleOp().Set(Gf.Vec3f(*((hi-lo)/2).tolist()))
                            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
                        else:
                            from collision_proxy import segmented_boxes,define_boxes
                            define_boxes(stage,root,segmented_boxes(local.numpy(),name))
                        # 同网格极值计算可只保留凸包顶点。
                        from scipy.spatial import ConvexHull
                        points.append(local[ConvexHull(local.numpy()).vertices].to(cfg.device))
                        cases.append(dict(body=name,clearance_m=clearance,down_force_N=force,path=root))
            sim.reset()
            pv=PhysxManager.get_physics_sim_view()
            view=pv.create_rigid_body_view([c['path'] for c in cases])
            print('[独立碰撞测试] 顺序:',view.prim_paths,flush=True)
            # Native view may reorder matches; geometry/force must follow its actual order.
            ordering=[next(i for i,c in enumerate(cases) if c['path']==p) for p in view.prim_paths]
            cases=[cases[i] for i in ordering];points=[points[i] for i in ordering]
            ids=wp.from_torch(torch.arange(len(cases),dtype=torch.int32,device=cfg.device),dtype=wp.int32)
            force=torch.zeros(len(cases),3,device=cfg.device)
            force[:,2]=torch.tensor([-c['down_force_N'] for c in cases],device=cfg.device)
            force_wp=wp.from_torch(force,dtype=wp.float32)
            initial_quats=wp.to_torch(view.get_transforms())[:,3:].clone()
            max_rotation=torch.zeros(len(cases),device=cfg.device)
            trace=[]
            for step in range(750):
                view.apply_forces(force_wp,ids,True)
                sim.step(render=False)
                poses=wp.to_torch(view.get_transforms()).clone()
                dot=(poses[:,3:]*initial_quats).sum(-1).abs().clamp(0,1)
                max_rotation=torch.maximum(max_rotation,2*torch.acos(dot))
                lows=[]
                for i,p in enumerate(points):
                    q=poses[i,3:].clone();q[:3]*=-1
                    up=rotate_vector(q,torch.tensor([0.,0.,1.],device=cfg.device))
                    lows.append((p@up).min()+poses[i,2])
                trace.append(torch.stack(lows).cpu())
            trace=torch.stack(trace)
            for i,c in enumerate(cases):
                c['minimum_overall_m']=float(trace[:,i].min())
                c['max_rotation_change_rad']=float(max_rotation[i])
                c['minimum_after_0p5s_m']=float(trace[250:,i].min())
                c['final_minimum_z_m']=float(trace[-1,i])
            args.output.parent.mkdir(parents=True,exist_ok=True)
            torch.save(trace,args.output.with_suffix('.pt'))
            args.output.write_text(json.dumps(dict(device=cfg.device,solver=args.solver,dt=cfg.dt,steps=750,ground=args.ground,shape=args.shape,lock_rotation=args.lock_rotation,cases=cases),ensure_ascii=False,indent=2))
            print(json.dumps(cases,ensure_ascii=False),flush=True)
        finally:
            sim.clear_instance()


if __name__=='__main__':main()
