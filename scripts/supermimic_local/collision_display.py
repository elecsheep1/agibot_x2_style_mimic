"""显示真实刚体的有效碰撞几何：绿色原凸包，橙色修复代理，无物理副作用。"""
import torch
import omni.usd
from pxr import Gf,Sdf,Usd,UsdGeom,UsdShade,UsdPhysics,UsdUtils,PhysicsSchemaTools
from omni.physx import get_physx_cooking_interface


class CollisionDisplay:
    def __init__(self,env,env_id=-1,only=False,render_every=1):
        if env_id < -1 or env_id>=env.num_envs:raise ValueError('碰撞显示环境编号无效')
        self.env,self.render_every=env,render_every
        self.original_step=env.step;self.counter=0;self.transforms=[];self.hidden=[]
        self.stage=omni.usd.get_context().get_stage();cache=UsdGeom.XformCache()
        root='/World/CollisionInspection';UsdGeom.Xform.Define(self.stage,root)
        colors={'original':(.1,.9,.3),'proxy':(1.,.4,.05)};materials={}
        for label,color in colors.items():
            material=UsdShade.Material.Define(self.stage,root+'/'+label)
            shader=UsdShade.Shader.Define(self.stage,root+'/'+label+'/Shader');shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(1.0 if only else .45)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface');materials[label]=material
        counts={'original':0,'proxy':0}
        for e in (range(env.num_envs) if env_id==-1 else [env_id]):
            source=self.stage.GetPrimAtPath(f'/World/envs/env_{e}/Robot')
            for i,name in enumerate(env.scene['robot'].body_names):
                body=next(p for p in Usd.PrimRange(source) if p.GetName()==name and p.HasAPI(UsdPhysics.RigidBodyAPI))
                display=UsdGeom.Xform.Define(self.stage,f'{root}/env_{e}/{name}')
                self.transforms.append((e,i,display.AddTranslateOp(),display.AddOrientOp()))
                inv=cache.GetLocalToWorldTransform(body).GetInverse()
                for index,prim in enumerate(Usd.PrimRange(body,Usd.TraverseInstanceProxies())):
                    if not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():continue
                    owner=prim.GetParent()
                    while owner and owner!=body and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
                    if owner!=body:continue
                    transform=cache.GetLocalToWorldTransform(prim)*inv
                    label='proxy' if prim.GetName().startswith('ContactProxy_') else 'original'
                    parts=[]
                    if prim.IsA(UsdGeom.Cube):
                        half=float(UsdGeom.Cube(prim).GetSizeAttr().Get())/2
                        vertices=[(x,y,z) for x in (-half,half) for y in (-half,half) for z in (-half,half)]
                        faces=[[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]
                        parts=[(vertices,[4]*6,[x for f in faces for x in f])]
                    elif prim.IsA(UsdGeom.Mesh):
                        result={}
                        def callback(status,convexes):
                            result['parts']=[([list(v) for v in c.vertices],
                                [p.num_vertices for p in c.polygons],
                                [int(c.indices[p.index_base+j]) for p in c.polygons for j in range(p.num_vertices)]) for c in convexes]
                        get_physx_cooking_interface().request_convex_collision_representation(
                            stage_id=UsdUtils.StageCache.Get().Insert(self.stage).ToLongInt(),
                            collision_prim_id=PhysicsSchemaTools.sdfPathToInt(prim.GetPath()),
                            run_asynchronously=False,on_result=callback)
                        parts=result.get('parts',[])
                    if not parts:raise RuntimeError(f'无法显示碰撞形状：{prim.GetPath()}')
                    for part,(vertices,face_counts,indices) in enumerate(parts):
                        mesh=UsdGeom.Mesh.Define(self.stage,f'{display.GetPath()}/shape_{index}_{part}')
                        mesh.CreatePointsAttr([Gf.Vec3f(*list(transform.Transform(Gf.Vec3d(*v)))) for v in vertices])
                        mesh.CreateFaceVertexCountsAttr(face_counts);mesh.CreateFaceVertexIndicesAttr(indices)
                        mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(True)
                        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(materials[label])
                    counts[label]+=1
            if only:
                paths=set()
                for prim in Usd.PrimRange(source,Usd.TraverseInstanceProxies()):
                    if not prim.IsA(UsdGeom.Mesh) or prim.HasAPI(UsdPhysics.CollisionAPI):continue
                    while prim.IsInstanceProxy():prim=prim.GetParent()
                    paths.add(str(prim.GetPath()))
                for path in paths:
                    image=UsdGeom.Imageable(self.stage.GetPrimAtPath(path))
                    attr=image.GetVisibilityAttr();self.hidden.append((attr,attr.Get()))
                    image.MakeInvisible()
        self.update()
        print(f'[碰撞体显示] 绿色原凸包={counts["original"]}，橙色代理={counts["proxy"]}，只显示碰撞体={only}',flush=True)

    def update(self):
        value=self.env.scene['robot'].data.body_link_pose_w
        poses=(value.torch if hasattr(value,'torch') else value).detach().cpu().tolist()
        for e,i,translation,orientation in self.transforms:
            p=poses[e][i];translation.Set(Gf.Vec3d(*p[:3]));orientation.Set(Gf.Quatf(p[6],Gf.Vec3f(*p[3:6])))

    def step(self,action):
        result=self.original_step(action);self.counter+=1
        if self.counter%self.render_every==0:
            self.update();self.env.sim.render()
        return result

    def __enter__(self):self.env.step=self.step;return self

    def __exit__(self,*exc):
        self.env.step=self.original_step
        for attr,value in self.hidden:
            if value is None:attr.Clear()
            else:attr.Set(value)
        self.stage.RemovePrim('/World/CollisionInspection')
