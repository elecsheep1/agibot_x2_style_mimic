"""本机 X2 接触几何修复：只替换手脚凸包，保留原显示、关节、质量和过滤。"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SOURCE = PROJECT/'source/x2_style_mimic/x2_style_mimic/assets/robots/x2_ultra/x2_ultra/x2_ultra.usda'
TARGETS = ('left_ankle_roll_link','right_ankle_roll_link','left_wrist_roll_link','right_wrist_roll_link')


@dataclass
class CollisionSettings:
    kind: str = 'proxy'

    def validate(self):
        if self.kind not in ('original','proxy'):
            raise ValueError('碰撞体类型必须为 original 或 proxy')

    def contract(self):
        self.validate()
        return ({'kind':'original'} if self.kind=='original' else
                {'kind':'proxy','version':1,'segments':3,'margin_m':0.0005})


def segmented_boxes(points, name, segments=3, margin=0.0005):
    """沿手的长度z／足的长度x分段，覆盖所有源网格顶点，不用全身大包围盒。"""
    p=np.asarray(points,dtype=np.float64)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or len(p)<4:
        raise ValueError(f'{name} 的网格点无效')
    axis=2 if 'wrist' in name else 0
    edges=np.linspace(p[:,axis].min(),p[:,axis].max(),segments+1)
    specs=[]
    for i in range(segments):
        selected=p[(p[:,axis]>=edges[i]) & (p[:,axis]<=edges[i+1])]
        if not len(selected):
            continue
        lo,hi=selected.min(0),selected.max(0)
        lo[axis],hi[axis]=edges[i],edges[i+1]
        lo-=margin;hi+=margin
        specs.append({'center':((lo+hi)/2).tolist(),'half_size':((hi-lo)/2).tolist()})
    covered=np.zeros(len(p),dtype=bool)
    for spec in specs:
        c,h=np.asarray(spec['center']),np.asarray(spec['half_size'])
        covered|=(np.abs(p-c)<=h+1e-9).all(-1)
    if not covered.all():
        raise ValueError(f'{name} 的代理未覆盖全部源网格顶点')
    return specs


def body_meshes(stage, body, collision=None):
    from pxr import Usd,UsdGeom,UsdPhysics
    for p in Usd.PrimRange(body,Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh):continue
        owner=p.GetParent()
        while owner and owner!=body and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
        if owner!=body:continue
        is_collision=p.HasAPI(UsdPhysics.CollisionAPI)
        if collision is not None and is_collision!=collision:continue
        yield p


def mesh_points_in_body(cache, mesh, body):
    from pxr import UsdGeom
    matrix=np.asarray(cache.GetLocalToWorldTransform(mesh)*cache.GetLocalToWorldTransform(body).GetInverse())
    points=np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get(),dtype=np.float64)
    return points@matrix[:3,:3]+matrix[3,:3]


def define_boxes(stage, body_path, specs):
    from pxr import Gf,UsdGeom,UsdPhysics,PhysxSchema
    for i,spec in enumerate(specs):
        cube=UsdGeom.Cube.Define(stage,f'{body_path}/ContactProxy_{i}')
        cube.CreateSizeAttr(2.)
        cube.AddTranslateOp().Set(Gf.Vec3d(*spec['center']))
        cube.AddScaleOp().Set(Gf.Vec3f(*spec['half_size']))
        cube.CreatePurposeAttr('guide')
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        contact=PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
        contact.CreateContactOffsetAttr(.002)
        contact.CreateRestOffsetAttr(0.)


def build_proxy_asset():
    """生成引用原资产的本机覆盖层；不编辑原 USD 或其 payload。"""
    from pxr import Usd,UsdGeom,UsdPhysics
    original=Usd.Stage.Open(str(SOURCE));cache=UsdGeom.XformCache()
    installed=[p for p in original.Traverse() if p.GetName().startswith('ContactProxy_') and p.HasAPI(UsdPhysics.CollisionAPI)]
    if installed:
        if len(installed)!=12:raise ValueError('原路径已存在不完整碰撞代理，拒绝重复生成')
        report=HERE/'assets/installed_contact_proxy.json'
        if not report.is_file():raise ValueError('已安装代理但缺少安装记录')
        return SOURCE,report
    bodies=[p for p in original.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    audit=[];changes=[]
    for body in bodies:
        meshes=list(body_meshes(original,body,True))
        points=np.concatenate([mesh_points_in_body(cache,m,body) for m in meshes]) if meshes else None
        row=dict(body=body.GetName(),collision_count=len(meshes),source_vertices=len(points) if points is not None else 0,
                 original_mass_kg=UsdPhysics.MassAPI(body).GetMassAttr().Get())
        if points is not None:
            row['extent_m']=(points.max(0)-points.min(0)).tolist()
        if body.GetName() in TARGETS:
            if not meshes or row['original_mass_kg'] is None:
                raise ValueError(f'{body.GetName()} 缺少碰撞体或显式质量，拒绝自动替换')
            specs=segmented_boxes(points,body.GetName())
            changes.append(dict(body=body.GetName(),path=str(body.GetPath()),
                disabled_meshes=[str(m.GetPath()) for m in meshes],boxes=specs,
                source_points_sha256=hashlib.sha256(points.tobytes()).hexdigest()))
            row['optimization']='分段解析盒体，原网格顶点覆盖率100%'
        elif not meshes:
            row['optimization']='保留原设计；URDF中的腰部中间关节同样无碰撞体'
        else:row['optimization']='保留；本轮轨迹未发现手部同等级异常'
        audit.append(row)
    if len(changes)!=len(TARGETS):raise ValueError('手脚目标刚体数量不符')
    content=dict(source=str(SOURCE),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                 settings=CollisionSettings().contract(),changes=changes)
    digest=hashlib.sha256(json.dumps(content,sort_keys=True).encode()).hexdigest()
    directory=HERE/'assets';directory.mkdir(exist_ok=True)
    output=directory/f'x2_contact_proxy_{digest[:12]}.usda'
    report=output.with_suffix('.json')
    if not output.is_file():
        stage=Usd.Stage.CreateNew(str(output))
        root=stage.DefinePrim(str(original.GetDefaultPrim().GetPath()),'Xform')
        root.GetReferences().AddReference(str(SOURCE))
        stage.SetDefaultPrim(root)
        UsdGeom.SetStageUpAxis(stage,UsdGeom.GetStageUpAxis(original))
        UsdGeom.SetStageMetersPerUnit(stage,UsdGeom.GetStageMetersPerUnit(original))
        for change in changes:
            for path in change['disabled_meshes']:
                prim=stage.GetPrimAtPath(path)
                while prim.IsInstanceProxy():
                    parent=prim
                    while parent.IsInstanceProxy():parent=parent.GetParent()
                    parent.SetInstanceable(False)
                    prim=stage.GetPrimAtPath(path)
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
            define_boxes(stage,change['path'],change['boxes'])
        stage.GetRootLayer().Save()
    report.write_text(json.dumps(dict(**content,asset=str(output),asset_definition_sha256=digest,audit=audit),ensure_ascii=False,indent=2))
    return output,report


def apply_collision_proxy(env_cfg, settings):
    settings.validate()
    result=settings.contract()
    if settings.kind=='proxy':
        asset,report=build_proxy_asset()
        env_cfg.scene.robot.spawn.usd_path=str(asset)
        result=dict(result,asset=str(asset),audit_report=str(report))
    print(f'[碰撞体] {settings.kind}，原显示网格/质量/惯量/过滤配对保持不变',flush=True)
    return result


def checkpoint_collision(checkpoint):
    path=Path(checkpoint).resolve().parent/'alignment.json'
    if path.is_file():
        data=json.loads(path.read_text())
        if 'collision' in data:
            return {k:v for k,v in data['collision'].items() if k not in ('asset','audit_report')}
    return CollisionSettings('original').contract()


def validate_resume_collision(checkpoint,settings,allow_change=False):
    source,target=checkpoint_collision(checkpoint),settings.contract()
    if source!=target and not allow_change:
        raise ValueError('碰撞几何与检查点不同；适配续训请显式添加 --allow-collision-change，原检查点不会覆盖')
    return dict(source=source,target=target,changed=source!=target)
