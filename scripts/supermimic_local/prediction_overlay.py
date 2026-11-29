"""纯视觉预测机器人：复制渲染网格，不创建刚体、关节或碰撞体。"""
import torch
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdPhysics
import omni.usd
from x2_style_mimic.algorithms.supermimic.kinematics import DifferentiableKinematics
from x2_style_mimic.algorithms.supermimic_tracking.rotations import to_xyzw, quat_apply


def render_meshes_for_body(body):
    """只选最近刚体祖先为 body 的渲染网格，排除后代肢体及碰撞网格。"""
    for mesh in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
        if not mesh.IsA(UsdGeom.Mesh) or mesh.HasAPI(UsdPhysics.CollisionAPI):
            continue
        owner = mesh.GetParent()
        collision = False
        while owner and owner != body:
            collision |= owner.HasAPI(UsdPhysics.CollisionAPI)
            if owner.HasAPI(UsdPhysics.RigidBodyAPI):
                break
            owner = owner.GetParent()
        if owner != body or collision:
            continue
        if UsdGeom.Imageable(mesh).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        if UsdGeom.Imageable(mesh).ComputePurpose() in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
            continue
        yield mesh


class PredictionOverlay:
    def __init__(self, env, env_id=0):
        if not 0 <= env_id < env.num_envs:
            raise ValueError('预测显示环境编号超出范围')
        self.env, self.env_id = env, env_id
        robot = env.scene['robot']
        self.names = list(robot.body_names)
        self.fk = DifferentiableKinematics(env.cfg.urdf, list(robot.joint_names), self.names).to(env.device)
        from x2_style_mimic.assets.x2_ultra_cfg import X2_ULTRA_USD
        self.fk.align_joint_origins_from_usd(X2_ULTRA_USD)
        self.stage = omni.usd.get_context().get_stage()
        root = f'/World/ImaginedRobot_{env_id}'
        UsdGeom.Xform.Define(self.stage, root)
        material = UsdShade.Material.Define(self.stage, root+'/Material')
        shader = UsdShade.Shader.Define(self.stage, root+'/Material/Shader')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.05, .65, 1.))
        shader.CreateInput('opacity', Sdf.ValueTypeNames.Float).Set(.4)
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.7)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        cache = UsdGeom.XformCache()
        source = self.stage.GetPrimAtPath(f'/World/envs/env_{env_id}/Robot')
        if not source:
            raise RuntimeError('找不到真实机器人的 USD 路径')
        self.ops = []
        mesh_count = 0
        for name in self.names:
            body = next((p for p in Usd.PrimRange(source, Usd.TraverseInstanceProxies()) if p.GetName() == name and p.HasAPI(UsdPhysics.RigidBodyAPI)), None)
            if body is None:
                raise RuntimeError(f'找不到刚体渲染节点：{name}')
            ghost = UsdGeom.Xform.Define(self.stage, root+'/'+name)
            self.ops.append((ghost.AddTranslateOp(), ghost.AddOrientOp()))
            inverse = cache.GetLocalToWorldTransform(body).GetInverse()
            for index, mesh in enumerate(render_meshes_for_body(body)):
                if UsdGeom.Imageable(mesh).ComputeVisibility() == UsdGeom.Tokens.invisible:
                    continue
                if UsdGeom.Imageable(mesh).ComputePurpose() in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
                    continue
                # 只复制最终网格数据和相对刚体变换，绝不复制物理 schema。
                target = UsdGeom.Mesh.Define(self.stage, root+'/'+name+f'/mesh_{index}')
                for attr_name in ('points', 'faceVertexCounts', 'faceVertexIndices', 'normals', 'subdivisionScheme', 'doubleSided', 'orientation'):
                    attr = mesh.GetAttribute(attr_name)
                    if attr and attr.HasAuthoredValueOpinion():
                        target.GetPrim().CreateAttribute(attr_name, attr.GetTypeName()).Set(attr.Get())
                target.AddTransformOp().Set(cache.GetLocalToWorldTransform(mesh)*inverse)
                UsdShade.MaterialBindingAPI.Apply(target.GetPrim()).Bind(material)
                mesh_count += 1
        if mesh_count == 0:
            raise RuntimeError('未找到可复制的机器人网格')
        self.root = UsdGeom.Imageable(self.stage.GetPrimAtPath(root))
        self.root.MakeInvisible()
        print(f'[预测叠加] 蓝色半透明，环境 {env_id}，网格 {mesh_count}，无物理碰撞', flush=True)

    @torch.no_grad()
    def show(self, state, valid=True):
        if not valid:
            self.root.MakeInvisible()
            return
        s = state[self.env_id:self.env_id+1]
        q = s[:, 3:7]
        pose = torch.cat((s[:, :3]+self.env.scene.env_origins[self.env_id], to_xyzw(q)), -1)
        velocity = torch.cat((s[:, 38:41], quat_apply(q, s[:, 41:44])), -1)
        poses, _ = self.fk(pose, velocity, s[:, 7:38], s[:, 44:75])
        poses = poses[0].cpu().tolist()
        for (translation, orientation), p in zip(self.ops, poses):
            translation.Set(Gf.Vec3d(*p[:3]))
            orientation.Set(Gf.Quatf(p[6], Gf.Vec3f(*p[3:6])))
        self.root.MakeVisible()
