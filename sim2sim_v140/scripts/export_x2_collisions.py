"""在 Isaac 的 Python 环境中离线导出 USD 凸包输入，不启动仿真、不改资产。"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_USD = Path('/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic/source/x2_style_mimic/x2_style_mimic/assets/robots/x2_ultra/x2_ultra/x2_ultra.usda')


def export_collisions(usd_path, output):
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    import hashlib
    stage = Usd.Stage.Open(str(usd_path)); root = stage.GetDefaultPrim()
    if not root.IsValid():
        raise ValueError('USD 没有有效默认根节点')
    cache = UsdGeom.XformCache(); shapes = []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
        if prim.IsA(UsdGeom.Mesh) and approximation == 'convexHull':
            points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        elif prim.IsA(UsdGeom.Cube):
            h = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
            points = [(x*h, y*h, z*h) for x in (-1,1) for y in (-1,1) for z in (-1,1)]
        else:
            raise ValueError(f'Unsupported collision: {prim.GetPath()} {prim.GetTypeName()}')
        parent = prim
        while parent.IsValid() and not parent.HasAPI(UsdPhysics.RigidBodyAPI):
            parent = parent.GetParent()
        if not parent.IsValid():
            raise ValueError('碰撞网格没有所属刚体')
        # USD 使用行向量变换。将每个网格顶点变换到所属连杆的局部坐标。
        transform = cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(parent).GetInverse()
        vertices = [list(transform.Transform(Gf.Vec3d(*p))) for p in points]
        shapes.append(dict(body=parent.GetName(), path=str(prim.GetPath()), vertices=vertices,
                           approximation=approximation))
    if not shapes:
        raise ValueError('没有找到碰撞网格')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(schema='x2_collision_inputs_v1', source_usd=str(usd_path),
        source_root_sha256=hashlib.sha256(Path(usd_path).read_bytes()).hexdigest(), shapes=shapes,
        note='Same convex-hull input vertices; hull cooking/contact solver can still differ.')))
    print(f'[COLLISION] {len(shapes)} 个凸包输入 → {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--usd', type=Path, default=DEFAULT_USD)
    parser.add_argument('--output', type=Path, default=ROOT / 'policies/model_11300/collision_shapes.json')
    args = parser.parse_args(); export_collisions(args.usd, args.output)


if __name__ == '__main__':
    main()
