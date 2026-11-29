"""生成并核验本机碰撞覆盖资产，不启动训练。"""
import argparse
from types import SimpleNamespace
from train_aligned import launcher_api


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    launcher=launcher_api();launcher.add_launcher_args(parser);args=launcher.parse_args(parser)
    with launcher.launch_simulation(SimpleNamespace(sim=SimpleNamespace(device=args.device or 'cuda:0')),args):
        from collision_proxy import build_proxy_asset, TARGETS, SOURCE
        from pxr import Usd,UsdPhysics,UsdGeom
        asset,report=build_proxy_asset()
        stage=Usd.Stage.Open(str(asset))
        original=Usd.Stage.Open(str(SOURCE))
        for before in original.Traverse():
            if not before.HasAPI(UsdPhysics.RigidBodyAPI):continue
            after=stage.GetPrimAtPath(before.GetPath())
            for name in ('mass','diagonalInertia','centerOfMass','principalAxes'):
                assert before.GetAttribute('physics:'+name).Get()==after.GetAttribute('physics:'+name).Get()
            if before.HasAPI(UsdPhysics.FilteredPairsAPI):
                assert UsdPhysics.FilteredPairsAPI(before).GetFilteredPairsRel().GetTargets()==UsdPhysics.FilteredPairsAPI(after).GetFilteredPairsRel().GetTargets()
        boxes=[]
        for p in stage.Traverse():
            if p.GetName().startswith('ContactProxy_'):
                assert p.IsA(UsdGeom.Cube) and p.HasAPI(UsdPhysics.CollisionAPI)
                boxes.append(str(p.GetPath()))
        assert len(boxes)==3*len(TARGETS)
        for p in Usd.PrimRange(stage.GetDefaultPrim(),Usd.TraverseInstanceProxies()):
            if p.HasAPI(UsdPhysics.CollisionAPI) and p.IsA(UsdGeom.Mesh):
                owner=p.GetParent()
                while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
                if owner and owner.GetName() in TARGETS:
                    assert UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is False
        print(f'[资产检查通过] 12个盒体，原手脚网格碰撞已关闭\n{asset}\n{report}',flush=True)


if __name__=='__main__':main()
