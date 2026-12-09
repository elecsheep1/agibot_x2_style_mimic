"""Convert the stock X2 Ultra v1.4 URDF into a separate, self-colliding USD."""
import argparse
import hashlib
import json
from pathlib import Path
from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--urdf', type=Path, default=(ROOT/'source/x2_style_mimic/x2_style_mimic/assets/robots/x2_ultra_v140/source/X2-Ultra.urdf' if (ROOT/'source/x2_style_mimic/x2_style_mimic/assets/robots/x2_ultra_v140/source/X2-Ultra.urdf').exists() else Path('/home/panda/robotics_ws/agibot_model/agibot_x2_urdf/X2_URDF-v1.4.0/X2-Ultra.urdf')))
parser.add_argument('--output-dir', type=Path, default=ROOT/'source/x2_style_mimic/x2_style_mimic/assets/robots/x2_ultra_v140')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.urdf = args.urdf.expanduser().resolve()
args.output_dir = args.output_dir.expanduser().resolve()
app = AppLauncher(args).app
try:
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
    from pxr import Usd, UsdPhysics, PhysxSchema, UsdGeom
    if (args.output_dir/'build_report.json').exists():
        raise FileExistsError('Asset already built; choose another --output-dir')
    cfg = UrdfConverterCfg(asset_path=str(args.urdf.resolve()), usd_dir=str(args.output_dir.resolve()),
        fix_base=False, merge_fixed_joints=True, force_usd_conversion=True,
        self_collision=True, collision_type='Convex Hull',
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            target_type='position', gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0., damping=0.)))
    converter = UrdfConverter(cfg)
    # A separate composition entry provides a stable, versioned filename.
    output = args.output_dir/'x2_ultra_v140.usda'
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    source = Usd.Stage.Open(converter.usd_path)
    default = source.GetDefaultPrim()
    robot = stage.DefinePrim('/Robot', 'Xform')
    robot.GetReferences().AddReference(str(Path(converter.usd_path).relative_to(args.output_dir)), default.GetPath())
    stage.SetDefaultPrim(robot)
    bodies = {}; joints = []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies[prim.GetName()] = str(prim.GetPath())
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.)
        if prim.IsA(UsdPhysics.RevoluteJoint):joints.append(prim.GetName())
    if 'pelvis' not in bodies or len(joints) != 31:
        raise ValueError(f'Unexpected imported topology: bodies={bodies}, joints={joints}')
    stage.GetRootLayer().Save()
    report = dict(urdf=str(args.urdf.resolve()),urdf_sha256=hashlib.sha256(args.urdf.read_bytes()).hexdigest(),
        source_usd=converter.usd_path,usd=str(output),bodies=bodies,joints=joints,
        self_collision=True,collision='stock URDF meshes imported as convex hulls; no legacy proxy or manual filters copied',
        status='converted_pending_contact_validation')
    (args.output_dir/'build_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
finally:
    app.close()
