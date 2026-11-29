"""本机地面修复与旧检查点边界检查，不启动 Kit。"""
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from ground import GroundSettings, apply_ground, checkpoint_ground, validate_resume_ground


class GroundTests(unittest.TestCase):
    def test_box_top_material_and_kinematic(self):
        class Config:
            def __init__(self, **kwargs): self.__dict__.update(kwargs)
        class Asset(Config):
            InitialStateCfg = Config
        sim = types.ModuleType('isaaclab.sim')
        for name in ('CuboidCfg','CollisionPropertiesCfg','RigidBodyPropertiesCfg'):
            setattr(sim,name,Config)
        assets = types.ModuleType('isaaclab.assets');assets.AssetBaseCfg=Asset
        lab = types.ModuleType('isaaclab');lab.sim=sim
        material=object()
        cfg=Config(scene=Config(ground=Config(spawn=Config(physics_material=material))))
        with patch.dict(sys.modules,{'isaaclab':lab,'isaaclab.sim':sim,'isaaclab.assets':assets}):
            contract=apply_ground(cfg,GroundSettings())
        ground=cfg.scene.ground
        self.assertAlmostEqual(ground.init_state.pos[2]+ground.spawn.size[2]/2,0.)
        self.assertTrue(ground.spawn.rigid_props.kinematic_enabled)
        self.assertIs(ground.spawn.physics_material,material)
        self.assertEqual(contract['kind'],'box')

    def test_plane_leaves_original_config(self):
        cfg=types.SimpleNamespace(scene=types.SimpleNamespace(ground=object()))
        original=cfg.scene.ground
        apply_ground(cfg,GroundSettings('plane'))
        self.assertIs(cfg.scene.ground,original)

    def test_legacy_resume_requires_explicit_transition(self):
        with tempfile.TemporaryDirectory() as folder:
            ck=Path(folder)/'model.pt'
            self.assertEqual(checkpoint_ground(ck)['kind'],'plane')
            with self.assertRaises(ValueError):validate_resume_ground(ck,GroundSettings())
            self.assertTrue(validate_resume_ground(ck,GroundSettings(),True)['changed'])
            (Path(folder)/'alignment.json').write_text(json.dumps({'ground':GroundSettings().contract()}))
            self.assertFalse(validate_resume_ground(ck,GroundSettings())['changed'])

    def test_invalid_kind(self):
        with self.assertRaises(ValueError):GroundSettings('unknown').validate()


if __name__=='__main__':unittest.main()
