"""碰撞代理的覆盖、版本记录与旧检查点迁移边界。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from collision_proxy import segmented_boxes, CollisionSettings, validate_resume_collision


class CollisionProxyTests(unittest.TestCase):
    def test_hand_foot_source_vertices_covered(self):
        rng=np.random.default_rng(42)
        for name in ('left_wrist_roll_link','left_ankle_roll_link'):
            points=rng.uniform([-.04,-.03,-.18],[.05,.04,.02],(500,3))
            boxes=segmented_boxes(points,name)
            self.assertEqual(len(boxes),3)
            covered=np.zeros(len(points),bool)
            for b in boxes:
                c,h=np.array(b['center']),np.array(b['half_size'])
                self.assertTrue((h>0).all())
                covered|=(np.abs(points-c)<=h+1e-9).all(-1)
            self.assertTrue(covered.all())

    def test_invalid_geometry_rejected(self):
        with self.assertRaises(ValueError):segmented_boxes(np.zeros((3,3)),'hand')
        with self.assertRaises(ValueError):segmented_boxes(np.full((8,3),np.nan),'hand')

    def test_legacy_and_current_resume(self):
        with tempfile.TemporaryDirectory() as d:
            ck=Path(d)/'model.pt'
            with self.assertRaises(ValueError):validate_resume_collision(ck,CollisionSettings())
            self.assertTrue(validate_resume_collision(ck,CollisionSettings(),True)['changed'])
            contract=dict(CollisionSettings().contract(),asset='local.usda',audit_report='local.json')
            (Path(d)/'alignment.json').write_text(json.dumps({'collision':contract}))
            self.assertFalse(validate_resume_collision(ck,CollisionSettings())['changed'])


if __name__=='__main__':unittest.main()
