"""Real UMR adapter conversion regression tests using a small 31-joint MJCF."""
from pathlib import Path
import sys,tempfile,unittest,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from retarget.convert_umr_x2_reference import convert
from common.x2_motion_utils import policy_joint_names


class ConversionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.xml=self.root/'x2.xml'
        self.names=policy_joint_names()+['head_yaw_joint','head_pitch_joint']
        children=''.join(f'<body name="b{i}" pos="0 0 .01"><joint name="{n}" type="hinge" range="-3 3"/><geom type="sphere" size=".01" mass=".01"/></body>' for i,n in enumerate(self.names))
        self.xml.write_text('<mujoco><compiler angle="radian"/><worldbody><body name="pelvis"><freejoint/><geom type="sphere" size=".1" mass="1"/>'+children+'</body></worldbody></mujoco>')
        self.q=np.zeros((4,38));self.q[:,2]=.7;self.q[:,3]=1;self.q[:,0]=np.arange(4)/30*.3
        self.q[:,7]=np.arange(4)/30*.6;self.source=self.root/'raw.npz';self.save()
    def save(self,names=None):
        np.savez(self.source,qpos=self.q,fps=[30.],frame_ids=np.arange(4)*4,robot_joint_names=np.array(names or self.names,dtype=object),robot_xml=str(self.xml))
    def tearDown(self):self.temp.cleanup()
    def test_resampling_and_recomputed_velocity(self):
        z=convert(self.source,50);self.assertEqual(len(z['time_s']),6);np.testing.assert_allclose(np.diff(z['time_s']),.02)
        np.testing.assert_allclose(z['root_lin_vel_w'][:,0],.3,atol=1e-6);np.testing.assert_allclose(z['joint_vel'][:,0],.6,atol=1e-6)
        self.assertEqual(z['body_pos_w'].shape,(6,32,3));self.assertEqual(z['body_ang_vel_w'].shape,(6,32,3))
        self.assertEqual(json.loads(z['metadata_json'].item())['source'],str(self.source))
    def test_quaternion_sign_is_not_angular_motion(self):
        self.q[::2,3]=-1;self.save();z=convert(self.source)
        np.testing.assert_allclose(z['root_ang_vel_w'],0,atol=1e-6);np.testing.assert_allclose(np.linalg.norm(z['root_quat_xyzw'],axis=1),1,atol=1e-6)
    def test_order_mismatch_rejected(self):
        self.save(self.names[::-1])
        with self.assertRaisesRegex(ValueError,'order differs'):convert(self.source)

if __name__=='__main__':unittest.main()
