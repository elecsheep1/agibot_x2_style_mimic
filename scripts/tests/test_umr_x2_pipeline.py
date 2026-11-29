"""Input slicing and local solver-adapter regression checks."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np

PATH=Path(__file__).resolve().parents[1]/'retarget/umr_x2_pipeline.py'
spec=importlib.util.spec_from_file_location('umr_pipeline',PATH)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.motion=self.root/'source.npz'
        np.savez(self.motion,poses=np.zeros((1200,165)),mocap_frame_rate=120.)
    def tearDown(self):self.tmp.cleanup()
    def test_seconds_slice_and_exact_sampling(self):
        selection,fps=m.motion_slice(self.motion,.5,3.5,30)
        self.assertEqual(selection,{'start':60,'end':420,'stride':4});self.assertEqual(fps,120)
    def test_invalid_rates_times_and_formats(self):
        for start,end,fps in [(0,3,50),(-1,3,30),(0,11,30),(0,.01,30),(0,3,float('nan'))]:
            with self.assertRaises(ValueError):m.motion_slice(self.motion,start,end,fps)
        np.savez(self.motion,poses=np.zeros((120,156)),mocap_frame_rate=120.)
        with self.assertRaises(ValueError):m.motion_slice(self.motion,0,1,30)
    def test_existing_output_is_not_overwritten(self):
        folder=m.new_directory(self.root/'out');(folder/'old').write_text('keep')
        with self.assertRaises(FileExistsError):m.new_directory(folder)
        self.assertEqual((folder/'old').read_text(),'keep')
    def test_heading_adapter_fails_closed(self):
        with self.assertRaisesRegex(ValueError,'layout changed'):m.heading_patch('unrecognized solver')
    def test_real_local_adapter_compiles(self):
        path=m.DEFAULT_UMR/'scripts/retarget_smpl_to_humanoid_surface_vector_x2.py'
        if not path.exists():self.skipTest('local UMR not installed')
        patched=m.heading_patch(path.read_text());compile(patched,str(path),'exec')
        self.assertIn('target[3:7] = args._pipeline_source_heading',patched)

if __name__=='__main__':unittest.main()
