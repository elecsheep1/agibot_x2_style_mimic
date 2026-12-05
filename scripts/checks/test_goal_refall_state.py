"""CPU boundary tests against the production goal automaton, without starting Isaac."""
import ast
import math
from pathlib import Path
import unittest
import torch

PATH = Path(__file__).resolve().parents[2] / 'source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/mdp/getup/goal_mode.py'
ns = dict(torch=torch, math=math, RECOVERY=0, STANDING=1)
tree = ast.parse(PATH.read_text())
exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GoalModeState'],type_ignores=[]),str(PATH),'exec'), ns)

class RefallStateTests(unittest.TestCase):
    def setUp(self):
        self.cfg=dict(enter_height=.58,exit_height=.45,enter_tilt_deg=25.,exit_tilt_deg=55.,enter_duration_s=.2,exit_duration_s=.3,enter_speed=.5,enter_spin=.8,min_progress=.02,grace_time=8.,patience=6.)
        self.s=ns['GoalModeState'](3,'cpu');self.s.mode[:]=1
    def step(self, height, root=None, torso=None):
        self.s.update(torch.tensor(height),torch.ones(3) if root is None else torch.tensor(root),torch.ones(3) if torso is None else torch.tensor(torso),torch.ones(3,dtype=torch.bool),torch.zeros(3),torch.zeros(3),.02,self.cfg)
    def test_each_exit_condition_starts_fresh_recovery(self):
        self.s.recovery_age[:]=25;self.s.idle_s[:]=20;self.s.best_height[:]=.7
        for _ in range(14):self.step([.3,.64,.64],[1.,0.,1.],[1.,1.,0.])
        self.assertTrue((self.s.mode==1).all())
        self.step([.3,.64,.64],[1.,0.,1.],[1.,1.,0.])
        self.assertTrue((self.s.mode==0).all());self.assertTrue((self.s.recovery_age==0).all());self.assertTrue((self.s.idle_s==0).all())
        torch.testing.assert_close(self.s.best_height,torch.tensor([.3,.64,.64]))
        for _ in range(10):self.step([.64,.64,.64])
        self.assertTrue((self.s.mode==1).all())
    def test_severe_exit_immediate_and_fresh_clock(self):
        self.cfg.update(severe_exit_height=.50,severe_exit_tilt_deg=42.)
        self.s.recovery_age[:]=20;self.s.idle_s[:]=20
        self.step([.49,.64,.64],[1.,math.cos(math.radians(43)),1.],[1.,1.,math.cos(math.radians(43))])
        self.assertTrue((self.s.mode==0).all())
        self.assertTrue((self.s.recovery_age==0).all())
        self.assertTrue((self.s.idle_s==0).all())
    def test_severe_boundary_does_not_fire(self):
        self.cfg.update(severe_exit_height=.50,severe_exit_tilt_deg=42.)
        self.step([.50,.64,.64],[1.,math.cos(math.radians(41)),1.],[1.,1.,math.cos(math.radians(41))])
        self.assertTrue((self.s.mode==1).all())
    def test_noncontinuous_exit_does_not_accumulate(self):
        for _ in range(10):self.step([.3,.3,.3])
        self.step([.64,.64,.64])
        for _ in range(10):self.step([.3,.3,.3])
        self.assertTrue((self.s.mode==1).all())
    def test_partial_reset_does_not_reset_other_environment(self):
        self.s.recovery_age[:]=10;self.s.idle_s[:]=9
        self.s.reset(torch.tensor([1]),torch.tensor([.2]),torch.tensor([False]))
        self.assertEqual(self.s.recovery_age.tolist(),[10.,0.,10.])
        self.assertEqual(self.s.mode.tolist(),[1,0,1])

if __name__=='__main__':unittest.main(verbosity=2)
