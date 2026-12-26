"""CPU boundary tests against the production three-mode automaton."""
import ast
import math
from pathlib import Path
import unittest
import types
import torch

TASK = Path(__file__).resolve().parents[2] / 'source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic'
PATH = TASK / 'mdp/getup/goal_mode.py'
ns = dict(torch=torch, math=math, RECOVERY=0, STANDING=1, BALANCE_RECOVERY=2)
tree = ast.parse(PATH.read_text())
exec(compile(ast.Module(body=[n for n in tree.body if (isinstance(n, ast.ClassDef) and n.name=='GoalModeState') or (isinstance(n, ast.FunctionDef) and n.name in ('goal_state', 'goal_observation', 'reset_goal_mode'))], type_ignores=[]), str(PATH), 'exec'), ns)

class RefallStateTests(unittest.TestCase):
    def setUp(self):
        # Boundary inputs for the legacy three-mode branch only.
        self.cfg = dict(
            enter_height=.58, exit_height=.45, severe_exit_height=.50, severe_exit_tilt_deg=42.,
            enter_tilt_deg=25., exit_tilt_deg=55., enter_duration_s=.20, exit_duration_s=.30,
            enter_speed=.50, enter_spin=.80, min_progress=.02, grace_time=8., patience=6.,
            balance_enter_height=.56, balance_enter_tilt_deg=28., balance_enter_speed=.55,
            balance_enter_spin=.90, balance_enter_duration_s=.06, balance_return_height=.60,
            balance_return_tilt_deg=15., balance_return_speed=.20, balance_return_spin=.40,
            balance_return_duration_s=.50,
        )
        self.s = ns['GoalModeState'](3, 'cpu')
    def step(self, height=.64, tilt=0., speed=0., n=1):
        for _ in range(n):
            self.s.update(torch.full((3,), height), torch.full((3,), math.cos(math.radians(tilt))), torch.full((3,), math.cos(math.radians(tilt))), torch.ones(3,dtype=torch.bool), torch.full((3,),float(speed)), torch.zeros(3), .02, self.cfg)
    def test_recovery_never_enters_balance_directly(self):
        self.step(speed=.6,n=30)
        self.assertTrue((self.s.mode==0).all())
        self.step(n=9);self.assertTrue((self.s.mode==0).all())
        self.step();self.assertTrue((self.s.mode==1).all())
    def test_balance_entry_and_return_debounce(self):
        self.s.succeeded.fill_(True)
        self.s.mode.fill_(1)
        self.step(speed=.6,n=2);self.assertTrue((self.s.mode==1).all())
        self.step(speed=.6);self.assertTrue((self.s.mode==2).all())
        self.step(n=24);self.assertTrue((self.s.mode==2).all())
        self.step();self.assertTrue((self.s.mode==1).all())
    def test_noncontinuous_disturbance_does_not_accumulate(self):
        self.s.succeeded.fill_(True)
        self.s.mode.fill_(1)
        self.step(speed=.6,n=2);self.step();self.step(speed=.6,n=2)
        self.assertTrue((self.s.mode==1).all())
    def test_severe_priority_and_fresh_recovery(self):
        for old in (1,2):
            self.s.mode.fill_(old);self.s.recovery_age.fill_(20);self.s.idle_s.fill_(20)
            self.step(tilt=43)
            self.assertTrue((self.s.mode==0).all())
            self.assertTrue((self.s.recovery_age==0).all())
            self.assertTrue((self.s.idle_s==0).all())
            self.assertTrue((self.s.reward_mode==old).all())
    def test_partial_reset_preserves_terminal_reward_snapshots(self):
        self.s.succeeded.fill_(True)
        self.s.mode.fill_(2);self.s.balance_reward.fill_(.7)
        self.s.reward_mode.fill_(2);self.s.next_mode.fill_(2)
        self.s.reset(torch.tensor([1]),torch.tensor([.2]),torch.tensor([False]))
        self.assertEqual(self.s.mode.tolist(),[2,0,2])
        self.assertEqual(self.s.succeeded.tolist(),[True,False,True])
        self.assertTrue((self.s.balance_reward==.7).all())
        self.assertTrue((self.s.reward_mode==2).all())

    def test_upright_rsi_birth_initializes_standing_without_success(self):
        # Production reset path: do not force standing reference births through
        # Recovery or consult stale contact reports from the previous episode.
        from unittest.mock import patch
        env = types.SimpleNamespace(
            _goal_state=self.s,
            cfg=types.SimpleNamespace(goal_mode_cfg=self.cfg),
        )
        height = torch.tensor([.64, .12, .64])
        up = torch.ones(3)
        torso_up = torch.tensor([1., 1., math.cos(math.radians(60.))])
        self.s.succeeded.fill_(True)
        with patch.dict(ns, read_goal_geometry=lambda env: (height, up, torso_up)):
            ns['reset_goal_mode'](env, torch.arange(3))
        self.assertEqual(self.s.mode.tolist(), [1, 0, 0])
        self.assertFalse(self.s.succeeded.any())
        self.step(speed=.6, n=10)
        self.assertEqual(self.s.mode[0].item(), 1)
        self.assertFalse((self.s.mode==2).any())

    def test_success_gate_does_not_accumulate_before_success(self):
        self.s.mode.fill_(1)
        self.step(speed=.6,n=20)
        self.assertTrue((self.s.mode==1).all())
        self.assertTrue((self.s.exit_s==0).all())
        self.s.succeeded.fill_(True)
        self.step(speed=.6,n=2)
        self.assertTrue((self.s.mode==1).all())
        self.step(speed=.6)
        self.assertTrue((self.s.mode==2).all())
        self.step(tilt=43)
        self.assertTrue((self.s.mode==0).all())
        self.assertTrue(self.s.succeeded.all())

    def test_observation_uses_live_success_after_partial_reset(self):
        env=types.SimpleNamespace(_goal_state=self.s,cfg=types.SimpleNamespace(goal_mode_cfg=self.cfg))
        self.s.succeeded.fill_(True)
        self.s.reset(torch.tensor([1]),torch.tensor([.2]),torch.tensor([False]))
        obs=ns['goal_observation'](env)
        self.assertEqual(tuple(obs.shape),(3,6))
        self.assertEqual(obs[:,-1].tolist(),[1.,0.,1.])

# V140 locomotion and fall handling are covered in scripts/tests/test_v140_locomotion.py.
if __name__=='__main__': unittest.main(verbosity=2)
