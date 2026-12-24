"""专项槽位、有限时域和 PPO 分组回归。"""
from types import SimpleNamespace as NS
import unittest

import torch

from x2_style_mimic.algorithms.amp.ppo_goal_window import route_advantages
from x2_style_mimic.tasks.manager_based.x2_style_mimic import x2_v140_getup_env_cfg as config
from x2_style_mimic.tasks.manager_based.x2_style_mimic.episode_metrics import log_episode_metrics
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup import specialist as sp
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.getup_births import resolve_birth_probabilities
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.goal_mode import goal_state


class SpecialistTests(unittest.TestCase):
    def setUp(self):
        cfg = config.X2V140MultiMotionGetUpEnvCfg()
        self.env = NS(cfg=cfg, step_dt=.02, num_envs=4096, device='cpu',
                      episode_length_buf=torch.full((4096,), 1200), max_episode_length=1200)
        self.probs = resolve_birth_probabilities(cfg.events.reset_from_reference.params["birth_probabilities"])
        self.ids = torch.arange(4096)
        self.births = sp.sample_births(self.env, self.ids, self.probs)

    def test_episode_metrics_separate_specialist_births(self):
        env = self.env
        env._getup_assist = NS(stage=0, levels=[100.0])
        env._getup_reference_motion_paths = ["example_prone_0.npz"]
        course = NS(active=True, stage=0, static_probability=0.1)
        stats = {
            "birth_types": torch.tensor([0, sp.STANDING_RSI, sp.WALK_RSI]),
            "motion_ids": torch.zeros(3, dtype=torch.long),
            "hold_seconds": torch.tensor([0., 3., 1.]),
            "max_hold_seconds": torch.tensor([1., 4., 1.]),
            "first_success_time": torch.tensor([-1., 3., -1.]),
            "succeeded": torch.tensor([False, True, False]),
            "standing_source": torch.tensor([-1, 1, -1]),
            "finished_specialist_horizon": torch.tensor([False, True, True]),
            "walk_fell": torch.zeros(3, dtype=torch.bool),
            "walk_distance": torch.tensor([0., 0., 2.]),
            "moving_steps": torch.tensor([0, 0, 100]),
            "tracked_steps": torch.tensor([0, 0, 80]),
            "walk_success": torch.tensor([False, False, True]),
        }
        log = {}
        log_episode_metrics(env, log, stats, course)
        self.assertEqual(log["GetUp/success_rate"], 0.0)
        self.assertNotIn("GetUp/first_success_seconds", log)
        self.assertEqual(log["StandingRSI/transition_success_rate"].item(), 1.0)
        self.assertEqual(log["WalkRSI/success_rate"].item(), 1.0)
        self.assertAlmostEqual(log["WalkRSI/tracking_rate"].item(), 0.8)

    def test_slots_and_partial_resets(self):
        slots = self.env._specialists
        self.assertEqual(slots.branch.bincount().tolist(), [2867, 0, 0, 0, 0, 0, 410, 0, 819])
        self.assertFalse((self.births == sp.PUSH_RSI).any())
        slots.remaining.sub_(30)
        ids = self.ids[::3]
        again = sp.sample_births(self.env, ids, self.probs)
        for branch in (5, 6, 8):
            self.assertTrue(torch.equal(again == branch, self.births[ids] == branch))
        self.assertTrue(torch.equal(slots.remaining[ids], slots.limit[ids]))
        self.assertTrue(torch.equal(slots.remaining[1::3], slots.limit[1::3]-30))
        context = sp.critic_context(self.env)
        self.assertFalse(context[~slots.active].any())
        self.assertFalse(context[self.births == 8, :2].any())
        self.assertTrue((context[self.births == 8, 2] > 0).all())
        self.assertTrue((context[self.births == 6, 0] == 1).all())
        self.assertFalse(context[:, 1].any())

    def test_push_slots_can_be_reenabled_for_finetuning(self):
        mix = dict(self.env.cfg.events.reset_from_reference.params["birth_probabilities"],
                   standing_rsi=.10, push_rsi=.10)
        slots = sp.SpecialistSlots(self.env, resolve_birth_probabilities(mix))
        self.env._specialists = slots
        pushed = slots.draw(self.ids) == sp.PUSH_RSI
        self.assertEqual(pushed.sum().item(), 410)
        self.assertTrue(torch.equal(sp.critic_context(self.env)[:, 1].bool(), pushed))

    def test_terminal_and_timeout_disjoint(self):
        env = self.env
        slots = env._specialists
        state = goal_state(env)
        self.assertTrue(torch.equal(sp.ordinary_timeout(env), ~slots.active))
        self.assertTrue(torch.equal(sp.specialist_end(env), slots.active))
        state.mode.fill_(2)
        self.assertFalse(sp.specialist_end(env).any())
        slots.remaining.sub_(500)
        self.assertTrue(torch.equal(sp.specialist_end(env), self.births == 6))
        slots.remaining.sub_(100)
        self.assertTrue(torch.equal(sp.specialist_end(env), (self.births == 6) | (self.births == 8)))
        slots.remaining.sub_(200)
        self.assertTrue(torch.equal(sp.specialist_end(env), slots.active))

    def test_specialists_excluded_after_temporary_flags_clear(self):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.goal_mode import no_height_progress_in_recovery
        env = self.env
        s = goal_state(env)
        s.recovery_age.fill_(9.)
        s.idle_s.fill_(7.)
        env._getup_progress_snapshot = {"hold_seconds": torch.zeros_like(s.idle_s)}
        self.assertTrue(torch.equal(no_height_progress_in_recovery(env), ~env._specialists.active))
        self.assertTrue(torch.equal(sp.specialist_end(env), env._specialists.active))
        s.mode.fill_(1)
        self.assertFalse(no_height_progress_in_recovery(env).any())

    def test_route_normalization(self):
        raw = torch.tensor([1., 3., 40., 80., 7., 8., 2.]).view(1, 7, 1)
        modes = torch.tensor([[0, 0, 1, 1, 1, 1, 2]])
        cmd = torch.zeros(1, 7, 3)
        cmd[0, 3, 0] = .09
        cmd[0, 4:6, 0] = .5
        norm = route_advantages(raw, modes, cmd, 2, .1)
        # Recovery 和 Walk 的组内标准差低于下限，Stand 保持正常标准化。
        floor = .25 * raw.std(unbiased=False)
        expected = torch.tensor([-1., 1., -20., 20., -.5, .5])
        expected /= torch.tensor([floor, floor, 20., 20., floor, floor])
        torch.testing.assert_close(norm.flatten()[:6], expected)
        self.assertAlmostEqual(norm.flatten()[-1].item(), ((2-raw.mean()) / raw.std(unbiased=False)).item())

    def test_small_variance_scale_floor(self):
        modes = torch.zeros(1024, dtype=torch.long)
        modes[:128] = 2
        raw = torch.linspace(-1., 1., 1024)
        raw[:128] = torch.linspace(-.001, .001, 128)
        norm = route_advantages(raw, modes, torch.zeros(1024, 3), 128, .1)
        expected = (raw[:128] - raw[:128].mean()) / (.25 * raw.std(unbiased=False))
        torch.testing.assert_close(norm[:128], expected)
        self.assertLess(norm[:128].std().item(), .005)

    def test_ppo_returns_unchanged(self):
        from x2_style_mimic.algorithms.amp.ppo_goal_window import GoalAMPWindowPPO, PPO
        alg = GoalAMPWindowPPO.__new__(GoalAMPWindowPPO)
        alg.amp_cfg = {"route_advantage_min_samples": 2}
        alg.num_modes, alg._getup_env = 3, self.env
        alg.gamma, alg.lam, alg.normalize_advantage_per_mini_batch = .99, .95, False
        alg.critic = lambda obs: torch.ones(6, 1)
        modes = torch.tensor([[0, 0, 1, 1, 2, 2]]).repeat(2, 1)
        st = alg.storage = NS(num_transitions_per_env=2, values=torch.zeros(2, 6, 1),
                              returns=torch.zeros(2, 6, 1), dones=torch.zeros(2, 6, 1),
                              rewards=torch.arange(12).reshape(2, 6, 1).float(),
                              observations={"goal": torch.nn.functional.one_hot(modes, 3),
                                            "velocity_command": torch.zeros(2, 6, 3)})
        st.dones[0, 0] = 1
        PPO.compute_returns(alg, {})
        expected = st.returns.clone()
        alg.compute_returns({})
        torch.testing.assert_close(st.returns, expected)
        for i in range(3):
            self.assertAlmostEqual(st.advantages[modes == i].mean().item(), 0, places=5)
