"""CPU regression checks of the production controller, without starting Isaac."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / 'source/x2_style_mimic/x2_style_mimic/tasks/manager_based/x2_style_mimic/mdp/getup/push_curriculum.py'
PACKAGE = '_push_curriculum_checks'
package = types.ModuleType(PACKAGE)
package.__path__ = [str(PATH.parent)]
sys.modules[PACKAGE] = package
goal = types.ModuleType(PACKAGE + '.goal_mode')
goal.STANDING = 1
goal.goal_state = lambda env: env.goal
sys.modules[goal.__name__] = goal
spec = importlib.util.spec_from_file_location(PACKAGE + '.push_curriculum', PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Robot:
    joint_names = ['left', 'right']

    def __init__(self, count):
        self.data = types.SimpleNamespace(
            joint_pos_limits=types.SimpleNamespace(torch=torch.tensor([[[-1., 1.], [-1., 1.]]]).repeat(count, 1, 1)),
            root_link_vel_w=types.SimpleNamespace(torch=torch.zeros(count, 6)),
            root_quat_w=types.SimpleNamespace(torch=torch.tensor([[0., 0., 0., 1.]]).repeat(count, 1)),
        )

    def write_root_link_velocity_to_sim_index(self, root_velocity, env_ids):
        self.data.root_link_vel_w.torch[env_ids] = root_velocity


class PushTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.reference = Path(self.directory.name) / 'standing.npz'
        np.savez(self.reference, joint_names=np.array(['right', 'left']),
                 joint_pos=np.array([[.2, .1]]), root_pos_w=np.array([[1., 2., .67]]),
                 root_quat_xyzw=np.array([[0., 0., 0., 1.]]),
                 metadata_json=np.array(json.dumps({'ground_z': 0.})))

    def make(self, count=10, **changes):
        cfg = dict(enabled=True, standing_motion_file=str(self.reference),
                   enable_success_rate=.7, enable_stable_rate=.6, getup_window=10,
                   gate_check_episodes=2, enable_checks=3, standing_probability=.2,
                   velocity_levels=((.2, .2), (.3, .3)), push_interval=(2., 4.),
                   recovery_timeout=6., recovery_hold=.06, push_window=8,
                   push_check_samples=4, min_direction_samples=1,
                   raise_recovery_rate=.85, lower_recovery_rate=.6)
        cfg.update(changes)
        env = types.SimpleNamespace(
            num_envs=count, device='cpu', step_dt=.02,
            cfg=types.SimpleNamespace(push_curriculum_cfg=cfg, assist_force_levels=(100., 0.),
                                      episode_length_s=20.,
                                      terminations=types.SimpleNamespace(progress=types.SimpleNamespace(params={'hold_time': 3.}))),
            scene={'robot': Robot(count)}, episode_length_buf=torch.full((count,), 200),
            _getup_birth_types=torch.zeros(count, dtype=torch.long),
            _getup_progress_snapshot={'hold_seconds': torch.full((count,), 3.)},
            goal=types.SimpleNamespace(mode=torch.ones(count, dtype=torch.long),
                                       succeeded=torch.zeros(count, dtype=torch.bool)),
        )
        with torch.inference_mode():
            course = module.get_push_curriculum(env)
        return env, course

    def stats(self, count, birth=0, successes=None, stable=None):
        return dict(birth_types=torch.full((count,), birth),
                    assist_episode_force_n=torch.zeros(count),
                    assist_episode_stage=torch.ones(count, dtype=torch.long),
                    succeeded=torch.tensor(successes if successes is not None else [True] * count),
                    hold_seconds=torch.tensor(stable if stable is not None else [3.] * count))

    def arm(self, env, course):
        course.active = True
        env._getup_birth_types.fill_(5)
        env.goal.succeeded.fill_(True)
        course.before_step()

    def test_reference_name_mapping_and_no_draw_before_activation(self):
        env, course = self.make()
        torch.testing.assert_close(course.standing_joints, torch.tensor([.1, .2]))
        torch.testing.assert_close(course.standing_root[:3], torch.tensor([0., 0., .67]))
        rng = torch.get_rng_state().clone()
        self.assertFalse(course.choose_standing_births(100).any())
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_seventy_sixty_requires_three_fresh_checks(self):
        env, course = self.make()
        ids = torch.arange(10)
        course.finish_episodes(ids, self.stats(10, successes=[True] * 7 + [False] * 3,
                                              stable=[3.] * 6 + [0.] * 4), torch.ones(10))
        self.assertEqual(course.gate_checks_passed, 1)
        self.assertFalse(course.active)
        # No eligible data cannot count as another confirmation.
        for _ in range(5):
            course.finish_episodes(ids, self.stats(10, birth=5), torch.ones(10))
        self.assertEqual(course.gate_checks_passed, 1)
        for expected in (2, 3):
            course.finish_episodes(ids[:2], self.stats(2), torch.ones(2))
            self.assertEqual(course.gate_checks_passed, expected)
        self.assertTrue(course.active)

    def test_rsi_assisted_and_nonfinal_stage_do_not_open_course(self):
        env, course = self.make()
        for change in ('rsi', 'standing', 'assist', 'stage'):
            stats = self.stats(10)
            if change == 'rsi': stats['birth_types'].fill_(2)
            if change == 'standing': stats['birth_types'].fill_(5)
            if change == 'assist': stats['assist_episode_force_n'].fill_(25.)
            if change == 'stage': stats['assist_episode_stage'].zero_()
            course.finish_episodes(torch.arange(10), stats, torch.ones(10))
        self.assertFalse(course.getup_results)
        self.assertFalse(course.active)

    def test_standing_allocation_is_twenty_percent_only_when_active(self):
        env, course = self.make()
        course.active = True
        torch.manual_seed(42)
        share = course.choose_standing_births(10000).float().mean().item()
        self.assertTrue(.18 < share < .22)

    def test_success_and_mode_and_birth_gates(self):
        env, course = self.make(4)
        course.active = True
        env._getup_birth_types.fill_(5)
        course.before_step()
        self.assertEqual(course.total_pushes, 0)
        env.goal.succeeded.fill_(True)
        env.goal.mode.zero_()
        course.before_step()
        self.assertEqual(course.total_pushes, 0)
        env.goal.mode.fill_(1)
        env._getup_birth_types.zero_()
        course.before_step()
        self.assertEqual(course.total_pushes, 0)

    def test_heading_relative_directions_preserve_other_velocities(self):
        env, course = self.make(4)
        root = env.scene['robot'].data
        root.root_quat_w.torch[:] = torch.tensor([0., 0., 2 ** -.5, 2 ** -.5])
        root.root_link_vel_w.torch[:, 2:] = torch.tensor([.3, .4, .5, .6])
        self.arm(env, course)
        torch.testing.assert_close(root.root_link_vel_w.torch[:, :2],
                                   torch.tensor([[0., .2], [-.2, 0.], [0., -.2], [.2, 0.]]), atol=1e-6, rtol=0)
        torch.testing.assert_close(root.root_link_vel_w.torch[:, 2:], torch.tensor([[.3, .4, .5, .6]]).repeat(4, 1))

    def test_no_push_when_remaining_episode_cannot_fit_recovery(self):
        env, course = self.make(4)
        env.episode_length_buf.fill_(750)
        self.arm(env, course)
        self.assertEqual(course.total_pushes, 0)

    def test_continuous_recovery_and_no_double_count(self):
        env, course = self.make(1)
        self.arm(env, course)
        for _ in range(2):
            course.after_step(torch.tensor([False]), {'hold_seconds': torch.tensor([.1])}, torch.tensor([1]))
        self.assertTrue(course.pending[0])
        course.after_step(torch.tensor([False]), {'hold_seconds': torch.tensor([0.])}, torch.tensor([2]))
        for _ in range(3):
            course.after_step(torch.tensor([False]), {'hold_seconds': torch.tensor([.1])}, torch.tensor([1]))
        self.assertEqual(list(course.push_results), [(0, True, True)])
        course.after_step(torch.tensor([False]), {'hold_seconds': torch.tensor([.1])}, torch.tensor([1]))
        self.assertEqual(len(course.push_results), 1)

    def test_terminal_last_frame_can_complete_recovery(self):
        env, course = self.make(1)
        self.arm(env, course)
        for _ in range(2):
            course.after_step(torch.tensor([False]), {'hold_seconds': torch.tensor([.1])}, torch.tensor([1]))
        course.finish_episodes(torch.tensor([0]), self.stats(1, birth=5), torch.tensor([1]))
        self.assertEqual(list(course.push_results), [(0, True, False)])
        course.reset(torch.tensor([0]))
        course.after_step(torch.tensor([True]), {'hold_seconds': torch.tensor([0.])}, torch.tensor([0]))
        self.assertEqual(len(course.push_results), 1)

    def test_recovery_entry_or_unfinished_terminal_is_failure(self):
        for terminal in (False, True):
            env, course = self.make(1)
            self.arm(env, course)
            if terminal:
                course.finish_episodes(torch.tensor([0]), self.stats(1, birth=5), torch.tensor([1]))
            else:
                course.after_step(torch.tensor([False]), {'hold_seconds': torch.tensor([0.])}, torch.tensor([0]))
            self.assertEqual(list(course.push_results), [(0, False, False)])

    def test_level_requires_all_directions_and_discards_old_generation(self):
        env, course = self.make(4)
        self.arm(env, course)
        course._finish_pushes(torch.arange(4), torch.ones(4, dtype=torch.bool))
        self.assertEqual(course.level, 1)
        self.assertEqual(course.generation, 1)
        self.assertFalse(course.push_results)
        course.pending[0] = True
        course.pending_generation[0] = 0
        course._finish_pushes(torch.tensor([0]), torch.tensor([True]))
        self.assertFalse(course.push_results)
        # A complete four-direction failure window demotes difficulty.
        course.pending[:] = True
        course.pending_generation[:] = 1
        course.direction[:] = torch.arange(4)
        course._finish_pushes(torch.arange(4), torch.zeros(4, dtype=torch.bool))
        self.assertEqual(course.level, 0)
        self.assertEqual(course.generation, 2)

    def test_checkpoint_restores_global_progress_but_not_inflight_pushes(self):
        env, course = self.make(4)
        self.arm(env, course)
        course.getup_results.extend([(True, False), (True, True)])
        saved = deepcopy(course.state_dict())
        env2, restored = self.make(4)
        restored.load_state_dict(saved)
        self.assertEqual(restored.state_dict(), saved)
        self.assertFalse(restored.pending.any())
        invalid = deepcopy(saved)
        invalid['level'] = 999
        with self.assertRaises(ValueError): restored.load_state_dict(invalid)
        self.assertEqual(restored.state_dict(), saved)

    def test_configuration_and_reference_validation(self):
        for changes in (dict(getup_window=0), dict(push_window=3),
                        dict(standing_probability=1.1), dict(recovery_hold=7.),
                        dict(velocity_levels=((.5, .2),))):
            with self.assertRaises(ValueError): self.make(**changes)
        with np.load(self.reference) as z: data = {k: z[k] for k in z.files}
        data['joint_pos'] = np.array([[5., 0.]])
        np.savez(self.reference, **data)
        with self.assertRaisesRegex(ValueError, '硬限位'): self.make()


if __name__ == '__main__':
    unittest.main()
