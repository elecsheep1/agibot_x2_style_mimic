"""站立专项、动作窗口和重置边界回归测试。"""
from types import SimpleNamespace as NS
import unittest

import torch

from x2_style_mimic.algorithms.amp.reference_pool import PhaseReference
from x2_style_mimic.tasks.manager_based.x2_style_mimic import x2_v140_getup_env_cfg as config
from x2_style_mimic.tasks.manager_based.x2_style_mimic.agents.x2_v140_amp_cfg import X2V140MultiMotionAMPRunnerCfg
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.amp.amp_process import (
    AMP_JOINT_NAMES, AMP_JOINT_VERSION, align_joint_velocity, amp_observation,
)
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.goal_mode import goal_state
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.locomotion.locomotion import (
    update_locomotion, velocity_command_observation,
)
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.locomotion.standing_rsi import StandingRSI


class StandingTests(unittest.TestCase):
    def setUp(self):
        cfg = config.X2V140MultiMotionGetUpEnvCfg()
        self.amp = X2V140MultiMotionAMPRunnerCfg().algorithm.amp_cfg
        names = list(reversed(self.amp["robot_joint_names"]))
        self.robot = NS(joint_names=names)
        self.env = NS(cfg=cfg, scene={"robot": self.robot}, device="cpu", num_envs=4, step_dt=.02)
        self.ids = torch.tensor([3, 1, 0])
        self.mask = torch.tensor([True, False, True])

    def test_transition_fallback_and_partial_reset(self):
        e = self.env
        e.cfg.specialist_cfg["standing_mix"] = (0., 1., 0.)
        rsi = StandingRSI(e)
        dest = [torch.full((3, n), -1.) for n in (7, 6, 31, 31)]
        rsi.draw(self.ids, self.mask, *dest)
        self.assertEqual(rsi.source.tolist(), [0, -1, -1, 0])
        rsi.rows[1] = torch.arange(75)
        rsi.available[1] = True
        rsi.draw(self.ids, self.mask, *dest)
        result = torch.cat(dest, 1)
        torch.testing.assert_close(result[self.mask], rsi.rows[[1, 1]])
        self.assertTrue((result[1] == -1).all())
        self.assertEqual(rsi.source.tolist(), [1, -1, -1, 1])

    def test_standing_stays_quiet_after_real_success(self):
        e = self.env
        s = goal_state(e)
        e._getup_birth_types = torch.tensor([8, 0, 0, 8])
        cmd = torch.ones(4, 3)
        e.command_manager = NS(get_command=lambda name: cmd)
        e.episode_length_buf = torch.zeros(4, dtype=torch.long)
        e.max_episode_length = 1200
        e._getup_assist = NS(episode_stage=torch.zeros(4), levels=[0.], episode_force=torch.zeros(4))
        e._getup_progress_snapshot = {"hold_seconds": torch.full((4,), 4.)}
        e._push_curriculum = NS(active=True, cfg={"push_probability": .5})
        s.mode.fill_(1)
        s.reward_mode.fill_(1)
        s.walk_draw.zero_()
        s.push_draw.zero_()
        StandingRSI(e).start(e, self.ids, s)
        self.assertFalse(s.succeeded.any() or s.ever_succeeded.any())
        s.succeeded.fill_(True)
        update_locomotion(e, s, torch.ones(4), torch.ones(4), torch.ones(4, dtype=torch.bool),
                          torch.zeros(4), torch.zeros(4))
        self.assertEqual(s.walk_started.tolist(), [False, True, True, False])
        self.assertEqual(s.natural_push.tolist(), [False, True, True, False])
        self.assertFalse(velocity_command_observation(e)[[0, 3]].any())

    def test_selected_joint_set(self):
        expected = {f"waist_{axis}_joint" for axis in ("yaw", "pitch", "roll")}
        for side in ("left", "right"):
            expected.update(f"{side}_{joint}_joint" for joint in (
                "hip_pitch", "hip_roll", "hip_yaw", "knee",
                "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
            ))
        self.assertEqual(len(AMP_JOINT_NAMES), 19)
        self.assertEqual(set(AMP_JOINT_NAMES), expected)
        self.assertEqual(AMP_JOINT_NAMES, tuple(j for j in self.amp["joint_names"] if j in expected))

    def test_default_width_and_optional_joint_order(self):
        e = self.env
        pose = torch.zeros(4, 11, 7)
        pose[..., 6] = 1
        q = torch.arange(31.).expand(4, -1)
        self.robot.data = NS(
            root_link_pose_w=NS(torch=pose[:, 0]), root_link_vel_w=NS(torch=torch.zeros(4, 6)),
            body_link_pose_w=NS(torch=pose), body_link_vel_w=NS(torch=torch.zeros(4, 11, 6)),
            joint_pos=NS(torch=q), joint_vel=NS(torch=-q),
        )
        class Scene(dict):
            env_origins = torch.zeros(4, 3)
        e.scene = Scene(e.scene)
        asset = NS(name="robot", body_ids=slice(None))
        base = amp_observation(e, asset)
        self.assertEqual(base.shape, (4, 175))
        e.cfg.amp_joint_version = AMP_JOINT_VERSION
        state = amp_observation(e, asset)
        ids = [self.robot.joint_names.index(n) for n in AMP_JOINT_NAMES]
        self.assertEqual(state.shape, (4, 213))
        torch.testing.assert_close(state[:, 175:194], q[:, ids])
        torch.testing.assert_close(state[:, 194:], -q[:, ids])
        torch.testing.assert_close(base, state[:, :175])

    def test_default_reference_pools(self):
        pool = PhaseReference(self.amp, "cpu")
        for mode in range(4):
            sample = pool.sample(mode, 32)
            self.assertEqual(sample.shape, (32, 5, 175))
            self.assertTrue(torch.isfinite(sample).all())

    def test_optional_joint_velocity_boundaries(self):
        pool = PhaseReference(dict(self.amp, amp_joint_version=AMP_JOINT_VERSION), "cpu")
        ids = [self.amp["robot_joint_names"].index(n) for n in AMP_JOINT_NAMES]
        for clip, states in zip(pool.dataset.clips, pool.dataset.amp_states, strict=True):
            torch.testing.assert_close(states[:, 175:194], clip["joint_pos"][:, ids])
            torch.testing.assert_close(states[:, 194:], clip["joint_vel"][:, ids])
        for mode in range(4):
            sample = pool.sample(mode, 32)
            self.assertTrue(torch.isfinite(sample).all())
            expected = sample[:, :, 175:194].diff(dim=1) / .02
            torch.testing.assert_close(sample[:, 1:, 194:], expected)
            torch.testing.assert_close(sample[:, 0, 194:], expected[:, 0])
            copy = sample.clone()
            copy[..., 194:] = torch.nan
            align_joint_velocity(copy, .02)
            torch.testing.assert_close(copy, sample)
