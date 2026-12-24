"""V140 位置指令、腕部保护和观测的控制步时序。"""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from x2_style_mimic.tasks.manager_based.x2_style_mimic import x2_v140_getup_env_cfg as config
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.actions import (
    JointPositionAction,
    LimitedJointPositionAction,
)


class SimulatedAction(LimitedJointPositionAction):
    num_envs, device = 2, "cpu"


def init_action(term, cfg, env):
    term.cfg = cfg
    names = ["waist_pitch_joint", "left_wrist_roll_joint", "right_wrist_roll_joint"]
    term._joint_ids = [2, 0, 1]
    term._joint_names = [names[i] for i in term._joint_ids]
    term._scale, term._offset = 0.25, 0.0
    term._processed_actions = torch.zeros(2, 3)
    data = NS()
    for name, value in dict(
        joint_pos=0., joint_vel=0., default_joint_vel=0., joint_vel_limits=15.,
        joint_stiffness=5., joint_damping=0.45, joint_vel_target=0., joint_effort_limits=6.,
    ).items():
        setattr(data, name, NS(torch=torch.full((2, 3), value)))
    data.joint_pos_limits = NS(torch=torch.tensor([[[-2., 2.]]]).repeat(2, 3, 1))
    term._asset = NS(data=data, joint_names=names)


def process(term, action):
    term._raw_actions = action
    term._processed_actions.copy_(action * term._scale)


class WristActionTests(unittest.TestCase):
    def setUp(self):
        patches = patch.multiple(
            JointPositionAction, __init__=init_action, process_actions=process,
            apply_actions=lambda self: None, reset=lambda self, ids: None,
        )
        patches.start()
        self.addCleanup(patches.stop)
        cfg = config.GetUpActionsCfg().joint_pos
        self.term = SimulatedAction(cfg, NS(num_envs=2, step_dt=.02, cfg=NS(decimation=10)))
        self.term.reset()
        self.data = self.term._asset.data

    def test_feedback_delay_and_reset(self):
        term = self.term
        term._communication_delay_steps[:] = torch.tensor([0, 10])
        # 右腕速度为 -12 rad/s 时，目标上界为 (6.00 - 5.4) / 5 = 0.120 rad。
        self.data.joint_vel.torch[:, 2] = -12.
        action = torch.full((2, 3), 4.)
        term.process_actions(action)
        sent = torch.tensor([.120, .450, .450])
        for _ in range(10):
            term.apply_actions()
            torch.testing.assert_close(term.processed_actions[0], sent)
            torch.testing.assert_close(term.processed_actions[1], torch.zeros(3))
        torch.testing.assert_close(term.torque_history[:, 0, 0], torch.full((10,), 1.0))
        self.data.joint_vel.torch.zero_()
        for _ in range(2):  # 重复读观测不能推进历史。
            torch.testing.assert_close(term.policy_velocity[:, 0], torch.full((2,), -6.))
            torch.testing.assert_close(term.policy_action, torch.full((2, 3), .450 / .5))
        term.process_actions(action)
        # 以保护后的 0.120 开始限速，观测保留保护前的 0.450。
        torch.testing.assert_close(term.sent_action[:, 0], torch.full((2,), .570 / .25))
        torch.testing.assert_close(term.policy_action[:, 0], torch.full((2,), (.450 + .570) / .5))
        term.apply_actions()
        torch.testing.assert_close(term.processed_actions[1], sent)
        self.data.joint_pos.torch[0] = .2
        self.data.joint_vel.torch[0] = 1.
        term.reset(torch.tensor([0]))
        torch.testing.assert_close(term.policy_velocity[0], torch.ones(3))
        torch.testing.assert_close(term.policy_action[0], torch.full((3,), .8))
        torch.testing.assert_close(term.policy_action[1, 0], torch.tensor((.450 + .570) / .5))

    def test_empty_intersection(self):
        # 两腕的力矩区间分别在限速区间两边，腰部不得参与腕部保护。
        self.data.joint_vel.torch[:] = torch.tensor([30., -30., 30.])
        self.term.process_actions(torch.zeros(2, 3))
        expected = torch.tensor([.450, 0., -.450]).repeat(2, 1)
        torch.testing.assert_close(self.term.sent_action * .25, expected)
        torch.testing.assert_close(self.term.policy_action, torch.zeros(2, 3))

    def test_velocity_fraction_bounds(self):
        cfg = config.GetUpActionsCfg().joint_pos
        for fraction in (0., -0.1, 1.501, float("nan"), float("inf")):
            with self.subTest(fraction=fraction), self.assertRaisesRegex(ValueError, "target_velocity_fraction"):
                cfg.target_velocity_fraction = fraction
                SimulatedAction(cfg, NS(num_envs=2, step_dt=.02, cfg=NS(decimation=10)))

    def test_position_limits_after_wrist_projection(self):
        # 腕部力矩区间完全越过物理限位时，两侧仍须遵守位置边界。
        self.data.joint_pos.torch[:] = torch.tensor([1.9, -1.9, 1.9])
        self.term.reset()
        self.data.joint_vel.torch[:] = torch.tensor([0., -30., 30.])
        self.term.process_actions(torch.full((2, 3), 20.))
        expected = torch.tensor([2., 2., -2.]).repeat(2, 1)
        torch.testing.assert_close(self.term.sent_action * .25, expected)
