"""Standing RSI 独立课程的时序、分流和结算回归。"""
import unittest
from types import SimpleNamespace as NS

import torch

from x2_style_mimic.tasks.manager_based.x2_style_mimic import x2_v140_getup_env_cfg as config
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.getup_births import (
    STANDING_RSI, PUSH_RSI, WALK_RSI,
)
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.goal_mode import (
    BALANCE_RECOVERY, BALANCE_TIMEOUT, FULL_FALL, LOCOMOTION, RECOVERY, goal_state,
)
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.locomotion.standing_push import (
    StandingPush, standing_push_failure,
)


class Scene(dict):
    pass


class StandingPushTests(unittest.TestCase):
    def setUp(self):
        cfg = config.X2V140MultiMotionGetUpEnvCfg()
        branch = torch.tensor([STANDING_RSI] * 8 + [WALK_RSI, PUSH_RSI, 0, 0])
        n = len(branch)
        self.ids = torch.arange(n)
        self.stand = self.ids[:8]
        self.hold = torch.full((n,), 3.)
        self.velocity = torch.zeros(n, 6)
        self.pose = torch.zeros(n, 2, 7)
        robot = NS(body_names=["left_ankle_roll_link", "right_ankle_roll_link"])
        robot.data = NS(
            root_link_vel_w=NS(torch=self.velocity),
            root_quat_w=NS(torch=torch.tensor([[0., 0., 0., 1.]]).repeat(n, 1)),
            body_link_pose_w=NS(torch=self.pose),
        )
        def write(root_velocity, env_ids):
            self.velocity[env_ids] = root_velocity
        robot.write_root_link_velocity_to_sim_index = write
        scene = Scene(robot=robot)
        self.force = torch.full((2, n, 1, 1, 3), 10.)
        scene.sensors = {name + "_foot_ground_contact": NS(data=NS(force_matrix_w=NS(torch=force)))
                         for name, force in zip(("left", "right"), self.force)}
        self.env = e = NS(cfg=cfg, step_dt=.02, device="cpu", num_envs=n, scene=scene,
                          _getup_birth_types=branch.clone(), _getup_progress_snapshot={"hold_seconds": self.hold},
                          _specialists=NS(branch=branch, remaining=torch.full((n,), 450), limit=torch.full((n,), 600)))
        self.s = goal_state(e)
        self.s.mode.fill_(LOCOMOTION)
        self.s.succeeded.fill_(True)
        self.p = e._standing_push = StandingPush(e)
        self.stats = dict(birth_types=branch.clone(), finished_specialist_horizon=torch.ones(n, dtype=torch.bool),
                          hold_seconds=self.hold.clone())

    def issue(self):
        self.p.active = True
        self.p.reset(self.ids)
        self.p.assigned[self.stand] = True
        self.p.delay.zero_()
        self.p.before_step(self.env, self.s)

    def test_gate_counts_only_standing_and_checks_every_hundred(self):
        self.stats["hold_seconds"][8:] = 0.
        self.p.reset(self.ids)
        self.p.before_step(self.env, self.s)
        self.assertEqual(self.p.total, 0)
        for _ in range(87):
            self.p.finish_episodes(self.ids, self.stats)
        self.assertFalse(self.p.active)  # 696 次，500、600 两次通过
        self.assertEqual(self.p.passed, 2)
        self.p.finish_episodes(self.ids, self.stats)
        self.assertTrue(self.p.active)
        self.assertFalse(self.p.assigned.any())  # 不给在途回合补签
        self.p.reset(self.ids)
        self.assertTrue(torch.equal(self.p.enrolled, self.env._specialists.branch == STANDING_RSI))
        self.assertFalse(self.p.assigned[8:].any())

    def test_wait_and_push_once_only(self):
        e, s, p = self.env, self.s, self.p
        s.succeeded[0] = False
        self.hold[1] = 0.
        s.mode[2] = BALANCE_RECOVERY
        e._specialists.remaining[3] = 199  # 仅剩 3.98 秒
        e._specialists.remaining[7] = 200  # 恰好剩 4 秒仍能施推
        e._getup_birth_types[4] = WALK_RSI
        s.exit_s[5] = .02
        s.walk_active[6] = True
        self.issue()
        self.assertEqual(torch.where(p.sent)[0].tolist(), [7])
        self.assertFalse(s.push_sent.any() or s.natural_push.any() or s.push_rsi.any())
        self.assertFalse(self.velocity[8:].any())
        s.succeeded[0] = True
        p.delay[0] = 1
        p.before_step(e, s)
        self.assertEqual(p.total, 1)
        p.before_step(e, s)
        self.assertEqual(p.total, 2)
        self.assertTrue(.1 <= self.velocity[7, 0] <= .2)
        self.assertTrue(.1 <= self.velocity[0, 1] <= .2)
        self.assertFalse(self.velocity[:, 2:].any())
        p.before_step(e, s)
        self.assertEqual(p.total, 2)

    def test_terminal_event_is_exactly_minus_five_and_not_repeated(self):
        e, s, p = self.env, self.s, self.p
        self.hold[3] = 0  # 抽中但未实际施推
        self.issue()
        s.mode.fill_(RECOVERY)
        s.balance_exit.fill_(FULL_FALL)
        s.mode[1] = BALANCE_RECOVERY
        s.balance_exit[2] = BALANCE_TIMEOUT
        p.observe(e, s, self.hold)
        term = e.cfg.rewards.standing_push_failure
        cost = term.func(e) * term.weight * e.step_dt
        self.assertEqual(cost.tolist(), [-5., 0., 0., 0., -5., -5., -5., -5., 0., 0., 0., 0.])
        p.finish_episodes(self.ids, self.stats)
        self.assertEqual(p.metrics()["StandingPush/sent_given_assignment"], 7 / 8)
        self.assertEqual(p.metrics()["StandingPush/fall_rate"], 5 / 7)
        self.assertEqual(p.metrics()["StandingPush/first_stable_s"], 3.)
        p.reset(torch.tensor([0, 4, 10]))
        self.assertFalse(p.failed_now[0] or p.sent[0])
        self.assertTrue(p.pending[1])
        p.observe(e, s, self.hold)
        self.assertFalse(standing_push_failure(e).any())

    def test_later_first_stability_can_still_receive_push(self):
        e, s, p = self.env, self.s, self.p
        p.active = True
        p.reset(self.ids)
        p.assigned[self.stand] = True
        p.delay.fill_(75)  # 等待完整的 1.5 秒
        for remaining in range(299, 223, -1):  # 第 6.02 秒站稳，原先会漏推
            e._specialists.remaining.fill_(remaining)
            p.before_step(e, s)
        self.assertEqual(p.total, 8)
        self.assertTrue(torch.equal(torch.where(p.sent)[0], self.stand))

    def test_recovery_requires_full_window_and_preserves_first_hit_time(self):
        self.issue()
        e, s, p = self.env, self.s, self.p
        s.mode[1:3] = BALANCE_RECOVERY
        for _ in range(49):
            p.observe(e, s, self.hold)
        self.assertFalse(p.first_recovery_step.any())
        p.observe(e, s, self.hold)
        self.assertEqual(p.first_recovery_step[0], 50)
        self.assertTrue(p.pending[0])
        self.assertFalse(p.recovered.any())
        self.hold[0] = 0.  # 短暂失稳后再次站稳，仍保留第一次达标时间
        for _ in range(50):
            p.observe(e, s, self.hold)
        self.hold[0] = 1.
        s.mode[1] = LOCOMOTION
        for _ in range(49):
            p.observe(e, s, self.hold)
        self.assertFalse(p.recovered.any())
        p.observe(e, s, self.hold)
        self.assertTrue(p.recovered[0])
        self.assertTrue(p.recovered[1])  # 恰好第 150 步完成
        self.assertFalse(p.recovered[2] or p.pending.any())
        s.mode.fill_(RECOVERY)  # 第 151 步的跌倒不再归因于本次推扰
        s.balance_exit.fill_(FULL_FALL)
        p.observe(e, s, self.hold)
        self.assertFalse(standing_push_failure(e).any())
        p.finish_episodes(self.ids, self.stats)
        self.assertEqual(p.metrics()["StandingPush/recovery_rate"], 7 / 8)
        self.assertAlmostEqual(p.metrics()["StandingPush/recovery_time"], (6 * 1. + 3.) / 7)

    def test_fall_on_last_step_overrides_early_recovery_once(self):
        self.issue()
        e, s, p = self.env, self.s, self.p
        for _ in range(149):
            p.observe(e, s, self.hold)
        s.mode[:2] = RECOVERY
        s.balance_exit[0] = FULL_FALL
        s.balance_exit[1] = BALANCE_TIMEOUT
        p.observe(e, s, self.hold)
        self.assertFalse(p.pending.any() or p.recovered[:2].any())
        self.assertEqual(torch.where(p.failed_now)[0].tolist(), [0])
        term = e.cfg.rewards.standing_push_failure
        self.assertEqual((term.func(e) * term.weight * e.step_dt).sum(), -5.)
        p.finish_episodes(self.ids, self.stats)
        self.assertEqual(p.metrics()["StandingPush/recovery_rate"], 6 / 8)
        self.assertEqual(p.metrics()["StandingPush/fall_rate"], 1 / 8)
        p.observe(e, s, self.hold)
        self.assertFalse(standing_push_failure(e).any())
        p.reset(self.stand[:2])
        self.assertEqual(p.first_recovery_step[:3].tolist(), [0, 0, 50])

    def test_early_stability_followed_by_falls_cannot_promote(self):
        e, s, p = self.env, self.s, self.p
        self.stats["finished_specialist_horizon"][self.stand] = False
        self.stats["hold_seconds"][self.stand] = 0.
        for _ in range(50):
            s.mode.fill_(LOCOMOTION)
            self.hold.fill_(3.)
            self.issue()
            for _ in range(50):
                p.observe(e, s, self.hold)
            s.mode[self.stand] = BALANCE_RECOVERY
            self.hold[self.stand] = 0.
            for _ in range(20):
                p.observe(e, s, self.hold)
            s.mode[self.stand] = RECOVERY
            s.balance_exit[self.stand] = FULL_FALL
            p.observe(e, s, self.hold)
            self.assertTrue(p.failed_now[self.stand].all())
            p.finish_episodes(self.ids, self.stats)
        self.assertEqual((p.total, p.level, len(p.results)), (400, 0, 400))
        self.assertEqual(p.metrics()["StandingPush/recovery_rate"], 0.)
        self.assertEqual(p.metrics()["StandingPush/fall_rate"], 1.)

    def test_steps_exclude_slip_and_jump(self):
        self.issue()
        self.force[0, :2] = 0.
        self.force[1, 1] = 0.
        for _ in range(3):
            self.p.observe(self.env, self.s, self.hold)
        self.pose[:, 0, 0] = .08
        self.force.fill_(10.)
        self.p.observe(self.env, self.s, self.hold)
        self.assertEqual(torch.where(self.p.stepped)[0].tolist(), [0])

    def test_direction_floor_demotion_and_resume(self):
        p = self.p
        self.issue()
        for i in range(400):
            p.results.append((i % 4, i % 4 != 0 or i < 240, 0, 1, 56, 1))
        p._advance_level()
        self.assertEqual(p.level, 0)  # 总体 90%，前向仅 60%
        p.results.extend([(i % 4, 1, 0, 1, 56, 1) for i in range(400)])
        p._advance_level()
        self.assertEqual((p.level, p.generation, len(p.results)), (1, 1, 0))
        p.finish_episodes(self.ids, self.stats)
        self.assertFalse(p.results)  # 上一等级仍在途的回合
        p.results.extend([(i % 4, 0, 1, 0, 60, 0) for i in range(400)])
        new = StandingPush(self.env)
        new.load_state_dict(p.state_dict())
        self.assertEqual((new.level, new.total, len(new.results)), (1, 8, 400))
        self.assertFalse(new.pending.any() or new.sent.any() or new.failed_now.any())
        new._advance_level()
        self.assertEqual((new.level, new.generation), (0, 2))
