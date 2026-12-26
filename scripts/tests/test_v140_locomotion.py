"""CPU regression tests for the V140 velocity branch and actor."""
from types import SimpleNamespace as NS
import unittest

import torch
from tensordict import TensorDict

from x2_style_mimic.tasks.manager_based.x2_style_mimic import x2_v140_getup_env_cfg as config
from x2_style_mimic.tasks.manager_based.x2_style_mimic.agents import symmetry as mirror
from x2_style_mimic.tasks.manager_based.x2_style_mimic.agents.x2_v140_amp_cfg import X2V140MultiMotionAMPRunnerCfg
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup import goal_mode as gm
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.locomotion import locomotion as walk
from x2_style_mimic.algorithms.amp.goal_model import GoalMLPModel
from x2_style_mimic.algorithms.moe.moe_actor import HierarchicalMoEActor
from x2_style_mimic.algorithms.amp.reference_pool import PhaseReference


class Scene(dict):
    pass


class WalkTests(unittest.TestCase):
    def setUp(self):
        n = 8
        s = gm.GoalModeState(n, 'cpu')
        s.mode.fill_(gm.STANDING)
        s.succeeded.fill_(True)
        s.walk_draw.fill_(0.1)
        data = NS(root_pos_w=NS(torch=torch.zeros(n, 3)),
                  root_link_vel_w=NS(torch=torch.zeros(n, 6)),
                  root_lin_vel_b=NS(torch=torch.zeros(n, 3)),
                  root_ang_vel_b=NS(torch=torch.zeros(n, 3)))
        data.projected_gravity_b = NS(torch=torch.tensor([[0., 0., -1.]]).repeat(n, 1))
        data.body_link_pose_w = NS(torch=torch.zeros(n, 3, 7))
        data.body_link_pose_w.torch[..., 6] = 1.
        data.body_link_vel_w = NS(torch=torch.zeros(n, 3, 6))
        scene = Scene(robot=NS(data=data, body_names=[
            'torso_link', 'left_ankle_roll_link', 'right_ankle_roll_link']))
        scene.sensors = {side+'_foot_ground_contact': NS(data=NS(
            force_matrix_w=NS(torch=torch.zeros(n, 1, 1, 3)))) for side in ('left','right')}
        for sensor in scene.sensors.values():
            sensor.data.force_matrix_w_history = NS(torch=sensor.data.force_matrix_w.torch.unsqueeze(1))
        scene.env_origins = torch.zeros(n, 3)
        self.cfg = dict(config.X2V140MultiMotionGetUpEnvCfg().goal_mode_cfg)
        self.env = NS(_goal_state=s, scene=scene, step_dt=.02, cfg=NS(goal_mode_cfg=self.cfg, goal_tracking_cfg=config.X2V140MultiMotionGetUpEnvCfg().goal_tracking_cfg),
                      max_episode_length=1000, episode_length_buf=torch.full((n,), 300),
                      _getup_progress_snapshot={'hold_seconds': torch.full((n,), 3.)},
                      _getup_birth_types=torch.zeros(n, dtype=torch.long),
                      _getup_assist=NS(levels=(100, 0), episode_stage=torch.ones(n), episode_force=torch.zeros(n)),
                      command_manager=NS(get_command=lambda name: torch.tensor([[1., 0., .1]]).repeat(n, 1)))
        self.s = s

    def step(self, height=.64, speed=0., spin=0., torso_up=1., chest=.8):
        s = self.s
        h, up, v, w = [torch.full_like(s.enter_s, x) for x in (height, 1., speed, spin)]
        feet = torch.ones_like(s.succeeded)
        self.env.episode_length_buf.add_(1)
        s.reward_command.copy_(walk.velocity_command_observation(self.env))
        s.update(h, up, up * torso_up, feet, v, w, .02, self.cfg, torso_height=up * chest)
        walk.update_locomotion(self.env, s, h, up, feet, v, w)

    def fall(self):
        for _ in range(3):
            self.step(height=.2, torso_up=0., chest=.22)

    def test_walk_reward(self):
        e = self.env
        d = e.scene["robot"].data
        self.s.reward_mode.fill_(gm.LOCOMOTION)
        self.s.reward_mode[7] = gm.RECOVERY
        self.s.reward_command.copy_(e.command_manager.get_command("base_velocity"))
        d.root_pos_w.torch[:, 2] = .66
        d.root_pos_w.torch[1, 2] -= .08
        d.root_pos_w.torch[2, 2] += .08
        d.root_lin_vel_b.torch[:, 0] = 1.
        d.root_ang_vel_b.torch[:, 2] = .1
        d.body_link_pose_w.torch[3, 0, 3:7] = torch.tensor([.5, 0., 0., 3**.5/2])
        d.body_link_vel_w.torch[4:6, 1, 0] = .6
        force = e.scene.sensors["left_foot_ground_contact"].data.force_matrix_w.torch
        force[5:7, 0, 0, 2] = 30.
        d.body_link_vel_w.torch[6, 1, 0] = .06
        r = walk.walk_tracking_reward(e)
        torch.testing.assert_close(r[[0,4,6,7]], torch.tensor([1.25,1.25,1.45,0.]))
        torch.testing.assert_close(r[1], r[2])
        self.assertTrue((r[[1,3]] < r[0]).all())
        self.assertGreater(walk.foot_slip_penalty(e)[5], walk.foot_slip_penalty(e)[6])  # same contact, only one slips
        torch.testing.assert_close(self.s.locomotion_reward, r)

    def test_standing_six_axes_and_support(self):
        e, s = self.env, self.s
        s.reward_mode.fill_(gm.LOCOMOTION)
        d = e.scene["robot"].data
        d.root_pos_w.torch[:, 2] = .64
        for sensor in e.scene.sensors.values():
            sensor.data.force_matrix_w.torch[:, 0, 0, 2] = 30.
        e.scene.sensors["right_foot_ground_contact"].data.force_matrix_w.torch[7].zero_()
        d.root_link_vel_w.torch[1:7] = torch.diag(torch.tensor([.25, .25, .25, .60, .60, .60]))
        expected = torch.ones(8)
        expected[1:7] = .25 + .75 * torch.exp(torch.tensor(-1.))
        expected[7] = .25
        torch.testing.assert_close(walk.standing_tracking_reward(e), expected)
        torch.testing.assert_close(walk.walk_tracking_reward(e), torch.zeros(8))

        params = config.X2V140MultiMotionGetUpEnvCfg().rewards.standing_tracking.params
        torch.testing.assert_close(walk.standing_tracking_reward(e, **params), expected)

    def test_standing_deployment_contact_history_and_product(self):
        e = self.env
        self.s.reward_mode.fill_(gm.LOCOMOTION)
        e.cfg.control_contact_stride = 10
        robot = e.scene["robot"].data
        robot.root_pos_w.torch[:, 2] = .64
        for sensor in e.scene.sensors.values():
            sensor.data.force_matrix_w_history = NS(torch=torch.zeros(8, 21, 1, 1, 3))
        left, right = [sensor.data.force_matrix_w_history.torch[:, :, 0, 0, 2]
                       for sensor in e.scene.sensors.values()]
        left[:, 0] = 30.
        right[0, 0], right[1, 10], right[2, 20] = 30., 30., 30.
        right[3, 1], right[4, 0] = 30., 5.
        left[5, 0] = 0.
        robot.root_link_vel_w.torch[6:, [0, 5]] = torch.tensor([.25, .60])
        robot.root_pos_w.torch[7, 2] += .20
        expected = torch.tensor([1., 1., 1., .25, .25, .25, .25, .25 / 1.5])
        expected[6:] *= .25 + .75 * torch.exp(torch.tensor(-2.))
        term = config.X2V140MultiMotionGetUpEnvCfg().rewards.standing_tracking
        torch.testing.assert_close(term.func(e, **term.params), expected)
        torch.testing.assert_close(self.s.standing_reward, expected)

    def test_v140_assist_withdrawal(self):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.assistance import (
            HeightAssistanceCfg, height_assistance,
        )
        cfg = config.X2V140MultiMotionGetUpEnvCfg()
        self.assertEqual(cfg.assist_force_levels, (100., 75., 50., 25., 0.))
        self.assertEqual(cfg.assist_zero_probability, .50)
        curve = HeightAssistanceCfg(cfg.assist_full_below_height, cfg.assist_zero_above_height)
        height = torch.tensor([.20, .35, .50])
        cap = torch.full_like(height, cfg.assist_force_levels[0])
        force, latch = height_assistance(height, cap, torch.zeros_like(height, dtype=torch.bool), curve)
        torch.testing.assert_close(force, torch.tensor([100., 50., 0.]))
        force, _ = height_assistance(torch.zeros_like(height), cap, latch, curve)
        torch.testing.assert_close(force, torch.tensor([100., 100., 0.]))

    def test_assist_promotion_uses_independent_hold_and_equal_motion_rates(self):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.getup_assist import GetUpAssist

        env = NS(
            cfg=config.X2V140MultiMotionGetUpEnvCfg(), num_envs=4, device="cpu",
            scene={"robot": NS(find_bodies=lambda name: ([1], None))},
            _getup_motion_dataset_cache=(None, NS(weights=torch.ones(12))),
            _getup_birth_types=torch.tensor([0, 0, 0, 3]),
        )
        assist = GetUpAssist(env)
        assist.episode_force[2] = 50
        env.step_dt = .02
        self.assertEqual(assist.curriculum_angular_limit, .8)
        self.assertEqual(env.cfg.terminations.progress.params["maximum_angular_speed"], .5)
        self.assertEqual(env.cfg.terminations.progress.params["hold_time"], 3.)
        self.assertEqual(assist._curriculum_settings()["curriculum_angular_limit"], .8)
        valid = torch.ones(4, dtype=torch.bool)
        speed = torch.full((4,), .7)
        assist.observe_curriculum(valid, torch.tensor([.8, .7, .7, .7]), valid)
        for _ in range(23):
            assist.observe_curriculum(valid, speed, valid)
        assist.observe_curriculum(valid, speed, ~valid)
        self.assertFalse(assist.curriculum_passed.any())
        assist.observe_curriculum(valid, speed, valid)
        self.assertEqual(assist.curriculum_steps.tolist(), [24, 25, 0, 25])
        assist.observe_curriculum(~valid, speed, valid)
        self.assertFalse(assist.curriculum_steps.any())
        self.assertEqual(assist.curriculum_passed.tolist(), [False, True, False, True])
        assist.reset(torch.tensor([3]))
        self.assertEqual(assist.curriculum_passed.tolist(), [False, True, False, False])
        assist.finish_episodes(torch.arange(4), torch.zeros(4, dtype=torch.long), torch.zeros(4))
        self.assertEqual(list(assist.results[0]), [(False, False), (True, False)])
        self.assertFalse(assist.post_assist_succeeded.any())

        def fill(index, count, successes):
            rows = assist.results[index]
            rows.clear()
            rows.extend((j < successes, False) for j in range(count))

        for index in range(12):
            fill(index, 20, 12)
        self.assertFalse(assist._ready_to_advance())  # 240 < 256
        for index in range(4):
            fill(index, 25, 15)
        self.assertTrue(assist._ready_to_advance())
        fill(0, 25, 14)
        self.assertFalse(assist._ready_to_advance())
        for index in range(12):
            fill(index, 32, 30)
        # 默认仅要求采样覆盖，单条零成功率不会否决整体达标。
        self.assertEqual(assist.motion_floor, 0.0)
        fill(0, 15, 0)
        self.assertFalse(assist._ready_to_advance())
        fill(0, 16, 0)
        self.assertTrue(assist._ready_to_advance())

        # 显式恢复单条下限时，继续验证原有边界。
        assist.motion_floor = 0.20
        for count, successes in ((15, 15), (20, 3)):
            fill(0, count, successes)
            self.assertFalse(assist._ready_to_advance())
        fill(0, 20, 4)
        self.assertTrue(assist._ready_to_advance())

    def test_command_blend_and_mode_masks(self):
        e, s = self.env, self.s
        s.reward_mode.fill_(gm.LOCOMOTION)
        s.reward_mode[6:] = torch.tensor([gm.RECOVERY, gm.BALANCE_RECOVERY])
        s.reward_command[:, 0] = torch.tensor([0., .10, .25, .4, .6, 0., .25, .25])
        s.reward_command[5, 2] = -.25
        alpha = torch.tensor([0., 0., .5, 1., 1., .5, 0., 0.])
        # 即使实际静止也必须按照指令进行混合。
        standing = walk.standing_tracking_reward(e)
        walking = walk.walk_tracking_reward(e, linear_weight=0., angular_weight=0.)
        torch.testing.assert_close(standing, standing[0] * (1 - alpha) * (s.reward_mode == gm.LOCOMOTION))
        torch.testing.assert_close(walking, walking[4] * alpha)
        torch.testing.assert_close(s.standing_reward, standing)
        torch.testing.assert_close(s.locomotion_reward, walking)

    def test_progress_is_signed_and_reset_is_local(self):
        e, s = self.env, self.s
        s.reward_mode.fill_(gm.LOCOMOTION)
        s.reward_command[:, 0] = .6
        d = e.scene["robot"].data
        d.root_pos_w.torch[:, 2] = .66
        left, right = [v.data.force_matrix_w.torch[:, 0, 0, 2] for v in e.scene.sensors.values()]
        left.fill_(30.)
        for i in range(21):
            d.root_lin_vel_b.torch[:, 0] = torch.tensor([0., .6, -.6, .6*(-1)**i, 0., .6, .6, .6])
            right[4] = 30. if i % 16 == 0 else 0.
            score = walk.walk_tracking_reward(e)
            self.assertEqual(e._walk_sample[4, 10].item(), 0.)
        # 静止、跟踪、反向、往复摆动、原地踏步。
        torch.testing.assert_close(score[:5], torch.tensor([.30, 1.45, -.65, 1.25, .30]))
        s.reset([5], .6, torch.tensor([True]))
        s.reward_mode[6] = gm.BALANCE_RECOVERY
        d.root_lin_vel_b.torch.zero_()
        score = walk.walk_tracking_reward(e)
        torch.testing.assert_close(score[5:], torch.tensor([.30, 0., .50]))
        s.reward_mode[6] = gm.LOCOMOTION
        self.assertAlmostEqual(walk.walk_tracking_reward(e)[6].item(), .30, places=5)

    def test_stationary_cruise_and_first_step(self):
        e, s = self.env, self.s
        s.reward_mode.fill_(gm.LOCOMOTION)
        s.reward_command[:, 0] = torch.tensor([.6, .8, 1., 1.2]*2)
        e.scene["robot"].data.root_lin_vel_b.torch[4:, 0] = .1
        score = walk.walk_tracking_reward(e, angular_weight=0., pose_weight=0.)
        torch.testing.assert_close(score[:4], torch.zeros(4))
        self.assertTrue((score[4:] > 0).all())

    def test_cref_contact_window(self):
        e, s = self.env, self.s
        s.reward_mode.fill_(gm.LOCOMOTION)
        s.reward_command[:, 0] = 1.
        e.scene["robot"].data.root_lin_vel_b.torch[:, 0] = 1.
        force = e.scene.sensors["left_foot_ground_contact"].data.force_matrix_w.torch
        def score():
            return walk.walk_tracking_reward(e, linear_weight=0., angular_weight=0., pose_weight=0.)
        self.assertEqual(score()[0], 0.)
        force[:, 0, 0, 2] = 30.
        self.assertAlmostEqual(score()[0].item(), .20)
        force.zero_()
        s.reset([1], .1, torch.tensor([False]))
        for _ in range(9):
            r = score()
            self.assertAlmostEqual(r[0].item(), .20)
            self.assertEqual(r[1], 0.)
        self.assertEqual(score()[0], 0.)
        s.reward_command.zero_()
        s.reward_mode[1] = gm.RECOVERY
        torch.testing.assert_close(score()[:2], torch.zeros(2))

    def test_air_time_event_scaling(self):
        e, s = self.env, self.s
        cfg = config.X2V140MultiMotionGetUpEnvCfg().rewards.walk_tracking
        weight = X2V140MultiMotionAMPRunnerCfg().algorithm.amp_cfg["task_reward_weights"][3]
        s.reward_mode.fill_(gm.LOCOMOTION)
        s.reward_command[:, 0] = .8
        e.scene["robot"].data.root_pos_w.torch[:, 2] = .66
        e.scene["robot"].data.root_lin_vel_b.torch[:, 0] = .8
        left, right = [v.data.force_matrix_w.torch[:, 0, 0, 2] for v in e.scene.sensors.values()]
        def score():
            return cfg.func(e, **cfg.params)
        left.fill_(30.)
        right.fill_(30.)
        score()
        frames = torch.tensor([1, 5, 6, 14, 22, 23, 30, 0])
        for i in range(30, 0, -1):
            left.copy_(torch.where(frames >= i, 0., 30.))
            score()
        left.fill_(30.)
        landed = score()
        expected = torch.tensor([0., 0., 1/18, .5, 17/18, 1., 1., 0.]) * (.03 * weight)
        torch.testing.assert_close(e._walk_sample[:, 9], frames.float() * .02)
        torch.testing.assert_close(e._walk_sample[:, 10] * weight, expected)
        torch.testing.assert_close((landed - score()) * weight * e.step_dt, expected)
        self.assertFalse(e._walk_sample[:, 8:].any())
        s.reward_command.zero_()
        e.scene["robot"].data.root_lin_vel_b.torch.zero_()
        e.scene["robot"].data.root_pos_w.torch[:, 2] = e.cfg.goal_tracking_cfg["standing"]["target_root_height"]
        torch.testing.assert_close(score(), torch.zeros(8))
        torch.testing.assert_close(walk.standing_tracking_reward(e), torch.ones(8))

    def test_swing_reset_and_interruption(self):
        e, s = self.env, self.s
        s.reward_mode.fill_(gm.LOCOMOTION)
        s.reward_command[:, 0] = .8
        e.scene["robot"].data.root_lin_vel_b.torch[:, 0] = .8
        left, right = [v.data.force_matrix_w.torch[:, 0, 0, 2] for v in e.scene.sensors.values()]
        left.fill_(30.)
        right.fill_(30.)
        right[0] = 0.  # RSI 出生即悬空，不能凭初次落地拿分。
        def score():
            walk.walk_tracking_reward(e)
        score()
        right.zero_()
        for _ in range(12):
            score()
        left[1] = 0.  # 双脚离地
        s.reward_command[2] = 0.
        s.reward_mode[3] = gm.RECOVERY
        s.reward_mode[4] = gm.BALANCE_RECOVERY
        s.reset([5], .62, torch.tensor([True]))
        score()
        left.fill_(30.)
        s.reward_mode.fill_(gm.LOCOMOTION)
        s.reward_command[:, 0] = .8
        for _ in range(12):
            score()
        right.fill_(30.)
        s.reward_command[6] = 0.
        score()
        torch.testing.assert_close(e._walk_sample[:, 10], torch.tensor([0.] * 7 + [.03]))

    def test_single_pass_actor_export(self):
        cfg = X2V140MultiMotionAMPRunnerCfg()
        symmetry = cfg.to_dict()["algorithm"]["symmetry_cfg"]
        self.assertTrue(symmetry["use_mirror_loss"])
        self.assertFalse(symmetry["use_data_augmentation"])
        self.assertEqual(symmetry["mirror_loss_coeff"], 0.10)
        self.assertIs(cfg.algorithm.symmetry_cfg.data_augmentation_func, mirror.mirror_actor)
        self.assertEqual(cfg.actor.class_name, "x2_style_mimic.algorithms.moe.moe_actor:HierarchicalMoEActor")
        obs = TensorDict({"policy": torch.randn(5, 465), "velocity_command": torch.randn(5, 3)}, [5])
        actor = HierarchicalMoEActor(obs, cfg.obs_groups, "actor", 29, obs_normalization=True)
        actor.update_normalization(obs)
        actor.eval()
        batches = []
        hook = actor.mlp.encoder[0].register_forward_pre_hook(lambda module, args: batches.append(args[0].shape))
        actual = actor(obs)
        hook.remove()
        self.assertEqual(batches, [(5, 468)])
        self.assertEqual(actual.shape, (5, 29))
        self.assertFalse(any("mirror" in name for name in actor.state_dict()))
        actual.square().sum().backward()
        self.assertGreater(actor.mlp.encoder[0].weight.grad.norm().item(), 0)
        flat = torch.cat([obs["policy"], obs["velocity_command"]], dim=-1)
        torch.testing.assert_close(torch.jit.script(actor.as_jit())(flat), actual)
        torch.testing.assert_close(actor.as_onnx(verbose=False)(flat), actual)

    def test_walk_rsi_gate_and_fall(self):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.locomotion.walk_rsi import WalkRSI
        import json
        import numpy as np
        e, s = self.env, self.s
        e.cfg = config.X2V140MultiMotionGetUpEnvCfg()
        e.num_envs, e.device = 8, "cpu"
        e._getup_assist.stage = 0
        p = config.AMP_MOTION_MANIFEST
        with np.load(p.parent / json.loads(p.read_text())["motions"][-1]["file"]) as clip:
            e.scene["robot"].joint_names = clip["joint_names"].tolist()
        course = WalkRSI(e)
        self.assertAlmostEqual(course.weights.sum().item(), 1., places=5)
        self.assertTrue(course.active)
        restored = WalkRSI(e)
        restored.load_state_dict(course.state_dict())
        self.assertTrue(restored.active)
        ids = torch.arange(8)
        s.reset(ids, .64, torch.zeros(8, dtype=torch.bool))
        e._getup_birth_types[0] = 6
        restored.command.fill_(1.)
        restored.start(e, ids, s)
        self.assertFalse(s.succeeded.any())
        self.assertTrue(s.walk_active[0])
        self.assertEqual(s.next_mode[0], gm.RECOVERY)
        self.step()
        self.assertTrue(s.walk_active[0])
        self.fall()
        self.assertFalse(s.walk_active[0])
        self.assertFalse(s.walk_rsi[0])
        self.assertTrue(s.walk_fell[0])

    def test_walk_rsi_curriculum(self):
        import json
        import numpy as np
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.locomotion.walk_rsi import (
            WALK_RSI, WalkRSI,
        )
        e = self.env
        e.cfg = config.X2V140MultiMotionGetUpEnvCfg()
        e.num_envs, e.device = 600, "cpu"
        manifest = config.AMP_MOTION_MANIFEST
        with np.load(manifest.parent / json.loads(manifest.read_text())["motions"][-1]["file"]) as clip:
            e.scene["robot"].joint_names = clip["joint_names"].tolist()
        course = WalkRSI(e)

        def finish(n, succeeded, falls=0, static=False, birth=WALK_RSI):
            ids = torch.arange(n)
            course.finish_episodes(ids, {
                "birth_types": torch.full_like(ids, birth),
                "static_walk_birth": torch.full_like(ids, static, dtype=torch.bool),
                "walk_success": ids < succeeded,
                "walk_fell": ids >= n - falls,
            })

        self.assertEqual(course.static_probability, .10)
        course.birth_stage.fill_(0)
        finish(500, 500, birth=0)  # 自然起身后的行走不参与
        self.assertFalse(course.dynamic_results)
        finish(499, 200, 150)
        self.assertEqual(course.stage, 0)
        finish(1, 0)
        self.assertEqual(course.static_probability, .25)
        finish(500, 500)  # 上一阶段仍在途的回合
        self.assertFalse(course.dynamic_results)
        course.birth_stage.fill_(1)
        finish(500, 275, 125)
        finish(99, 15, static=True)
        self.assertEqual(course.stage, 1)
        saved = course.state_dict()
        course = WalkRSI(e)
        course.load_state_dict(saved)
        self.assertEqual(course.state_dict(), saved)
        course.birth_stage.fill_(1)
        finish(1, 0, static=True)
        self.assertEqual(course.static_probability, .40)
        course.birth_stage.fill_(2)
        finish(100, 30, static=True)
        finish(500, 325, 101)
        self.assertEqual(course.stage, 2)
        finish(500, 325, 100)
        self.assertEqual(course.static_probability, .50)
        self.assertEqual(course.stage, 3)

    def test_frequency_window(self):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.actions import ActionFrequencyMonitor
        a = torch.ones(2, 3)
        monitor = ActionFrequencyMonitor(a)
        for i in range(10):
            raw = a * (-1)**i
            result = monitor.push(raw, .25*raw)
        torch.testing.assert_close(result[0], torch.tensor([1.,2.,.5,1.]))
        monitor.reset([1])
        self.assertEqual(monitor.push(a, a)[:,0].tolist(), [1.,0.])

    def test_joint_randomization(self):
        from unittest.mock import Mock
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.joint_dynamics import randomize_joint_dynamics
        robot = Mock()
        env = NS(scene={"robot": robot}, device="cpu", num_envs=100)
        randomize_joint_dynamics(env, None, NS(name="robot",joint_ids=[1,3]),
                                 (.003,.045),(.03,.45),1.)
        arm = robot.write_joint_armature_to_sim_index.call_args.kwargs["armature"]
        kw = robot.write_joint_friction_coefficient_to_sim_index.call_args.kwargs
        fr = kw["joint_friction_coeff"]
        torch.testing.assert_close(fr, kw["joint_dynamic_friction_coeff"])
        self.assertTrue(((arm >= .003) & (arm <= .0114)).all())
        self.assertTrue(((fr >= .03) & (fr <= .114)).all())
        torch.testing.assert_close(arm[:,0],arm[:,1])

    def test_static_start_and_standing_reference(self):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.locomotion.walk_rsi import WalkRSI
        import json
        import numpy as np
        e, s = self.env, self.s
        e.cfg = config.X2V140MultiMotionGetUpEnvCfg()
        e.num_envs, e.device = 8, "cpu"
        e.cfg.walk_rsi_cfg["static_start_probability"] = 1.
        robot = e.scene["robot"]
        manifest = config.AMP_MOTION_MANIFEST
        entry, = [m for m in json.loads(manifest.read_text())["motions"]
                  if m["mode"] == "locomotion" and m["reference_group"] == "original"]
        with np.load(manifest.parent / entry["file"]) as clip:
            robot.joint_names = clip["joint_names"].tolist()[::-1]
            target = torch.tensor(clip["joint_pos"][0, ::-1].copy())
        course = WalkRSI(e)
        q = torch.ones(8, len(target))
        dq, vel, pose = q.clone(), torch.ones(8, 6), torch.ones(8, 7)
        ids = torch.arange(8)
        mask = ids < 4
        course.draw(e, ids, mask, pose, vel, q, dq)
        torch.testing.assert_close(q[mask], target.expand(4, -1))
        self.assertFalse(dq[mask].any() or vel[mask].any())
        self.assertTrue((q[~mask] == 1).all())
        self.assertTrue(torch.equal(course.static_start, mask))
        e._getup_birth_types[mask] = 6
        s.reset(ids, .64, torch.zeros(8, dtype=torch.bool))
        course.start(e, ids, s)
        self.assertEqual(s.walk_steps[0].item(), -25)
        for i in range(25):
            self.assertFalse(walk.command_gain(s, e.cfg.goal_mode_cfg, .02).any())
            s.walk_steps += 1
        self.assertTrue((walk.command_gain(s, e.cfg.goal_mode_cfg, .02)[mask] > 0).all())

        asset = NS(name="robot", joint_ids=[robot.joint_names.index(j) for j in config.POLICY_JOINT_NAMES])
        robot.data.joint_pos = NS(torch=target.repeat(8, 1))
        s.reward_mode.fill_(gm.LOCOMOTION)
        s.reward_mode[1] = gm.RECOVERY
        s.reward_mode[2] = gm.BALANCE_RECOVERY
        s.reward_command.zero_()
        s.reward_command[3, 0] = .40
        robot.data.joint_pos.torch[:4, asset.joint_ids[0]] += .5
        robot.data.joint_pos.torch[:, robot.joint_names.index("head_yaw_joint")] += .5
        torch.testing.assert_close(walk.standing_joint_deviation(e, asset),
                                   torch.tensor([.25] + [0.] * 7))

    def test_recovery_height_mix(self):
        e = self.env
        term = config.X2V140MultiMotionGetUpEnvCfg().rewards.recovery_tracking
        self.s.reward_mode.fill_(gm.RECOVERY)
        self.s.reward_mode[-2:] = torch.tensor([gm.LOCOMOTION, gm.BALANCE_RECOVERY])
        h = torch.tensor([.1, .3, .44, .54, .64, .74, .64, .64])
        e.scene["robot"].data.root_pos_w.torch[:, 2] = h
        pose = walk.goal_pose_score(e)
        torch.testing.assert_close(term.func(e)[:6], pose[:6])
        self.assertEqual(term.params["height_fraction"], 0.0)
        score = term.func(e, **term.params)
        expected = pose.clone()
        expected[-2:] = 0.
        torch.testing.assert_close(score, expected)
        torch.testing.assert_close(self.s.recovery_reward, expected)

        # 显式开启独立高度项时仍支持旧配置。
        score = term.func(e, height_fraction=.4, height_decay=3.)
        expected = .6 * pose + .4 * torch.exp(-3 * (h - .64).abs())
        expected[-2:] = 0.
        torch.testing.assert_close(score, expected)
        torch.testing.assert_close(self.s.recovery_reward, expected)
        self.assertEqual(score[4], 1.)
        self.assertLess(score[5], score[4])

    def test_split_pose_score(self):
        e = self.env
        self.s.reward_mode.fill_(gm.LOCOMOTION)
        d = e.scene['robot'].data
        d.root_pos_w.torch[:, 2] = .66
        d.projected_gravity_b.torch[1] = torch.tensor([1., 0., 0.])
        default = walk.goal_pose_score(e)
        torch.testing.assert_close(default[0], torch.tensor(1 / (1 + .5*(.02/.20)**2)))
        pose = walk.goal_pose_score(e, pose_cfg=e.cfg.goal_tracking_cfg["locomotion"])
        torch.testing.assert_close(pose[0], torch.tensor(1.))
        self.assertGreater(pose[1], default[1])
        static_pose = walk.goal_pose_score(e, pose_cfg=e.cfg.goal_tracking_cfg["standing"])
        r = walk.standing_tracking_reward(e)
        torch.testing.assert_close(static_pose, default)
        torch.testing.assert_close(r, .25 * static_pose)  # 无双脚支撑
        self.s.reward_command[:, 0] = .6
        r = walk.walk_tracking_reward(e)
        torch.testing.assert_close(r[0] - r[1], .15 * (pose[0] - pose[1]))
        torch.testing.assert_close(walk.goal_pose_score(e), default)

    def test_rolling_foot(self):
        q = torch.tensor([[0.,0.,0.,1.]])
        vel = torch.tensor([[.148,0.,0.,0.,2.,0.]])
        torch.testing.assert_close(walk.sole_slip_speed(q, vel), torch.zeros(1))

    def test_eligibility_and_one_draw(self):
        s, e = self.s, self.env
        s.succeeded[1] = False
        s.succeeded[2] = False
        e._getup_assist.episode_force[3] = 20
        e._getup_assist.episode_stage[4] = 0
        s.walk_draw[5] = .61
        e.episode_length_buf[6] = 800
        e._getup_progress_snapshot['hold_seconds'][7] = 2.
        self.step()
        self.assertEqual(s.walk_started.nonzero().flatten().tolist(), [0])
        self.assertTrue(0 < walk.velocity_command_observation(e)[:, 0].sum() < 0.01)
        self.assertEqual(s.reward_command.sum(), 0)
        s.walk_draw[5] = 0.
        self.step()
        self.assertFalse(s.walk_started[5])
        walk.standing_tracking_reward(e)
        self.assertGreater(s.standing_reward[0], 0)
        self.assertEqual(gm.goal_observation(e).shape, (8, 9))

    def test_late_assignment_reserves_cruise(self):
        # 即使配置值调低，仍需 5 秒站立、1.1 秒启停和 1 秒巡航。
        self.cfg["walk_min_remaining_s"] = 6.0
        self.env.episode_length_buf[:3] = torch.tensor([699, 645, 644])
        self.step()
        self.assertEqual(self.s.walk_decided[:3].tolist(), [False, False, True])
        self.assertEqual(self.s.walk_end[2].item(), 105)

    def test_stride_exit_and_terminal_snapshot(self):
        self.step()
        for _ in range(int(self.s.walk_end[0])-1):
            self.step()
        self.assertTrue((self.s.mode == gm.LOCOMOTION).all())
        for _ in range(10):
            self.step()
        self.assertTrue((self.s.mode == gm.STANDING).all())
        self.assertEqual(walk.velocity_command_observation(self.env).sum(), 0)
        walk.standing_tracking_reward(self.env)
        self.s.reset([0], .1, torch.tensor([False]))
        self.assertEqual(self.s.reward_mode[0], gm.LOCOMOTION)
        self.assertEqual(self.s.next_mode[0], gm.STANDING)
        self.assertGreater(self.s.standing_reward[0], 0)
        self.assertFalse(self.s.walk_started[0])
        self.assertEqual(self.s.mode[0], gm.RECOVERY)

    def test_disturbance_and_severe_priority(self):
        self.step()
        for _ in range(10):
            self.step(speed=2., spin=4.)
        self.assertTrue((self.s.mode == gm.LOCOMOTION).all())
        self.step(height=.55)
        self.assertEqual(self.s.mode[0], gm.LOCOMOTION)
        self.step(height=.55)
        self.assertEqual(self.s.mode[0], gm.LOCOMOTION)
        self.step(height=.53)
        self.assertEqual(self.s.mode[0], gm.LOCOMOTION)
        self.step(height=.53)
        self.assertEqual(self.s.mode[0], gm.BALANCE_RECOVERY)
        for _ in range(30):
            self.step(height=.57, speed=.5)
        self.assertEqual(self.s.mode[0], gm.BALANCE_RECOVERY)
        self.s.mode[1] = gm.LOCOMOTION
        self.step(height=.4)
        self.assertEqual(self.s.mode[1], gm.LOCOMOTION)
        self.step(height=.4)
        self.assertTrue((self.s.mode == gm.BALANCE_RECOVERY).all())
        self.fall()
        self.assertTrue((self.s.mode == gm.RECOVERY).all())

    def test_tilt_thresholds(self):
        import math
        self.s.walk_draw[4:] = .9
        self.step()
        h = torch.full((8,), .64)
        up = torch.ones_like(h)
        speed = torch.zeros_like(h)
        feet = torch.ones_like(self.s.succeeded)

        def tilt(degrees):
            torso = torch.full_like(h, math.cos(math.radians(degrees)))
            self.s.update(h, up, torso, feet, speed, speed, .02, self.cfg, torso_height=h)

        tilt(43)
        tilt(43)
        self.assertEqual(self.s.mode.tolist(), [gm.LOCOMOTION]*8)
        tilt(46)
        self.assertEqual(self.s.mode.tolist(), [gm.LOCOMOTION]*8)
        tilt(46)
        self.assertEqual(self.s.mode.tolist(), [gm.BALANCE_RECOVERY]*8)
        self.fall()
        self.assertEqual(self.s.mode.tolist(), [gm.RECOVERY]*8)

    def test_balance_return_pose_only(self):
        import math
        s = self.s
        s.mode.fill_(gm.BALANCE_RECOVERY)
        h = torch.full_like(s.enter_s, .58)
        feet = torch.zeros_like(s.succeeded)
        up = torch.ones_like(h)

        def tick(deg):
            torso = up * math.cos(math.radians(deg))
            s.update(h, up, torso, feet, up, 2*up, .02, self.cfg, torso_height=h)

        for _ in range(9):
            tick(24)
        tick(26)
        for _ in range(9):
            tick(24)
        self.assertTrue((s.mode == gm.BALANCE_RECOVERY).all())
        tick(24)
        self.assertTrue((s.mode == gm.LOCOMOTION).all())

        # 未启用姿态返回的旧任务不能跳过支撑和速度判据。
        self.cfg.pop("balance_return_pose_only")
        self.cfg.update(balance_return_speed=.2, balance_return_spin=.4)
        s.mode.fill_(gm.BALANCE_RECOVERY)
        for _ in range(12):
            tick(24)
        self.assertTrue((s.mode == gm.BALANCE_RECOVERY).all())

    def test_mirror_and_normalization(self):
        obs = TensorDict({'policy': torch.randn(4, 465), 'velocity_command': torch.zeros(4, 3)}, [4])
        model = GoalMLPModel(obs, {'actor': list(obs.keys())}, 'actor', 29, obs_normalization=True)
        model.update_normalization(obs)
        obs['velocity_command'][:] = torch.tensor([1., .2, .1])
        raw = torch.cat([obs['policy'], obs['velocity_command']], -1)
        torch.testing.assert_close(model.obs_normalizer(raw)[:, -3:], obs['velocity_command'])
        aug, _ = mirror.mirror_actor(None, obs)
        torch.testing.assert_close(aug['velocity_command'][4], torch.tensor([1., -.2, -.1]))
        torch.testing.assert_close(mirror.mirror_policy_observation(aug['policy'][4:]), obs['policy'])
        act = model(aug)
        _, target = mirror.mirror_actor(None, actions=act[:4])
        (act[4:] - target[4:].detach()).square().mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()))

    def test_radius_and_recovery_clock(self):
        self.step()
        self.env.scene["robot"].data.root_pos_w.torch[0, 0] = 2.51
        self.step()
        self.assertEqual(self.s.mode[0], gm.LOCOMOTION)
        self.assertEqual(self.s.mode[1], gm.LOCOMOTION)
        self.s.recovery_age.fill_(15.)
        self.s.idle_s.fill_(10.)
        self.assertFalse(gm.no_height_progress_in_recovery(self.env).any())
        self.step(height=.35)
        self.step(height=.35)
        self.assertEqual(self.s.recovery_age[1].item(), 0.)
        self.assertEqual(self.s.mode[1], gm.BALANCE_RECOVERY)

    def test_balance_low_handoff(self):
        s = self.s
        for _ in range(2):
            self.step(height=.39, chest=.40)
        self.assertEqual(s.mode[0], gm.BALANCE_RECOVERY)
        self.assertEqual(s.balance_low_s[0], 0.)
        for h, chest in ((.45, .39), (.39, .45)):
            self.step(height=.39, chest=.40)
            self.step(height=h, chest=chest)
            self.assertEqual(s.balance_low_s[0], 0.)
        for _ in range(24):
            self.step(height=.39, chest=.40, speed=1.)
        self.assertEqual(s.mode[0], gm.BALANCE_RECOVERY)
        self.assertAlmostEqual(s.balance_low_s[0].item(), .48, places=5)
        s.reset(torch.tensor([1]), torch.tensor([.39]), torch.tensor([False]))
        self.assertEqual(s.balance_low_s[1], 0.)
        self.assertEqual(s.recovery_age[0].item(), 0.)
        self.step(height=.39, chest=.40, speed=1.)
        self.assertEqual(s.mode[0], gm.RECOVERY)
        self.assertEqual(s.reward_mode[0], gm.BALANCE_RECOVERY)
        self.assertEqual(s.balance_low_s[0], 0.)
        self.assertEqual(s.recovery_age[0].item(), 0.)
        self.assertEqual(s.idle_s[0].item(), 0.)
        self.assertEqual(s.balance_exit[0], gm.LOW_HANDOFF)
        self.assertAlmostEqual(s.best_height[0].item(), .39)

    def test_reentry_needs_all_conditions_and_continuity(self):
        s = self.s
        s.succeeded[0] = False
        self.step(height=.25, torso_up=0., chest=.22)
        self.assertEqual(s.mode[:2].tolist(), [gm.RECOVERY, gm.LOCOMOTION])
        self.step(height=.25, torso_up=0., chest=.22)
        self.assertEqual(s.mode[1], gm.BALANCE_RECOVERY)
        for h, up, chest in ((.30, 0., .2), (.2, 0., .30), (.2, -.41, .2), (.2, .41, .2)):
            self.step(height=h, torso_up=up, chest=chest)
            self.assertEqual(s.fallen_s[1], 0.)
            for _ in range(2):
                self.step(height=.22, torso_up=-.39, chest=.29)
                self.assertEqual(s.mode[1], gm.BALANCE_RECOVERY)
        self.step(height=.22, torso_up=.39, chest=.29)
        self.assertEqual(s.reward_mode[1], gm.BALANCE_RECOVERY)
        self.assertEqual(s.next_mode[1], gm.RECOVERY)
        self.assertFalse(s.succeeded[1])
        self.assertTrue(s.ever_succeeded[1])
        self.step()
        self.assertEqual(s.reward_mode[1], gm.RECOVERY)
        s.reset(torch.tensor([1]), .2, torch.tensor([False]))
        self.assertFalse(s.ever_succeeded[1])
        self.assertTrue(s.ever_succeeded[2])

    def test_recovery_clock_pauses_in_locomotion_and_resumes_on_fallback(self):
        s = self.s
        s.reset(torch.arange(8), .62, torch.zeros(8, dtype=torch.bool))
        s.recovery_age.fill_(7.8)
        s.idle_s.fill_(5.8)
        for _ in range(10):
            self.step(height=.62, speed=.30)
            self.assertFalse(gm.no_height_progress_in_recovery(self.env).any())
        self.assertTrue((s.mode == gm.LOCOMOTION).all())
        age = s.recovery_age.clone()
        self.step(height=.52)
        self.assertTrue((s.mode == gm.LOCOMOTION).all())
        self.assertFalse(gm.no_height_progress_in_recovery(self.env).any())
        self.step(height=.49)
        self.assertTrue((s.mode == gm.RECOVERY).all())
        self.assertTrue(gm.no_height_progress_in_recovery(self.env).all())
        torch.testing.assert_close(s.recovery_age, age)

    def test_unsettled_locomotion_continues_past_eight_seconds(self):
        cfg = config.X2V140MultiMotionGetUpEnvCfg()
        self.assertIsNone(getattr(cfg.terminations, "standing_timeout", None))
        self.assertEqual(cfg.episode_length_s, 24.)
        s = self.s
        s.succeeded.zero_()
        self.env._getup_progress_snapshot["hold_seconds"].zero_()
        for _ in range(450):
            self.step(height=.62, speed=.30)
        self.assertTrue((s.mode == gm.LOCOMOTION).all())
        self.assertFalse(s.succeeded.any())
        self.assertFalse(gm.no_height_progress_in_recovery(self.env).any())
        self.assertFalse(s.recovery_age.any())
        self.assertFalse(s.idle_s.any())

    def test_no_confirmation_exemption_in_recovery(self):
        s = self.s
        s.reset(torch.arange(8), .62, torch.zeros(8, dtype=torch.bool))
        s.recovery_age.fill_(7.98)
        s.idle_s.fill_(5.98)
        self.step(height=.62)
        self.assertTrue((s.enter_s > 0).all())
        self.assertTrue(gm.no_height_progress_in_recovery(self.env).all())

    def test_repeated_fall_pauses_without_new_budget(self):
        s = self.s
        self.fall()
        self.assertTrue(s.ever_succeeded.all())
        self.assertFalse(s.succeeded.any())
        for _ in range(10):
            self.step(height=.60)
        self.assertTrue((s.mode == gm.LOCOMOTION).all())
        self.step(height=.51)
        age, idle, best = [x.clone() for x in (s.recovery_age, s.idle_s, s.best_height)]
        self.step(height=.51)
        self.assertTrue((s.mode == gm.BALANCE_RECOVERY).all())
        for _ in range(25):
            self.step(height=.31, chest=.59)
        self.assertTrue((s.mode == gm.RECOVERY).all())
        self.assertTrue((s.balance_exit == gm.PELVIS_HANDOFF).all())
        torch.testing.assert_close(s.best_height, best)
        torch.testing.assert_close(s.recovery_age, age)
        torch.testing.assert_close(s.idle_s, idle)

    def test_balance_timeout_vs_return_and_fall(self):
        s = self.s
        s.mode.fill_(gm.BALANCE_RECOVERY)
        for _ in range(149):
            self.step(height=.46)
        self.assertTrue((s.mode == gm.BALANCE_RECOVERY).all())
        s.enter_s[1] = .18
        s.balance_low_s[2:4] = .48
        s.fallen_s[3] = .04
        h = torch.tensor([.46, .6, .31, .2, .46, .46, .46, .46])
        up = torch.ones(8)
        up[3] = 0.
        s.update(h, up, up, s.succeeded.clone(), h*0, h*0, .02, self.cfg, torso_height=h)
        self.assertEqual(s.mode[:4].tolist(), [0, 1, 0, 0])
        self.assertEqual(s.balance_exit[:4].tolist(), [gm.BALANCE_TIMEOUT, 0, gm.LOW_HANDOFF, gm.FULL_FALL])
        self.assertFalse(s.balance_steps.any())
        s.reset(torch.arange(8), h, torch.zeros(8, dtype=torch.bool))
        self.assertEqual(s.balance_exit[0], gm.BALANCE_TIMEOUT)
        self.step()
        self.assertFalse(s.balance_exit.any())

    def test_inverted_hip_lifts_cannot_repeatedly_reset_stagnation(self):
        # model_800 头撑地抬髋：第一次真实增高仍记进展，此后反复越线不能刷新纪录。
        s = self.s
        self.env._getup_progress_snapshot["hold_seconds"].zero_()
        s.reset(torch.arange(8), .40, torch.zeros(8, dtype=torch.bool))
        s.recovery_age.fill_(8.)
        self.step(height=.565, torso_up=-.78)
        torch.testing.assert_close(s.best_height, torch.full_like(s.best_height, .565))
        s.idle_s.fill_(5.92)
        for height in (.555, .565, .555, .565):
            self.step(height=height, torso_up=-.78)
        self.assertTrue(gm.no_height_progress_in_recovery(self.env).all())

    def test_legacy_goal_observation(self):
        self.cfg.pop("walk_probability")
        self.assertEqual(gm.goal_observation(self.env).shape, (8, 6))

    def test_legacy_walk_checkpoint_weights(self):
        from x2_style_mimic.algorithms.amp.ppo_goal_window import _checkpoint_settings
        cfg = X2V140MultiMotionAMPRunnerCfg().algorithm.amp_cfg
        old = dict(cfg, task_reward_weights=cfg["task_reward_weights"][:3], walk_task_weight=cfg["task_reward_weights"][3])
        self.assertEqual(_checkpoint_settings(old), cfg)
        self.assertNotEqual(_checkpoint_settings(dict(old, walk_task_weight=17.)), cfg)
        self.assertEqual(cfg["style_reward_mode_scales"], (1.2, 1.625, 1.2, 1.25))
        legacy = _checkpoint_settings(dict(cfg, style_reward_mode_scales=(1.2, 1.25, 1.2)))
        self.assertEqual(legacy["style_reward_mode_scales"], (1.2, 1.25, 1.2, 1.25))

    def test_pools(self):
        cfg = X2V140MultiMotionAMPRunnerCfg().algorithm.amp_cfg
        pool = PhaseReference(cfg, 'cpu')
        self.assertEqual(len(pool.pools), 4)
        self.assertEqual(len(pool.pools[1]), 8)
        for (index, _), weight in zip(pool.pools[1], pool.weights[1], strict=True):
            name = pool.dataset.paths[index].name
            expected_weight = .4 / 7 if "pushAndStumble" in name else .6
            self.assertAlmostEqual(weight.item(), expected_weight, places=6)
        # 部署版的两对动作只进 Recovery，保留新版 139_17 的全部窗口。
        expected = {
            "90ea21b53b_x2_getup_139_16_umr_v1_50hz.npz": (347, .06),
            "8de5b449c6_x2_getup_139_16_umr_v1_50hz_mirror.npz": (347, .06),
            "28cd62e4f0_x2_getup_139_17_umr_v1_50hz.npz": (513, .03),
            "982af5ecb1_x2_getup_139_17_umr_v1_50hz_mirror.npz": (513, .03),
            "x2_getup_CMU139_17_umr_10s_50hz.npz": (497, .07),
            "x2_getup_CMU139_17_umr_10s_50hz_mirror.npz": (497, .07),
        }
        others = {i for group in pool.pools[1:] for i, _ in group}
        actual = {}
        for (i, starts), weight in zip(pool.pools[0], pool.weights[0]):
            name = pool.dataset.paths[i].name
            if name in expected:
                self.assertNotIn(i, others)
                count, prob = expected[name]
                torch.testing.assert_close(starts, torch.arange(count))
                self.assertAlmostEqual(float(weight), prob, places=6)
                actual[name] = i
        self.assertEqual(set(actual), set(expected))
        self.assertEqual(pool.sample(1, 4).shape, (4, 5, 175))
        self.assertEqual(list(map(len, pool.pools)), [20, 8, 11, 3])
        added = {i for i, path in enumerate(pool.dataset.paths) if "wide_support" in str(path)}
        self.assertEqual(len(added), 4)
        self.assertTrue(added.issubset({i for i, _ in pool.pools[0]}))
        self.assertTrue(added.isdisjoint({i for group in pool.pools[1:] for i, _ in group}))
        expected_recovery = torch.tensor(
            [.035, .055, .09] * 2 + [.05] * 4 + [.03] * 4 + [.07] * 2 + [.06, .06, .03, .03]
        )
        torch.testing.assert_close(pool.weights[0], expected_recovery)
        added_mass = sum(float(w) for (i, _), w in zip(pool.pools[0], pool.weights[0]) if i in added)
        self.assertAlmostEqual(added_mass, .20, places=6)
        torch.testing.assert_close(pool.weights[3], torch.tensor([.3, .4, .3]))
        # 按初始根朝向下的胸部水平位移，以主轴划分四个摔倒方向。
        import json
        from pathlib import Path

        entries = json.loads(Path(cfg["manifest_file"]).read_text())["motions"]
        groups = {"forward": [], "backward": [], "left": [], "right": []}
        for (index, _), weight in zip(pool.pools[2], pool.weights[2], strict=True):
            groups[entries[index]["fall_direction"]].append(float(weight))
        # 正式清单中各方向的总概率，组内均分。
        expected_mass = {"forward": .3522727273, "backward": .1704545455,
                         "left": .1704545455, "right": .3068181818}
        for direction, weights in groups.items():
            self.assertAlmostEqual(sum(weights), expected_mass[direction], places=6)
            self.assertAlmostEqual(min(weights), max(weights), places=6)
        recovery = {i for i, _ in pool.pools[0]}
        for index, starts in pool.pools[2]:
            self.assertNotIn(index, recovery)
            self.assertIn("x2_fall_only_", str(pool.dataset.paths[index]))
            self.assertEqual(int(starts[-1]) + pool.steps, len(pool.dataset.amp_states[index]))
        self.assertTrue(torch.isfinite(pool.sample(2, 32)).all())
        excluded = {"clip01_push": (0, 53), "clip02_push": (40, 71), "clip34_push": (164, 175)}
        seen = set()
        for mode, clips in enumerate(pool.pools):
            for clip, starts in clips:
                report = pool.report[clip]
                self.assertEqual(pool.MODE_IDS[report["mode"]], mode)
                for name, (lo, hi) in excluded.items():
                    if name in report["file"]:
                        seen.add(name)
                        self.assertFalse(((starts <= hi) & (starts + 4 >= lo)).any())
        self.assertEqual(seen, set(excluded))
        # 零权重片段整条排除，启用片段仍只排除原来的 106 个窗口。
        disabled = {i for i, entry in enumerate(entries) if entry.get("weight", 1.0) == 0}
        self.assertTrue(recovery.isdisjoint(disabled))
        for i in disabled:
            self.assertEqual(pool.report[i]["excluded_windows"], len(pool.dataset.amp_states[i]) - pool.steps + 1)
        self.assertEqual(sum(r["excluded_windows"] for i, r in enumerate(pool.report) if i not in disabled), 106)

    def test_tracking_error_and_resume(self):
        s, e = self.s, self.env
        self.step()
        s.walk_steps.fill_(50)
        e.scene["robot"].data.root_lin_vel_b.torch[:, 0] = 1.
        torch.testing.assert_close(walk.velocity_command_observation(e)[:, 0], torch.ones(8))
        self.step(height=.3)
        self.assertEqual(s.reward_command[0, 0], 1.)
        self.fall()
        self.assertFalse(s.walk_active.any())
        self.assertTrue(s.walk_started.all())
        for _ in range(75):
            self.step()
        self.assertTrue((s.mode == gm.LOCOMOTION).all())
        self.assertFalse(s.walk_active.any())
        s.succeeded.fill_(True)
        self.step()
        self.assertTrue(s.walk_resumed.all())
        self.assertLess(walk.velocity_command_observation(e)[0, 0], .01)

    def test_independent_assignment(self):
        self.env._push_curriculum = NS(active=True, cfg={"push_probability": .5})
        self.s.walk_draw[4:] = .9
        self.s.push_draw[::2] = .1
        self.step()
        self.assertEqual(self.s.walk_started.nonzero().flatten().tolist(), [0,1,2,3])
        self.assertEqual(self.s.natural_push.nonzero().flatten().tolist(), [0,2,4,6])

    def test_heads(self):
        from x2_style_mimic.algorithms.amp.conditional_discrimination import GoalAMPDiscriminator
        disc = GoalAMPDiscriminator(reference_states=torch.randn(16,175), num_steps=5, multi_head=True)
        x = torch.randn(8,5,175)
        modes = torch.ones(8, dtype=torch.long)
        disc(x,modes).sum().backward()
        grads = disc.network[-1].weight.grad.norm(dim=1)
        self.assertEqual(grads.nonzero().flatten().tolist(), [1])
        scores = disc.update(x, x.flip(0), torch.arange(8)%3)
        self.assertTrue(torch.isfinite(torch.tensor(scores["loss"])))

    def test_budget_and_torque(self):
        from x2_style_mimic.algorithms.amp.ppo_goal_window import mode_budget
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.rewards import torque_window_cost
        fresh = [20000, 77000, 20, 1000]
        counts = mode_budget([2898,145,668,350], fresh, fresh, 20480, .2, 2.)
        self.assertEqual(sum(counts),20480)
        self.assertEqual(counts[2],40)
        history = torch.zeros(10,8,3)
        history[0,0,0] = 1.9
        self.assertAlmostEqual(torque_window_cost(history,.9)[0].item(), .37, places=5)

    def test_protection_cost_by_action_mode(self):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup import getup
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.rewards import joint_torque_limit_penalty
        e, s = self.env, self.s
        e.cfg = config.X2V140MultiMotionGetUpEnvCfg()
        e.device = "cpu"
        e.scene["robot"].data.body_mass = NS(torch=torch.full((8, 1), 10.))
        s.reward_mode[:] = torch.tensor([2, 1, 0, 2, 2, 0, 1, 0])
        s.next_mode.zero_()
        for part in ("head_yaw", "head_pitch", "torso", "pelvis",
                     "left_knee", "right_knee", "left_hand", "right_hand"):
            history = torch.zeros(8, 21, 1, 1, 3)
            if part in ("head_yaw", "head_pitch", "left_hand"):
                history[:, 9, 0, 0, 2] = 98.1
            e.scene.sensors[part + "_ground_contact"] = NS(data=NS(force_matrix_w_history=NS(torch=history)))
        cost = getup.balance_impact_penalty(e, **e.cfg.rewards.balance_impact.params)
        torch.testing.assert_close(cost, .5 * (s.reward_mode == 2).float())
        weighted = cost * e.cfg.rewards.balance_impact.weight * e.step_dt
        torch.testing.assert_close(weighted, -.015 * (s.reward_mode == 2).float())
        head = NS(name="head_yaw_ground_contact")
        self.assertTrue((getup.ground_contact_force(e, head) == 0.).all())
        e.scene.sensors[head.name].data.force_matrix_w_history.torch[:, 20, 0, 0, 2] = 35.
        self.assertTrue((getup.ground_contact_force(e, head) == 35.).all())
        action = NS(torque_history=torch.full((10, 8, 1), 1.9), torque_samples=10,
                    cfg=NS(joint_names=["waist"]))
        e.action_manager = NS(get_term=lambda key: action)
        asset = NS(name="robot", joint_ids=[0], joint_names=["waist"])
        result = joint_torque_limit_penalty(e, asset, .9, 2.)
        torch.testing.assert_close(result, 1. + (s.reward_mode == 2).float())

    def _protection_fixture(self):
        from scripts.common.protection_metrics import ProtectionMetrics
        e, s = self.env, self.s
        e.cfg = config.X2V140MultiMotionGetUpEnvCfg()
        e.device, e.num_envs = "cpu", 8
        e.termination_manager = NS(get_term=lambda key: torch.zeros(8, dtype=torch.bool))
        term = NS(torque_history=torch.zeros(10, 8, 1), torque_groups={"wrist": [0]})
        e.action_manager = NS(get_term=lambda key: term)
        e._impact_peaks = torch.zeros(8, 6)
        e._impact_cost = torch.zeros(8)
        metrics = ProtectionMetrics(e)
        return e, s, metrics

    def test_recovery_statistics_and_return_window(self):
        e, s, metrics = self._protection_fixture()
        done = torch.zeros_like(s.succeeded)
        hold = torch.zeros(8)
        def record():
            metrics.record(e, s, done, {"hold_seconds": hold}, None)

        s.reward_mode.fill_(2)
        s.next_mode[:4] = 1
        s.next_mode[4:] = 0
        s.balance_exit[4:] = torch.arange(1, 5)
        s.return_walk[0] = True
        s.return_upright.fill_(True)
        e._walk_sample = torch.zeros(8, 8)
        s.reward_command[0, 0] = .6
        e._specialists = NS(active=torch.arange(8) >= 7)
        record()
        r = metrics.flush()
        self.assertEqual(r["Recovery/regetup_count"], 3)
        for k in ("full_fall", "low_handoff", "pelvis_handoff", "timeout"):
            self.assertEqual(r[f"Balance/{k}_rate"], .125)
        s.reward_mode[:4] = 1
        s.reward_mode[4:] = 0
        s.next_mode[4:] = 1
        s.next_mode[1] = 2
        done[2] = True
        hold[3] = .02
        record()
        r = metrics.flush()
        self.assertEqual(r["Balance/censored_returns"], 1)
        self.assertEqual(r["Balance/relapse_rate"], 1.)
        done.zero_()
        s.reward_mode.fill_(1)
        s.next_mode.fill_(1)
        s.next_mode[4] = 2
        record()
        s.reward_mode[4] = 2
        s.next_mode[4] = 0
        record()
        self.assertEqual(metrics.flush()["Recovery/regetup_count"], 0)
        s.reward_mode.fill_(1)
        s.next_mode.fill_(1)
        hold[4:6] = 3.
        done[6] = True
        record()
        done.zero_()
        for _ in range(46):
            record()
        r = metrics.flush()
        self.assertEqual(r["Balance/evaluated_returns"], 2)
        self.assertEqual(r["Balance/stable_return_rate"], 1.)
        self.assertAlmostEqual(r["Recovery/regetup_success_rate"], 2/3)
        self.assertAlmostEqual(r["Recovery/entry_to_success_rate"], 2/3)

    def test_protection_stats_span_rollouts(self):
        e, s, metrics = self._protection_fixture()
        done = torch.zeros_like(s.succeeded)
        strong = torch.ones_like(done)
        snapshot = {"hold_seconds": torch.zeros(8)}
        s.reward_mode.fill_(2)
        s.next_mode.fill_(2)
        e._impact_peaks[:4, 5] = 11.
        metrics.record(e, s, done, snapshot, strong)
        self.assertNotIn("Balance/hand_support_rate", metrics.flush())
        e._impact_peaks.zero_()
        s.next_mode[:2] = 1
        s.next_mode[2:] = 0
        metrics.record(e, s, done, snapshot, strong)
        values = metrics.flush()
        self.assertEqual(values["Balance/hand_support_recovery_rate"], .5)
        self.assertEqual(values["Recovery/secondary_count"], 6)
        metrics.reset([7])
        s.reward_mode.fill_(1)
        s.next_mode.fill_(1)
        snapshot["hold_seconds"][2:6] = 3.
        done[6] = True
        metrics.record(e, s, done, snapshot, strong)
        values = metrics.flush()
        self.assertEqual(values["Recovery/secondary_completed"], 5)
        self.assertEqual(values["Push/strong_secondary_success_rate"], .8)
        self.assertFalse(metrics.pending.any())

    def test_reference_gates(self):
        import numpy as np
        import json
        path = config.AMP_MOTION_MANIFEST
        for item in json.loads(path.read_text())["motions"]:
            if item["mode"] == "recovery":
                continue
            with np.load(path.parent/item["file"]) as d:
                idx = d["body_names"].tolist().index("torso_link")
                ground = json.loads(d["metadata_json"].item())["ground_z"]
                h = d["root_pos_w"][:, 2] - ground
                chest = d["body_pos_w"][:, idx, 2] - ground
                root_up = -d["projected_gravity_b"][:, 2]
                torso_up = 1 - 2*(d["body_quat_xyzw"][:, idx, :2]**2).sum(-1)
                speed = np.linalg.norm(d["root_lin_vel_w"], axis=-1)
                spin = np.linalg.norm(d["root_ang_vel_w"], axis=-1)
                valid = np.ones(len(h), dtype=bool)
                for lo, hi in item.get("exclude_frames_inclusive", []):
                    valid[lo:hi+1] = False
                entered = False
                for i in np.flatnonzero(valid):
                    if i == 0 or not valid[i-1]:
                        # 排除段两侧的帧不连续，不能跨段累计消抖时间。
                        self.setUp()
                        self.s.walk_active[:4] = True
                    height, ru, tu, v, w, z = [
                        torch.full_like(self.s.enter_s, float(x[i]))
                        for x in (h, root_up, torso_up, speed, spin, chest)
                    ]
                    feet = torch.ones_like(self.s.succeeded)
                    self.s.update(height, ru, tu, feet, v, w, .02, self.cfg, torso_height=z)
                    if item["mode"] == "locomotion":
                        self.assertTrue((self.s.mode == gm.LOCOMOTION).all(), (item["file"], i))
                    elif (self.s.mode == gm.BALANCE_RECOVERY).all():
                        entered = True
                        break
                if item["mode"] == "balance_recovery":
                    self.assertTrue(entered, item["file"])

    def test_parallel_entry_and_success(self):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.getup_progress import GetUpProgress

        e, s = self.env, self.s
        e.device, e.num_envs = "cpu", 8
        e.episode_length_buf.zero_()
        s.mode.fill_(gm.RECOVERY)
        s.succeeded.zero_()
        d = e.scene["robot"].data
        d.root_pos_w.torch[:, 2] = .64
        d.root_link_vel_w = NS(torch=torch.zeros(8, 6))
        d.root_lin_vel_w = NS(torch=d.root_link_vel_w.torch[:, :3])
        d.root_ang_vel_w = NS(torch=d.root_link_vel_w.torch[:, 3:])
        for sensor in e.scene.sensors.values():
            sensor.data.force_matrix_w_history = NS(torch=torch.full((8, 2, 1, 1, 3), 10.))
        p = config.X2V140MultiMotionGetUpEnvCfg().terminations.progress
        p.params["torso_cfg"].body_ids = [0]
        progress = GetUpProgress(p, e)
        assist = e._getup_assist
        assist.observe_stability = lambda **kwargs: None
        assist.post_assist_succeeded = torch.zeros(8, dtype=torch.bool)
        assist.max_post_assist_hold = torch.zeros(8)
        assist.applied_force = torch.zeros(8)

        # 同一次 progress 调用中，0.7 rad/s 只能推进辅助课程。
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.getup_assist import GetUpAssist
        assist.env = e
        assist.curriculum_angular_limit = .8
        assist.curriculum_hold = .5
        assist.curriculum_steps = torch.zeros(8, dtype=torch.long)
        assist.curriculum_passed = torch.zeros(8, dtype=torch.bool)
        assist.observe_curriculum = GetUpAssist.observe_curriculum.__get__(assist)
        d.root_ang_vel_w.torch[3, 2] = .7

        for step in range(1, 212):
            e.episode_length_buf.add_(1)
            # 进入 Locomotion 后，第 60 步打断后两个环境的严格判定。
            d.root_lin_vel_w.torch[1:3, 0] = torch.tensor([.3, .6]) if step == 60 else 0.
            gm.update_goal_mode(e)
            progress(e, **p.params)
            self.assertEqual(assist.curriculum_passed[3].item(), step >= 25)
            self.assertEqual(progress._hold_steps[3].item(), 0)
            self.assertFalse(s.succeeded[3])
            self.assertEqual(s.mode[:3].tolist(), [int(step >= 10)] * 3)
            self.assertEqual(s.succeeded[:3].tolist(), [step >= 150, step >= 210, step >= 210])
            self.assertEqual(s.walk_decided[0].item(), step >= 151)
            if step == 150:
                self.assertEqual(s.recovery_age[0].item(), 0.)
                self.assertEqual(s.idle_s[0].item(), 0.)
                self.assertGreater(s.recovery_age[1].item(), 0.)
            if step == 10:
                self.assertEqual(progress._hold_steps[:3].tolist(), [10, 10, 10])
                self.assertEqual(s.reward_mode[0].item(), gm.RECOVERY)
        self.assertAlmostEqual(progress.first_success_time[0].item(), 3.)
        d.root_pos_w.torch[0, 2] = .40
        e.episode_length_buf.add_(1)
        gm.update_goal_mode(e)
        progress(e, **p.params)
        # 已成功，单步降到 0.4m 仅清空 hold，不直接退回起身。
        self.assertTrue(s.succeeded[0])
        self.assertEqual(s.mode[0], gm.LOCOMOTION)
        self.assertTrue(progress.succeeded[0])
        self.assertEqual(progress._hold_steps[0].item(), 0)
        self.assertEqual(s.enter_s[0].item(), 0.)

    def test_success_and_fall_latches(self):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.getup_progress import GetUpProgress
        e, s = self.env, self.s
        e.device, e.num_envs = "cpu", 8
        assist = e._getup_assist
        e._getup_assist = None
        d = e.scene["robot"].data
        d.root_pos_w.torch[:, 2] = .64
        d.root_lin_vel_w, d.root_ang_vel_w = d.root_lin_vel_b, d.root_ang_vel_b
        for sensor in e.scene.sensors.values():
            sensor.data.force_matrix_w_history = NS(torch=torch.full((8, 2, 1, 1, 3), 10.))
        p = config.X2V140MultiMotionGetUpEnvCfg().terminations.progress
        progress = GetUpProgress(p, e)
        s.succeeded.zero_()
        s.mode[0] = gm.RECOVERY
        p.params["torso_cfg"].body_ids = [0]
        for _ in range(150):
            e.episode_length_buf.add_(1)
            progress(e, **p.params)
        self.assertFalse(progress.succeeded[0])
        self.assertTrue(s.succeeded[1:].all())
        e._getup_assist = assist
        self.fall()
        e._getup_assist = None
        e.episode_length_buf.add_(1)
        progress(e, **p.params)
        self.assertFalse(s.succeeded.any())
        self.assertTrue(progress.succeeded[1:].all())

    def test_direct_push_does_not_unlock_natural_getup(self):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.push_curriculum import PushCurriculum

        e, s = self.env, self.s
        e.device, e.num_envs, e.cfg = "cpu", 8, config.X2V140MultiMotionGetUpEnvCfg()
        ids = torch.arange(8)
        s.reset(ids, .64, torch.ones(8, dtype=torch.bool))
        e._getup_birth_types[::2] = 5
        robot = e.scene["robot"]
        robot.data.root_link_vel_w = NS(torch=torch.zeros(8, 6))
        robot.data.root_quat_w = NS(torch=torch.tensor([[0., 0., 0., 1.]]).repeat(8, 1))
        pushed = []
        robot.write_root_link_velocity_to_sim_index = lambda root_velocity, env_ids: pushed.extend(env_ids.tolist())
        course = e._push_curriculum = PushCurriculum(e)
        course.standing_frames = torch.ones(1, 38)
        course.start_rsi(ids, s)
        self.assertFalse(s.succeeded.any() or s.ever_succeeded.any() or course.active)
        self.assertTrue(((course.rsi_delay[::2] >= 25) & (course.rsi_delay[::2] <= 75)).all())
        self.assertTrue(((course.rsi_magnitude[::2] >= .3) & (course.rsi_magnitude[::2] <= 1.2)).all())
        for _ in range(80):
            course.before_step()
        self.assertEqual(sorted(pushed), [0, 2, 4, 6])
        self.assertEqual(course.total_pushes, 0)
        self.assertEqual(course.rsi_count, 4)
        self.assertEqual(sorted(course.direction[::2].tolist()), list(range(4)))
        for _ in range(2):
            self.step(height=.53)
        self.assertEqual(s.mode.tolist(), [gm.BALANCE_RECOVERY, gm.LOCOMOTION] * 4)
        self.assertFalse(s.walk_decided[1::2].any() or s.natural_push.any())
        self.fall()
        self.assertFalse(s.push_rsi.any())
        course._observe_pushes(ids[::2], torch.zeros(4), s.mode[::2])
        self.assertEqual(len(course.rsi_results), 4)
        self.assertFalse(course.push_results or course.strong_results or course.new_push_results)
        # 下一回合交错重置，上一次的出生不能让普通起身跳过成功条件。
        e._getup_birth_types.zero_()
        s.reset(ids[::2], .64, torch.ones(4, dtype=torch.bool))
        course.reset(ids[::2])
        course.start_rsi(ids[::2], s)
        self.assertFalse(s.push_rsi.any() or s.push_sent.any() or s.walk_decided.any())

    def test_specialist_repush_only_after_success_and_cooldown(self):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.push_curriculum import PushCurriculum
        e, s = self.env, self.s
        e.device, e.num_envs, e.cfg = "cpu", 8, config.X2V140MultiMotionGetUpEnvCfg()
        e._specialists = NS(remaining=torch.full((8,), 600))
        e.episode_length_buf.fill_(1199)
        e._getup_birth_types.fill_(5)
        robot = e.scene["robot"]
        robot.data.root_link_vel_w = NS(torch=torch.zeros(8, 6))
        robot.data.root_quat_w = NS(torch=torch.tensor([[0., 0., 0., 1.]]).repeat(8, 1))
        robot.write_root_link_velocity_to_sim_index = lambda **kwargs: None
        course = e._push_curriculum = PushCurriculum(e)
        course.standing_frames = torch.ones(1, 38)
        ids = torch.arange(8)
        course.start_rsi(ids, s)
        course.rsi_delay.zero_()
        course.before_step()
        self.assertTrue(course.pending.all())
        course._finish_pushes(ids, ids < 6, ids >= 6)
        course.before_step()
        self.assertFalse(course.pending.any())
        e.episode_length_buf.add_(210)
        e._specialists.remaining[0] = 299
        s.mode[1] = gm.BALANCE_RECOVERY
        course.before_step()
        self.assertEqual(course.pending.nonzero().flatten().tolist(), [2, 3, 4, 5])
        self.assertEqual(course.rsi_count, 12)
        self.assertEqual(course.total_pushes, 0)

    def test_walk_fall_including_final_stand_ignores_global_clock(self):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup import specialist as sp
        e, s = self.env, self.s
        e.device, e.num_envs, e.cfg = "cpu", 8, config.X2V140MultiMotionGetUpEnvCfg()
        e.max_episode_length = 1200
        slots = e._specialists = sp.SpecialistSlots(e, [0, 0, 0, 0, 0, 0, 1, 0])
        e.episode_length_buf[:] = torch.tensor([0, 1000, 1199, 700] * 2)
        slots.remaining[:] = torch.tensor([400] * 4 + [40] * 4)
        s.succeeded.zero_()
        s.walk_rsi.fill_(True)
        s.walk_started.fill_(True)
        s.walk_decided.fill_(True)
        s.walk_active.fill_(True)
        for _ in range(3):
            slots.remaining.sub_(1)
            self.step(height=.2, torso_up=0., chest=.22)
        self.assertFalse(s.walk_rsi.any())
        self.assertTrue(s.walk_fell.all())
        self.assertTrue(sp.specialist_end(e).all())
        self.assertEqual(s.walk_end.tolist(), [347] * 4 + [0] * 4)

    def test_push_timeout_last_step_and_no_natural_reset(self):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup import specialist as sp
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.push_curriculum import PushCurriculum
        e, s = self.env, self.s
        e.device, e.num_envs, e.cfg = "cpu", 8, config.X2V140MultiMotionGetUpEnvCfg()
        e._specialists = NS(branch=torch.tensor([5]*5 + [0, 6, 5]),
                            active=torch.tensor([True]*5 + [False, True, True]),
                            remaining=torch.full((8,), 350))
        course = e._push_curriculum = PushCurriculum(e)
        course.pending.fill_(True)
        course.pending[7] = False
        course.rsi_pending[:5] = True
        for _ in range(299):
            course.push_age.add_(.02)
        course.push_age[3] -= .02
        course.stable_time[:3] = torch.tensor([.98, .96, .98])
        s.mode[4] = gm.BALANCE_RECOVERY
        hold = e._getup_progress_snapshot["hold_seconds"]
        hold[2] = 0.
        before = course.push_age.clone()
        done = sp.specialist_end(e)
        self.assertEqual(done.tolist(), [False, True, True, False, True, False, False, False])
        torch.testing.assert_close(course.push_age, before)
        ids = done.nonzero().flatten()
        course._observe_pushes(ids, hold[ids], s.mode[ids], terminal=True)
        course.after_step(done, e._getup_progress_snapshot, s.mode)
        self.assertEqual(len(course.rsi_results), 4)
        self.assertEqual(sum(row[0] for row in course.rsi_results), 1)
        self.assertTrue(course.rsi_recovered[0])
        self.assertTrue(course.pending[3])

    def test_natural_push_once(self):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.push_curriculum import PushCurriculum
        import numpy as np
        e = self.env
        cfg = config.X2V140MultiMotionGetUpEnvCfg()
        e.device, e.num_envs, e.cfg = "cpu", 8, cfg
        robot = e.scene["robot"]
        robot.data.root_link_vel_w = NS(torch=torch.zeros(8, 6))
        robot.data.root_quat_w = NS(torch=torch.tensor([[0.,0.,0.,1.]]).repeat(8,1))
        pushed = []
        robot.write_root_link_velocity_to_sim_index = lambda root_velocity,env_ids: pushed.extend(env_ids.tolist())
        course = e._push_curriculum = PushCurriculum(e)
        course.active = True
        self.s.walk_draw.fill_(.9)
        self.s.push_draw[2] = .1
        self.step()
        course.before_step()
        course.pending.zero_()
        course.before_step()
        self.assertEqual(pushed, [2])

    def test_strong_push_separate_from_course(self):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.push_curriculum import PushCurriculum
        e = self.env
        e.device, e.num_envs, e.cfg = "cpu", 8, config.X2V140MultiMotionGetUpEnvCfg()
        robot = e.scene["robot"]
        robot.data.root_link_vel_w = NS(torch=torch.zeros(8, 6))
        robot.data.root_quat_w = NS(torch=torch.tensor([[0.,0.,0.,1.]]).repeat(8, 1))
        sent = []
        robot.write_root_link_velocity_to_sim_index = lambda root_velocity,env_ids: sent.append(root_velocity)
        course = e._push_curriculum = PushCurriculum(e)
        course.cfg["strong_push_probability"] = 1.
        course.active = True
        self.s.walk_draw.fill_(.9)
        self.s.push_draw.zero_()
        self.step()
        course.before_step()
        self.assertTrue(course.strong.all())
        magnitude = sent[0][:, :2].norm(dim=1)
        self.assertTrue(((magnitude >= .8) & (magnitude <= 1.2)).all())
        course._observe_pushes(torch.arange(8), torch.zeros(8), torch.zeros(8, dtype=torch.long))
        self.assertEqual(course.metrics()["Push/strong_fall_rate"], 1.)
        self.assertEqual(len(course.push_results), 0)
        self.assertEqual(course.new_push_results, 0)
        restored = PushCurriculum(e)
        restored.cfg["strong_push_probability"] = 1.
        restored.load_state_dict(course.state_dict())
        self.assertEqual(restored.strong_count, 8)
        self.assertEqual(list(restored.strong_results), [(False, True)] * 8)

    def test_walk_push_requires_tracking_for_recovery(self):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.push_curriculum import PushCurriculum
        e = self.env
        e.device, e.num_envs, e.cfg = "cpu", 8, config.X2V140MultiMotionGetUpEnvCfg()
        robot = e.scene["robot"]
        robot.data.root_link_vel_w = NS(torch=torch.zeros(8, 6))
        robot.data.root_pos_w.torch[:, 2] = .64
        robot.data.root_quat_w = NS(torch=torch.tensor([[0.,0.,0.,1.]]).repeat(8,1))
        robot.write_root_link_velocity_to_sim_index = lambda **kwargs: None
        course = e._push_curriculum = PushCurriculum(e)
        course.cfg["strong_push_probability"] = 0.
        course.active = True
        self.s.push_draw.fill_(.1)
        self.step()
        course.before_step()
        self.assertFalse(course.pending.any())
        self.s.walk_steps.fill_(30)
        robot.data.root_lin_vel_b.torch[:, 0] = 1.
        self.step()
        course.before_step()
        self.assertTrue(course.pending.all())
        robot.data.root_lin_vel_b.torch.zero_()
        ids = torch.arange(8)
        for _ in range(55):
            course._observe_pushes(ids, torch.ones(8), self.s.mode)
        self.assertTrue(course.pending.all())
        robot.data.root_lin_vel_b.torch[:, 0] = 1.
        for _ in range(50):
            course._observe_pushes(ids, torch.zeros(8), self.s.mode)
        self.assertFalse(course.pending.any())
        self.assertEqual(course.metrics()["Push/walk_recovery_rate"], 1.)
        course.validate_state_dict(course.state_dict())

    def test_balance_only_style_and_regularization(self):
        from unittest.mock import patch
        from x2_style_mimic.algorithms.amp.ppo_goal_window import GoalAMPWindowPPO, PPO
        rewards = config.X2V140MultiMotionGetUpEnvCfg().rewards
        self.assertFalse(hasattr(rewards, "balance_tracking"))
        self.assertEqual(rewards.balance_impact.weight, -1.5)
        cfg = X2V140MultiMotionAMPRunnerCfg().algorithm.amp_cfg
        self.assertEqual(cfg["task_reward_weights"][2], 0.)
        modes = torch.tensor([0, 1, 2, 1])
        done = torch.zeros(4, dtype=torch.bool)
        stub = NS(waiting=True, device="cpu",
                  history=NS(advance=lambda *args: (torch.zeros(4,5,175), ~done)),
                  mode_history=torch.arange(4)[:,None].repeat(1,5), action_mode=modes, num_modes=3,
                  num_heads=4, action_route=torch.arange(4), split_locomotion=True, stand_threshold=.1,
                  action_command=torch.zeros(4,3), online={}, mode_names=("recovery","standing","balance_recovery","walk"),
                  buffers=[NS(add=lambda *args: None)]*4, new_windows=[0]*4, opportunities=0,
                  discriminator=lambda *args: torch.zeros(4), amp_cfg=cfg, sampling=None,
                  metrics={}, metric_count=0, transitions=None)
        extras = dict(amp_terminal_mask=done,goal_next_mode=modes,amp_next_state=torch.zeros(4,175),
                      goal_task_reward=torch.full((4,),.02), walk_task_reward=torch.tensor([0.,.005,0.,.02]))
        stub.amp_cfg = dict(cfg, task_reward_weights=(10., 13., 0., 17.))
        algo = object.__new__(GoalAMPWindowPPO)
        vars(algo).update(vars(stub))
        with patch.object(PPO,"process_env_step") as parent:
            obs = {"velocity_command": torch.tensor([[1.,0.,0.],[0.,0.,0.],[1.,0.,0.],[.1,0.,0.]])}
            GoalAMPWindowPPO.process_env_step(algo,obs,torch.full((4,),-.98),done,extras)
            self.assertEqual(algo.new_windows, [1,1,1,1])
            mixed = parent.call_args.args[1]
            # LSGAN(0) = 0.75。环境输入 -.98 包含 .02 任务奖励和 -1 正则项。
            self.assertEqual(cfg["style_reward_mapping"], "lsgan")
            expected = .02 * (torch.tensor([10., 14., 0., 17.])
                              + torch.tensor([48., 65., 48., 50.]) * .75) - 1.
            torch.testing.assert_close(mixed, expected)

            # 第二步 Standing 窗口无效，不能计入零奖励分子或有效窗口分母。
            algo.waiting = True
            algo.mode_history[1, -1] = 0
            algo.discriminator = lambda *args: torch.tensor([-1., -1.2, 1.])
            algo.process_env_step(obs, torch.full((4,), -.98), done, extras)
            for name, valid_count, zeros in (("recovery", 2, 1), ("standing", 1, 0),
                                             ("balance_recovery", 2, 1), ("walk", 2, 0)):
                self.assertEqual(algo.online[name][1].item(), valid_count)
                self.assertEqual(algo.online[name][-1].item(), zeros)

    def test_balance_stats_across_rollouts(self):
        from x2_style_mimic.algorithms.amp.ppo_goal_window import TransitionStats
        with torch.inference_mode():
            stats = TransitionStats("cpu")
        old = torch.full((3,),2)
        hist = torch.full((3,5),2)
        done = torch.zeros(3,dtype=torch.bool)
        stats.record(old,old,done,hist,~done,torch.ones(3))
        self.assertEqual(stats.flush(.02)["balance/completed"], 0)
        new = torch.tensor([1,0,2])
        hist[:,-1] = new
        stats.record(old,new,torch.tensor([False,False,True]),hist,new==old,torch.ones(3))
        r = stats.flush(.02)
        self.assertAlmostEqual(r["balance/mean_duration_s"], .04)
        for name in ("return","fall","truncated"):
            self.assertAlmostEqual(r[f"balance/{name}_rate"], 1/3)
        self.assertEqual(stats.age.sum(),0)

    def test_return_to_walk_counts_as_locomotion(self):
        from x2_style_mimic.algorithms.amp.ppo_goal_window import TransitionStats
        stats = TransitionStats("cpu")
        stats.record(torch.tensor([2]), torch.tensor([1]), torch.tensor([False]),
                     torch.tensor([[2, 2, 2, 2, 3]]), torch.tensor([False]), torch.ones(1))
        r = stats.flush(.02)
        self.assertEqual(r["balance/return_rate"], 1.)
        self.assertEqual(r["amp/switch_steps"], 1)

    def test_stand_walk_switch(self):
        from x2_style_mimic.algorithms.amp.ppo_goal_window import amp_route
        command = torch.zeros(11, 3)
        command[1:6, 0] = .1
        route = amp_route(torch.ones(11, dtype=torch.long), command, .1)
        history = torch.cat((torch.ones(4, dtype=torch.long), route)).unfold(0, 5, 1)
        valid = (history == route[:, None]).all(-1)
        self.assertEqual(valid.nonzero().flatten().tolist(), [0, 5, 10])
        self.assertEqual(route[valid].tolist(), [1, 3, 1])

    def test_local_mean_loss(self):
        from x2_style_mimic.algorithms.amp.smooth_ppo import local_mean_loss

        class Actor(torch.nn.Module):
            is_recurrent = False
            obs_groups = ["policy", "velocity_command"]

            def forward(self, obs, stochastic_output):
                self.commands.append(obs["velocity_command"].clone())
                return self.scale * obs["policy"]

        actor = Actor()
        actor.scale = torch.nn.Parameter(torch.tensor(1.))
        actor.commands = []
        goal = torch.nn.functional.one_hot(torch.tensor([[0], [0], [0], [1]]), 3).float()
        obs = TensorDict({"policy": torch.arange(4.).reshape(4, 1, 1).expand(-1, -1, 465),
                          "goal": goal, "velocity_command": torch.randn(4, 1, 3)}, [4, 1])
        storage = NS(observations=obs, dones=torch.zeros(4, 1, 1))
        storage.dones[1] = 1
        loss, valid = local_mean_loss(actor, storage, 1, .5)
        self.assertAlmostEqual(valid.item(), 1 / 3)
        torch.testing.assert_close(actor.commands[0], actor.commands[1])
        loss.backward()
        self.assertGreater(actor.scale.grad.item(), 0.)
        storage.dones.fill_(1.)
        self.assertEqual(local_mean_loss(actor, storage, 1, .5)[0].item(), 0.)

    def test_specialist_braking_and_speeds(self):
        import json
        import numpy as np
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.locomotion.walk_rsi import WalkRSI

        e, s = self.env, self.s
        e.cfg = config.X2V140MultiMotionGetUpEnvCfg()
        e.num_envs, e.device = 8, "cpu"
        manifest = config.AMP_MOTION_MANIFEST
        with np.load(manifest.parent / json.loads(manifest.read_text())["motions"][0]["file"]) as clip:
            names = e.scene["robot"].joint_names = clip["joint_names"].tolist()
        course = WalkRSI(e)
        s.walk_rsi[:4] = True
        s.walk_active.fill_(True)
        s.walk_steps.fill_(100)
        s.walk_end.fill_(30)
        gain = walk.command_gain(s, e.cfg.goal_mode_cfg, .02)
        torch.testing.assert_close(gain, torch.tensor([.5] * 4 + [1.] * 4))
        ids = torch.arange(8)
        for stage, cap in enumerate((.8, 1., 1.2, 1.2)):
            course.stage = stage
            weights = course.stage_weights[stage]
            self.assertAlmostEqual(weights.sum().item(), 1., places=5)
            self.assertTrue((course.frames[weights > 0, -2] <= cap + .10).all())
            for static in (False, True):
                mask = torch.ones(8, dtype=torch.bool)
                fields = [torch.zeros(8, d) for d in (7, 6, len(names), len(names))]
                from unittest.mock import patch
                with patch("torch.rand", return_value=torch.full((8,), 0. if static else .99)):
                    course.draw(e, ids, mask, *fields)
                self.assertTrue((course.static_start == static).all())
                self.assertTrue(((course.command >= .6) & (course.command <= cap)).all())

    def test_physics_delay_timing(self):
        from unittest.mock import patch
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.actions import (
            JointPositionAction, LimitedJointPositionAction,
        )

        # 单独检查发送目标、执行目标和部分 reset，不需要物理引擎。
        class Stub(LimitedJointPositionAction):
            num_envs, device = 11, "cpu"

        def setup(term, cfg, env):
            term.cfg = cfg
            term._joint_names, term._joint_ids = ["joint"], [0]
            term._scale, term._offset = 1., 0.
            term._processed_actions = torch.zeros(11, 1)
            term._asset = NS(data=NS(
                joint_pos=NS(torch=torch.zeros(11, 1)),
                joint_pos_limits=NS(torch=torch.tensor([[[-2., 2.]]]).repeat(11, 1, 1)),
                joint_vel_limits=NS(torch=torch.full((11, 1), 100.)),
            ))

        def process(term, a):
            term._raw_actions = a
            term._processed_actions.copy_(a)

        cfg = NS(track_substep_torque=False, target_velocity_fraction=.5,
                 communication_delay_in_physics_steps=True,
                 communication_delay_min_steps=0, communication_delay_max_steps=10)
        with patch.object(JointPositionAction, "__init__", setup),              patch.object(JointPositionAction, "process_actions", process),              patch.object(JointPositionAction, "apply_actions"),              patch.object(JointPositionAction, "reset"):
            term = Stub(cfg, NS(step_dt=.02, cfg=NS(decimation=10)))
            delays = torch.arange(11)
            term._communication_delay_steps.copy_(delays)
            term.process_actions(torch.full((11, 1), 3.))
            torch.testing.assert_close(term.sent_action, torch.ones(11, 1))
            for k in range(10):
                term.apply_actions()
                torch.testing.assert_close(term._processed_actions[:, 0], (delays <= k).float())
            term.reset(torch.tensor([10]))
            term._communication_delay_steps[10] = 10
            term.process_actions(torch.zeros(11, 1))
            term.apply_actions()
            self.assertEqual(term._processed_actions[10, 0].item(), 0.)
            self.assertEqual(term._processed_actions[9, 0].item(), 1.)

    def test_actor_smooth_gradient(self):
        from x2_style_mimic.algorithms.amp.smooth_ppo import mean_acceleration_loss

        class Actor(torch.nn.Module):
            is_recurrent = False
            obs_groups = ["policy"]

            def forward(self, obs, stochastic_output):
                assert not stochastic_output
                return self.scale * obs["policy"]

        actor = Actor()
        actor.scale = torch.nn.Parameter(torch.tensor(1.))
        # 第一列为交替动作，其余三列分别为恒速、跨重置和跨模式的动作。
        signal = torch.tensor([[1., 0., 0., 0.], [-1., 1., 10., 10.], [1., 2., 0., 0.]])
        modes = torch.zeros(3, 4, dtype=torch.long)
        modes[2, 3] = 1
        goal = torch.nn.functional.one_hot(modes, 3).float()
        obs = TensorDict({"policy": signal.unsqueeze(-1), "goal": goal}, [3, 4])
        storage = NS(observations=obs, dones=torch.zeros(3, 4, 1))
        storage.dones[0, 2] = 1
        loss, fraction = mean_acceleration_loss(actor, storage, 4)
        self.assertEqual(fraction.item(), .5)
        self.assertEqual(loss.item(), 8.)
        loss.backward()
        self.assertEqual(actor.scale.grad.item(), 16.)
        storage.dones.fill_(1.)
        self.assertEqual(mean_acceleration_loss(actor, storage, 4)[0].item(), 0.)

    def test_full_switch_window(self):
        from x2_style_mimic.algorithms.amp.ppo_goal_window import TransitionStats
        stats = TransitionStats("cpu")
        modes = torch.tensor([0,0,0,0,1,1,1,1,1])
        history = torch.tensor([[-1,-1,-1,-1,0]])
        for i in range(1,len(modes)):
            history = torch.cat((history[:,1:],modes[i:i+1,None]),1)
            stats.record(modes[i-1:i],modes[i:i+1],torch.tensor([False]),history,
                         (history==modes[i]).all(1),torch.tensor([float(i)]))
        r = stats.flush(.02)
        self.assertEqual(r["amp/initial_steps"],3)
        self.assertEqual(r["amp/switch_steps"],4)
        self.assertEqual(r["amp/steady_steps"],1)
        self.assertEqual(r["amp/switch_reward"],5.5)

    def test_height_alignment(self):
        self.s.walk_draw.fill_(.99)
        self.assertEqual(config.X2V140MultiMotionGetUpEnvCfg().terminations.progress.params["minimum_height"],.58)
        self.s.mode[:4] = gm.RECOVERY
        self.s.mode[4:] = gm.BALANCE_RECOVERY
        for step in range(1, 76):
            self.step(height=.58)
            recovery = gm.RECOVERY if step < 10 else gm.LOCOMOTION
            balance = gm.BALANCE_RECOVERY if step < 10 else gm.LOCOMOTION
            self.assertEqual(self.s.mode.tolist(), [recovery]*4 + [balance]*4)
