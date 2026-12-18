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
        r = walk.locomotion_tracking_reward(e)
        torch.testing.assert_close(r[[0,4,6,7]], torch.tensor([.9,.9,1.2,0.]))
        torch.testing.assert_close(r[1], r[2])
        self.assertTrue((r[[1,3]] < r[0]).all())
        self.assertGreater(walk.foot_slip_penalty(e)[5], walk.foot_slip_penalty(e)[6])  # same contact, only one slips
        torch.testing.assert_close(self.s.locomotion_reward, r)

    def test_cref_contact_window(self):
        e, s = self.env, self.s
        s.reward_mode.fill_(gm.LOCOMOTION)
        s.reward_command[:, 0] = 1.
        force = e.scene.sensors["left_foot_ground_contact"].data.force_matrix_w.torch
        def score():
            return walk.locomotion_tracking_reward(e, linear_weight=0., angular_weight=0., pose_weight=0.)
        self.assertEqual(score()[0], 0.)
        force[:, 0, 0, 2] = 30.
        self.assertAlmostEqual(score()[0].item(), .30)
        force.zero_()
        s.reset([1], .1, torch.tensor([False]))
        for _ in range(9):
            r = score()
            self.assertAlmostEqual(r[0].item(), .30)
            self.assertEqual(r[1], 0.)
        self.assertEqual(score()[0], 0.)
        s.reward_command.zero_()
        s.reward_mode[1] = gm.RECOVERY
        torch.testing.assert_close(score()[:2], torch.tensor([.30, 0.]))

    def test_single_pass_actor_export(self):
        cfg = X2V140MultiMotionAMPRunnerCfg()
        symmetry = cfg.to_dict()["algorithm"]["symmetry_cfg"]
        self.assertTrue(symmetry["use_mirror_loss"])
        self.assertFalse(symmetry["use_data_augmentation"])
        self.assertEqual(symmetry["mirror_loss_coeff"], 0.05)
        self.assertIs(cfg.algorithm.symmetry_cfg.data_augmentation_func, mirror.mirror_actor)
        self.assertEqual(cfg.actor.class_name, "x2_style_mimic.algorithms.amp.goal_model:GoalMLPModel")
        obs = TensorDict({"policy": torch.randn(5, 465), "velocity_command": torch.randn(5, 3)}, [5])
        actor = GoalMLPModel(obs, cfg.obs_groups, "actor", 29, obs_normalization=True)
        actor.update_normalization(obs)
        actor.eval()
        batches = []
        hook = actor.mlp[0].register_forward_pre_hook(lambda module, args: batches.append(args[0].shape))
        actual = actor(obs)
        hook.remove()
        self.assertEqual(batches, [(5, 468)])
        self.assertEqual(actual.shape, (5, 29))
        self.assertFalse(any("mirror" in name for name in actor.state_dict()))
        actual.square().sum().backward()
        self.assertGreater(actor.mlp[0].weight.grad.norm().item(), 0)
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

    def test_shared_pose_score(self):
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
        r = walk.locomotion_tracking_reward(e)
        torch.testing.assert_close(r[0] - r[1], .30 * (pose[0] - pose[1]))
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
        walk.locomotion_tracking_reward(e)
        self.assertGreater(s.locomotion_reward[0], 0)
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
        walk.locomotion_tracking_reward(self.env)
        self.s.reset([0], .1, torch.tensor([False]))
        self.assertEqual(self.s.reward_mode[0], gm.LOCOMOTION)
        self.assertEqual(self.s.next_mode[0], gm.STANDING)
        self.assertGreater(self.s.locomotion_reward[0], 0)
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
        self.assertAlmostEqual(self.s.recovery_age[1].item(), .02)
        self.assertEqual(self.s.mode[1], gm.BALANCE_RECOVERY)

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

    def test_low_stagnation_shared_clock(self):
        s = self.s
        self.step(height=.38)
        self.step(height=.38)
        self.assertTrue((s.mode == gm.BALANCE_RECOVERY).all())
        s.recovery_age.fill_(7.98)
        s.idle_s.fill_(5.98)
        self.step(height=.38)
        self.assertTrue(gm.no_height_progress_in_recovery(self.env).all())
        self.fall()
        self.assertTrue(gm.no_height_progress_in_recovery(self.env).all())
        self.assertTrue((s.mode == gm.RECOVERY).all())
        self.step(height=.23)
        self.assertFalse(gm.no_height_progress_in_recovery(self.env).any())
        self.step(height=.64)
        self.assertTrue((s.idle_s == 0).all())

    def test_stagnation_exemption_requires_height_and_both_tilts(self):
        # 两种恢复模式各测四种边界：刚好达标、仅根超角、仅胸超角、仅高度不足。
        s = self.s
        s.reset(torch.arange(8), .555, torch.zeros(8, dtype=torch.bool))
        s.mode[4:] = gm.BALANCE_RECOVERY
        s.succeeded[4:] = True
        s.recovery_age.fill_(7.98)
        s.idle_s.fill_(5.98)
        height = torch.tensor([.56, .56, .56, .559] * 2)
        limit = 0.5 ** 0.5
        root_up = torch.tensor([limit, .70, 1., 1.] * 2)
        torso_up = torch.tensor([limit, 1., .70, 1.] * 2)
        speed = torch.zeros_like(height)
        s.update(height, root_up, torso_up, torch.zeros_like(s.succeeded),
                 speed, speed, .02, self.cfg, torso_height=height)
        expected = torch.tensor([False, True, True, True] * 2)
        torch.testing.assert_close(gm.no_height_progress_in_recovery(self.env), expected)
        torch.testing.assert_close(torch.isfinite(s.best_height), expected)
        self.assertEqual(s.mode.tolist(), [gm.RECOVERY] * 4 + [gm.BALANCE_RECOVERY] * 4)

    def test_inverted_hip_lifts_cannot_repeatedly_reset_stagnation(self):
        # model_800 头撑地抬髋：第一次真实增高仍记进展，此后反复越线不能刷新纪录。
        s = self.s
        s.reset(torch.arange(8), .40, torch.zeros(8, dtype=torch.bool))
        s.recovery_age.fill_(8.)
        self.step(height=.565, torso_up=-.78)
        torch.testing.assert_close(s.best_height, torch.full_like(s.best_height, .565))
        s.idle_s.fill_(5.92)
        for height in (.555, .565, .555, .565):
            self.step(height=height, torso_up=-.78)
        self.assertTrue(gm.no_height_progress_in_recovery(self.env).all())

    def test_legacy(self):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.agents.x2_amp_cfg import X2MultiMotionAMPRunnerCfg
        self.cfg.pop("walk_probability")
        self.assertEqual(gm.goal_observation(self.env).shape, (8, 6))
        cfg = X2MultiMotionAMPRunnerCfg().algorithm.amp_cfg
        self.assertEqual(len(PhaseReference(cfg, 'cpu').pools), 3)

    def test_pools(self):
        cfg = X2V140MultiMotionAMPRunnerCfg().algorithm.amp_cfg
        pool = PhaseReference(cfg, 'cpu')
        self.assertEqual(len(pool.pools), 3)
        expected_loco = torch.tensor([.4] + [.10 / 7] * 7 + [.15, .20, .15])
        torch.testing.assert_close(pool.weights[1], expected_loco)
        self.assertEqual(pool.sample(1, 4).shape, (4, 5, 175))
        self.assertEqual(list(map(len, pool.pools)), [8, 11, 5])
        expected = torch.tensor([.10, .10, .10, .35, .35])
        torch.testing.assert_close(pool.weights[2], expected)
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
        self.assertEqual(sum(r["excluded_windows"] for r in pool.report), 106)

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

    def test_protection_stats_span_rollouts(self):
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

        for step in range(1, 212):
            e.episode_length_buf.add_(1)
            # 进入 Locomotion 后，第 60 步打断后两个环境的严格判定。
            d.root_lin_vel_w.torch[1:3, 0] = torch.tensor([.3, .6]) if step == 60 else 0.
            gm.update_goal_mode(e)
            progress(e, **p.params)
            self.assertEqual(s.mode[:3].tolist(), [int(step >= 10)] * 3)
            self.assertEqual(s.succeeded[:3].tolist(), [step >= 150, step >= 210, step >= 210])
            self.assertEqual(s.walk_decided[0].item(), step >= 151)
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

    def test_balance_pose_with_style_and_regularization(self):
        from unittest.mock import patch
        from x2_style_mimic.algorithms.amp.ppo_goal_window import GoalAMPWindowPPO, PPO
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup import getup
        e, s = self.env, self.s
        e.scene["robot"].data.root_pos_w.torch[:, 2] = .64
        s.reward_mode.fill_(gm.BALANCE_RECOVERY)
        pose = config.X2V140MultiMotionGetUpEnvCfg().rewards.balance_tracking.func(e)
        torch.testing.assert_close(pose, getup.goal_pose_score(e))
        cfg = X2V140MultiMotionAMPRunnerCfg().algorithm.amp_cfg
        modes = torch.tensor([0, 1, 2, 1])
        done = torch.zeros(4, dtype=torch.bool)
        stub = NS(waiting=True, device="cpu", style_weight_curriculum=NS(enabled=False, weight=40.),
                  history=NS(advance=lambda *args: (torch.zeros(4,5,175), ~done)),
                  mode_history=modes[:,None].repeat(1,5), action_mode=modes, num_modes=3, online={}, mode_names=("recovery","locomotion","balance_recovery"),
                  buffers=[NS(add=lambda *args: None)]*4, new_windows=[0]*4, opportunities=0,
                  discriminator=lambda *args: torch.zeros(4), amp_cfg=cfg, sampling=None,
                  metrics={}, metric_count=0, transitions=None)
        extras = dict(amp_terminal_mask=done,goal_next_mode=modes,amp_next_state=torch.zeros(4,175),
                      goal_task_reward=torch.full((4,),.02))
        algo = object.__new__(GoalAMPWindowPPO)
        vars(algo).update(vars(stub))
        with patch.object(PPO,"process_env_step") as parent:
            GoalAMPWindowPPO.process_env_step(algo,{},torch.full((4,),-.98),done,extras)
            mixed = parent.call_args.args[1]
            # score=0 gives softplus(0)=ln(2). Input -.98 includes .02 task and -1 regularization.
            expected = .02 * (torch.tensor([8., 12., 6., 12.])
                              + 40 * torch.tensor(cfg["style_reward_mode_scales"])[modes] * torch.log(torch.tensor(2.))) - 1.
            torch.testing.assert_close(mixed, expected)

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
