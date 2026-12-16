"""CPU regression tests for the V140 velocity branch and mirror loss."""
from types import SimpleNamespace as NS
import unittest

import torch
from tensordict import TensorDict

from x2_style_mimic.tasks.manager_based.x2_style_mimic import x2_v140_getup_env_cfg as config
from x2_style_mimic.tasks.manager_based.x2_style_mimic.agents import symmetry as mirror
from x2_style_mimic.tasks.manager_based.x2_style_mimic.agents.x2_v140_amp_cfg import X2V140MultiMotionAMPRunnerCfg
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup import goal_mode as gm
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.walk import walk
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

    def step(self, height=.64, speed=0., spin=0.):
        s = self.s
        h, up, v, w = [torch.full_like(s.enter_s, x) for x in (height, 1., speed, spin)]
        feet = torch.ones_like(s.succeeded)
        s.update(h, up, up, feet, v, w, .02, self.cfg)
        walk.update_walk(self.env, s, h, up, feet, v, w)

    def test_walk_reward(self):
        e = self.env
        d = e.scene["robot"].data
        self.s.reward_mode.fill_(gm.WALK)
        self.s.reward_mode[7] = gm.STANDING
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
        r = walk.walk_velocity_tracking_reward(e)
        torch.testing.assert_close(r[[0,4,6,7]], torch.tensor([1.,1.,1.125,0.]))
        torch.testing.assert_close(r[1], r[2])
        self.assertTrue((r[[1,3]] < r[0]).all())
        self.assertLess(r[5], r[6])  # same contact, only one slips
        torch.testing.assert_close(self.s.walk_reward, r)

    def test_cref_contact_window(self):
        e, s = self.env, self.s
        s.reward_mode.fill_(gm.WALK)
        force = e.scene.sensors["left_foot_ground_contact"].data.force_matrix_w.torch
        def score():
            return walk.walk_velocity_tracking_reward(e, linear_weight=0., angular_weight=0., pose_weight=0.)
        self.assertEqual(score()[0], 0.)
        force[:, 0, 0, 2] = 30.
        self.assertAlmostEqual(score()[0].item(), .125)
        force.zero_()
        s.reset([1], .1, torch.tensor([False]))
        for _ in range(9):
            r = score()
            self.assertAlmostEqual(r[0].item(), .125)
            self.assertEqual(r[1], 0.)
        self.assertEqual(score()[0], 0.)
        s.walk_reward_gain.zero_()
        s.reward_mode[1] = gm.STANDING
        torch.testing.assert_close(score()[:2], torch.tensor([.125, 0.]))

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
        self.s.reward_mode.fill_(gm.WALK)
        d = e.scene['robot'].data
        d.root_pos_w.torch[:, 2] = .66
        d.projected_gravity_b.torch[1] = torch.tensor([1., 0., 0.])
        default = walk.goal_pose_score(e)
        torch.testing.assert_close(default[0], torch.tensor(1 / (1 + .5*(.02/.20)**2)))
        pose = walk.goal_pose_score(e, pose_cfg=e.cfg.goal_tracking_cfg["walk"])
        torch.testing.assert_close(pose[0], torch.tensor(1.))
        self.assertGreater(pose[1], default[1])
        r = walk.walk_velocity_tracking_reward(e)
        torch.testing.assert_close(r[0] - r[1], .20 * (pose[0] - pose[1]))
        torch.testing.assert_close(walk.goal_pose_score(e), default)

    def test_rolling_foot(self):
        q = torch.tensor([[0.,0.,0.,1.]])
        vel = torch.tensor([[.148,0.,0.,0.,2.,0.]])
        torch.testing.assert_close(walk.sole_slip_speed(q, vel), torch.zeros(1))

    def test_eligibility_and_one_draw(self):
        s, e = self.s, self.env
        s.succeeded[1] = False
        e._getup_birth_types[2] = 5
        e._getup_assist.episode_force[3] = 20
        e._getup_assist.episode_stage[4] = 0
        s.walk_draw[5] = .61
        e.episode_length_buf[6] = 800
        e._getup_progress_snapshot['hold_seconds'][7] = 2.
        self.step()
        self.assertEqual(s.mode.tolist(), [3, 1, 1, 1, 1, 1, 1, 1])
        self.assertTrue(0 < walk.velocity_command_observation(e)[:, 0].sum() < 0.01)
        self.assertEqual(walk.walk_velocity_tracking_reward(e).sum(), 0)
        s.walk_draw[5] = 0.
        self.step()
        self.assertEqual(s.mode[5], 1)
        walk.walk_velocity_tracking_reward(e)
        self.assertGreater(s.walk_reward[0], 0)
        self.assertEqual(gm.goal_observation(e).shape, (8, 7))

    def test_stride_exit_and_terminal_snapshot(self):
        self.step()
        for _ in range(int(self.s.walk_end[0])-1):
            self.step(speed=1.2)
        self.assertTrue((self.s.mode == gm.WALK).all())
        for _ in range(10):
            self.step()
        self.assertTrue((self.s.mode == gm.STANDING).all())
        self.assertEqual(walk.velocity_command_observation(self.env).sum(), 0)
        walk.walk_velocity_tracking_reward(self.env)
        self.s.reset([0], .1, torch.tensor([False]))
        self.assertEqual(self.s.reward_mode[0], gm.WALK)
        self.assertEqual(self.s.next_mode[0], gm.STANDING)
        self.assertGreater(self.s.walk_reward[0], 0)
        self.assertFalse(self.s.walk_started[0])
        self.assertEqual(self.s.mode[0], gm.RECOVERY)

    def test_disturbance_and_severe_priority(self):
        self.step()
        for _ in range(5):
            self.step(spin=2.)
        self.assertEqual(self.s.mode[0], gm.WALK)
        self.step(spin=2.)
        self.assertEqual(self.s.mode[0], gm.BALANCE_RECOVERY)
        self.s.mode[1] = gm.WALK
        self.step(height=.4)
        self.assertTrue((self.s.mode == gm.RECOVERY).all())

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
        self.assertEqual(self.s.mode[0], gm.WALK)
        self.assertEqual(self.s.mode[1], gm.WALK)
        self.s.recovery_age.fill_(15.)
        self.s.idle_s.fill_(10.)
        self.assertFalse(gm.no_height_progress_in_recovery(self.env).any())
        self.step(height=.35)
        self.assertEqual(self.s.recovery_age[1], 0.)
        self.assertEqual(self.s.mode[1], gm.RECOVERY)

    def test_legacy(self):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.agents.x2_amp_cfg import X2MultiMotionAMPRunnerCfg
        self.cfg.pop("walk_probability")
        self.assertEqual(gm.goal_observation(self.env).shape, (8, 6))
        cfg = X2MultiMotionAMPRunnerCfg().algorithm.amp_cfg
        self.assertEqual(len(PhaseReference(cfg, 'cpu').pools), 3)

    def test_pools(self):
        cfg = X2V140MultiMotionAMPRunnerCfg().algorithm.amp_cfg
        pool = PhaseReference(cfg, 'cpu')
        self.assertEqual(len(pool.pools), 4)
        self.assertEqual(len(pool.pools[3]), 3)
        torch.testing.assert_close(pool.weights[3], torch.tensor([0.3, 0.3, 0.4]))
        self.assertEqual(pool.sample(3, 4).shape, (4, 5, 175))
        from x2_style_mimic.algorithms.amp.reference_pool import severe_balance_frames
        moved = 0.
        for mode, clips in enumerate(pool.pools):
            for ix, (clip, starts) in enumerate(clips):
                report = pool.report[clip]
                if report["mode"] == "balance_recovery":
                    flags = torch.from_numpy(severe_balance_frames(report["file"], cfg["balance_routing"]))
                    frames = flags.unfold(0, 5, 1)[starts]
                    self.assertIn(mode, [0, 2])
                    if mode == 0:
                        self.assertTrue(frames.all())
                        moved += pool.weights[mode][ix].item()
                    else:
                        self.assertFalse(frames.any())
                else:
                    self.assertEqual(pool.MODE_IDS[report["mode"]], mode)
        self.assertAlmostEqual(moved, .04, places=6)
        self.assertEqual(sum(r["excluded_windows"] for r in pool.report), 24)
        self.assertEqual(sum(r["recovery_windows"] for r in pool.report if r["mode"]=="balance_recovery"), 43)
        self.assertEqual(sum(r["balance_recovery_windows"] for r in pool.report), 1030)

    def test_matching_ramp_and_reward(self):
        self.step()
        d = self.env.scene["robot"].data
        d.root_pos_w.torch[:, 2] = .66
        for _ in range(27):
            cmd = walk.velocity_command_observation(self.env)
            d.root_lin_vel_b.torch[:, :2] = cmd[:, :2]
            d.root_ang_vel_b.torch[:, 2] = cmd[:, 2]
            self.step()
            torch.testing.assert_close(walk.walk_velocity_tracking_reward(self.env), torch.ones(8) + .125 * (cmd.norm(dim=1)<.1))
        self.s.walk_steps.copy_(self.s.walk_end - 16)
        self.assertAlmostEqual(walk.velocity_command_observation(self.env)[0, 0].item(), .5, places=5)
        for _ in range(70):
            self.step(speed=.7)
        self.assertEqual(self.s.mode[0], gm.BALANCE_RECOVERY)

    def test_branch_exclusion_and_fall(self):
        self.env._push_curriculum = NS(active=True)
        self.s.walk_draw[:] = torch.tensor([0., .39, .4, .54, .55, .65, .8, .99])
        self.step()
        self.assertEqual(self.s.walk_started.nonzero().flatten().tolist(), [0,1])
        self.assertEqual(self.s.natural_push.nonzero().flatten().tolist(), [2,3])
        self.step(height=.3)
        self.assertFalse(self.s.succeeded.any())
        self.assertTrue((self.s.mode == gm.RECOVERY).all())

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

    def test_reference_gates(self):
        import numpy as np
        import json
        path = config.AMP_MOTION_MANIFEST
        for item in json.loads(path.read_text())["motions"]:
            if item["mode"] != "walk":
                continue
            self.setUp()
            self.step()
            with np.load(path.parent/item["file"]) as d:
                idx = d["body_names"].tolist().index("torso_link")
                h = d["root_pos_w"][:,2] - json.loads(d["metadata_json"].item())["ground_z"]
                up = np.minimum(-d["projected_gravity_b"][:,2], 1-2*(d["body_quat_xyzw"][:,idx,:2]**2).sum(-1))
                for i in range(len(h)):
                    height, u, v, w, tilt = [torch.full_like(self.s.enter_s,float(x)) for x in (
                        h[i],up[i],np.linalg.norm(d["root_lin_vel_w"][i]),
                        np.linalg.norm(d["root_ang_vel_w"][i]),np.linalg.norm(d["root_ang_vel_w"][i,:2]))]
                    feet = torch.ones_like(self.s.succeeded)
                    self.s.update(height,u,u,feet,v,w,.02,self.cfg,tilt)
                    walk.update_walk(self.env,self.s,height,u,feet,v,w,tilt)
                    self.assertEqual(self.s.mode[0],gm.WALK,(item["file"],i))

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
        self.step(height=.3)
        e._getup_assist = None
        e.episode_length_buf.add_(1)
        progress(e, **p.params)
        self.assertFalse(s.succeeded.any())
        self.assertTrue(progress.succeeded[1:].all())

    def test_natural_push_once(self):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.push_curriculum import PushCurriculum
        import numpy as np
        e = self.env
        cfg = config.X2V140MultiMotionGetUpEnvCfg()
        e.device, e.num_envs, e.cfg = "cpu", 8, cfg
        robot = e.scene["robot"]
        with np.load(cfg.push_curriculum_cfg["standing_motion_file"]) as z:
            robot.joint_names = z["joint_names"].tolist()
        robot.data.joint_pos_limits = NS(torch=torch.tensor([[[-20., 20.]]]))
        robot.data.root_link_vel_w = NS(torch=torch.zeros(8, 6))
        robot.data.root_quat_w = NS(torch=torch.tensor([[0.,0.,0.,1.]]).repeat(8,1))
        pushed = []
        robot.write_root_link_velocity_to_sim_index = lambda root_velocity,env_ids: pushed.extend(env_ids.tolist())
        course = e._push_curriculum = PushCurriculum(e)
        course.active = True
        self.s.walk_draw.fill_(.9)
        self.s.walk_draw[2] = .45
        self.step()
        course.before_step()
        course.pending.zero_()
        course.before_step()
        self.assertEqual(pushed, [2])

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
        modes = torch.tensor([0, 1, 2, 3])
        done = torch.zeros(4, dtype=torch.bool)
        stub = NS(waiting=True, device="cpu", style_weight_curriculum=NS(enabled=False, weight=40.),
                  history=NS(advance=lambda *args: (torch.zeros(4,5,175), ~done)),
                  mode_history=modes[:,None].repeat(1,5), action_mode=modes, num_modes=4,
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
            expected = .02 * (torch.tensor([8., 12., 5., 12.])
                              + 40 * torch.tensor(cfg["style_reward_mode_scales"]) * torch.log(torch.tensor(2.))) - 1.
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
        for _ in range(26):
            self.step(height=.58)
        self.assertTrue((self.s.mode==gm.STANDING).all())
