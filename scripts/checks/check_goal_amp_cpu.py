"""CPU integration checks using real RSL-RL and AMP code, without starting Isaac.
Only task-registration package initializers are bypassed. Rollouts are synthetic;
this validates algorithm plumbing, not robot dynamics.
"""
import ast
from copy import deepcopy
import importlib
import math
from pathlib import Path
import sys
import types
import unittest

import torch
from tensordict import TensorDict
from rsl_rl.storage import RolloutStorage

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'source/x2_style_mimic/x2_style_mimic'
TASK = SRC / 'tasks/manager_based/x2_style_mimic'
PREFIX = 'x2_style_mimic'
# This script is a standalone subprocess: no package stubs escape to other tests.
for name, path in [
    (PREFIX, SRC), (PREFIX+'.utils', SRC/'utils'),
    (PREFIX+'.tasks', SRC/'tasks'), (PREFIX+'.tasks.manager_based', SRC/'tasks/manager_based'),
    (PREFIX+'.tasks.manager_based.x2_style_mimic', TASK),
    (PREFIX+'.tasks.manager_based.x2_style_mimic.mdp', TASK/'mdp'),
    (PREFIX+'.algorithms', SRC/'algorithms'),
    (PREFIX+'.algorithms.amp', SRC/'algorithms/amp'),
]:
    module = types.ModuleType(name); module.__path__ = [str(path)]; sys.modules[name] = module
PPO = importlib.import_module(PREFIX+'.algorithms.amp.ppo_goal_window').GoalAMPWindowPPO
MLPModel = importlib.import_module(PREFIX+'.algorithms.amp.goal_model').GoalMLPModel
mapping = importlib.import_module(PREFIX+'.algorithms.amp.style_rewards').style_reward_from_score
sys.path.insert(0, str(ROOT/'scripts'))
from common.x2_motion_utils import policy_joint_names


def config():
    tree = ast.parse((TASK/'agents/x2_amp_cfg.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MultiMotionAMPAlgorithmCfg')
    node = next(n for n in cls.body if isinstance(n, ast.AnnAssign) and n.target.id == 'amp_cfg')
    env_tree = ast.parse((TASK/'x2_getup_env_cfg.py').read_text())
    manifest_node = next(n.value for n in env_tree.body if isinstance(n, ast.Assign)
                         and any(isinstance(t, ast.Name) and t.id == 'AMP_MOTION_MANIFEST' for t in n.targets))
    manifest_path = eval(compile(ast.Expression(manifest_node), '<manifest>', 'eval'), {'PROJECT_DIR': ROOT})
    c = eval(compile(ast.Expression(node.value), '<amp_cfg>', 'eval'), {
        'AMP_MOTION_MANIFEST': manifest_path,
        'POLICY_JOINT_NAMES': policy_joint_names(),
    })
    # Smaller storage/networks, same production feature extraction and objective code.
    c.update(buffer_capacity_per_mode=32, updates_per_iteration=4, batch_size=8,
             task_reward_weights=(3.,7.,7.), style_reward_mode_scales=(1.,.5,.5))
    c['weight_curriculum'].update(enabled=True, min_weight=2., max_weight=4., increment=1., check_interval=1,
                                 window_size=8, min_episodes=1)
    return c

class Assist:
    curriculum_enabled = False
    def state_dict(self):return {}

class GoalAMPTests(unittest.TestCase):
    def test_strict_reference_pools_use_only_declared_files(self):
        pool_module = importlib.import_module(PREFIX + '.algorithms.amp.reference_pool')
        pool = pool_module.PhaseReference(config(), 'cpu')
        self.assertEqual(len(pool.pools[0]), 19)
        self.assertEqual(len(pool.pools[1]), 1)
        recovery_ids = {index for index, _ in pool.pools[0]}
        standing_ids = {index for index, _ in pool.pools[1]}
        self.assertFalse(recovery_ids & standing_ids)
        self.assertEqual(len(pool.pools[2]), 7)
        self.assertFalse((recovery_ids | standing_ids) & {i for i, _ in pool.pools[2]})
        for entry in pool.report:
            for name in ('recovery', 'standing', 'balance_recovery'):
                if name != entry['mode']:
                    self.assertEqual(entry[name + '_windows'], 0)
        index, starts = pool.pools[1][0]
        self.assertEqual(pool.dataset.paths[index].name, 'x2_bml_standing_1_flat_50hz.npz')
        self.assertEqual(len(starts), 145)
        self.assertAlmostEqual(pool.weights[1][0].item(), 1., places=6)
        for mode, original_count in ((0, 16),):
            self.assertAlmostEqual(pool.weights[mode][:original_count].sum().item(), .75, places=6)
            self.assertAlmostEqual(pool.weights[mode][original_count:].sum().item(), .25, places=6)
        self.assertFalse(any('clip10_' in p.name for p in pool.dataset.paths))
        # Check actual sampled feature values, not only file labels.
        allowed = torch.cat([torch.stack([pool.dataset.amp_states[clip][int(i):int(i)+pool.steps] for i in starts]) for clip, starts in pool.pools[1]])
        sampled = pool.sample(1, 16)
        matches = (sampled[:, None] == allowed[None, :]).flatten(2).all(-1)
        self.assertTrue(bool(matches.any(-1).all()))

    def test_strict_reference_rejects_unlabelled_or_unknown_modes(self):
        import json
        import tempfile
        pool_module = importlib.import_module(PREFIX + '.algorithms.amp.reference_pool')
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / 'motions.json'
            for mode in (None, 'auto'):
                entry = {'file': 'not_loaded.npz', 'weight': 1.0}
                if mode is not None:
                    entry['mode'] = mode
                manifest.write_text(json.dumps({'motions': [entry]}))
                cfg = config(); cfg['manifest_file'] = str(manifest)
                with self.assertRaisesRegex(ValueError, 'explicit mode'):
                    pool_module.PhaseReference(cfg, 'cpu')

    def make_algorithm(self, mapping_name='softplus'):
        c = config(); c['style_reward_mapping'] = mapping_name
        n = 4
        modes = torch.tensor([0,1,2,1])
        obs = TensorDict({'policy':torch.zeros(n,6), 'privileged':torch.zeros(n,3),
                          'goal':torch.cat((torch.nn.functional.one_hot(modes,3).float(),torch.zeros(n,3)),1),
                          'amp':torch.zeros(n,175)}, batch_size=[n])
        groups = dict(actor=['policy','goal'],critic=['policy','privileged','goal'])
        actor = MLPModel(obs,groups,'actor',2,hidden_dims=[8],obs_normalization=True,distribution_cfg={
            'class_name':'rsl_rl.modules:GaussianDistribution','init_std':.3})
        critic = MLPModel(obs,groups,'critic',1,hidden_dims=[8],obs_normalization=True)
        storage = RolloutStorage('rl',n,8,obs,[2],'cpu')
        alg = PPO(actor,critic,storage,num_learning_epochs=1,num_mini_batches=1,amp_cfg=c,device='cpu')
        alg._getup_env = types.SimpleNamespace(cfg=types.SimpleNamespace(goal_mode_cfg={},goal_tracking_cfg={}),_getup_assist=Assist())
        with torch.no_grad():
            for p in alg.discriminator.network.parameters():p.zero_()
            alg.discriminator.network[-1].bias.fill_(2.)
        return alg, obs, modes

    def test_standing_birth_does_not_raise_style_curriculum(self):
        alg, obs, modes = self.make_algorithm()
        for birth, expected in ((5, 0), (0, 1)):
            with torch.inference_mode():
                alg.act(obs)
                done = torch.tensor([True, False, False, False])
                alg.process_env_step(obs, torch.zeros(4), done, {
                    'amp_next_state': torch.zeros(4, 175), 'amp_terminal_mask': done,
                    'goal_next_mode': modes, 'goal_task_reward': torch.zeros(4),
                    'getup_progress': dict(birth_types=torch.tensor([birth, 1, 2, 3]),
                        zero_assist_episode=torch.ones(4, dtype=torch.bool),
                        succeeded=torch.ones(4, dtype=torch.bool),
                        stable_at_end=torch.ones(4, dtype=torch.bool)),
                })
            self.assertEqual(len(alg.style_weight_curriculum.records), expected)

    def test_rollout_mix_modes_curriculum_update_and_resume(self):
        alg, obs, modes = self.make_algorithm()
        saw_unbounded = False
        for step in range(8):
            old = modes.clone()
            with torch.inference_mode():
                alg.act(obs)
                following = modes.clone()
                if step == 1:following[0]=1
                done = torch.zeros(4,dtype=torch.bool)
                if step == 5:done[1]=True
                extras = {'amp_next_state':torch.zeros(4,175),'amp_terminal_mask':done,
                          'goal_next_mode':following,'goal_task_reward':torch.full((4,),.01),
                          'getup_progress':dict(birth_types=torch.tensor([0,1,2,3]),
                            zero_assist_episode=torch.ones(4,dtype=torch.bool),
                            succeeded=torch.ones(4,dtype=torch.bool),stable_at_end=torch.ones(4,dtype=torch.bool))}
                modes = following.clone()
                modes[done]=0  # next observation is reset; transition goal remains terminal.
                obs = obs.clone();obs['goal'][:,:3]=torch.nn.functional.one_hot(modes,3).float()
                alg.process_env_step(obs,torch.full((4,),.007),done,extras)
            # Recover exactly the reward actually committed to real PPO storage.
            committed = alg.storage.rewards[step,:,0]
            valid = (alg.mode_history == following[:,None]).all(-1) & (alg.history.counts >= 5)
            # done windows can be valid before history.clear; use earlier mask below.
            if not done.any():
                style = mapping(torch.full((4,),2.),'softplus') * valid
                expected = torch.tensor([3.,7.,7.])[old]*.01 + 2.*torch.tensor([1.,.5,.5])[old]*style*.02 - .003
                torch.testing.assert_close(committed,expected)
                saw_unbounded |= bool((style>1).any())
            if step == 1:self.assertEqual(int(alg.buffers[0].size),0)  # no full/cross-mode windows
        self.assertTrue(saw_unbounded)
        self.assertEqual(len(alg.style_weight_curriculum.records),1)
        actor_before = [p.detach().clone() for p in alg.actor.parameters()]
        disc_before = [p.detach().clone() for p in alg.discriminator.parameters()]
        with torch.inference_mode():alg.compute_returns(obs)
        logs = alg.update()
        self.assertEqual(logs['amp/style_weight'],2.)
        self.assertEqual(alg.style_weight_curriculum.weight,3.)
        self.assertNotIn('amp/style_weight_next', logs)
        self.assertAlmostEqual(alg.tensorboard_metrics['recovery_fraction'] + alg.tensorboard_metrics['standing_fraction'] + alg.tensorboard_metrics['balance_recovery_fraction'], 1.)
        self.assertGreater(alg.tensorboard_metrics['switch_fraction_per_step'], 0.)
        self.assertGreater(logs['amp/discriminator_updates'],0.)
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(actor_before,alg.actor.parameters())))
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(disc_before,alg.discriminator.parameters())))
        saved = deepcopy(alg.save())
        alg.style_weight_curriculum.weight=2.
        alg.load(saved)
        self.assertEqual(alg.style_weight_curriculum.weight,3.)
        self.assertTrue(all(b.size==0 for b in alg.buffers))
        missing=deepcopy(saved);del missing['goal_amp_v1']['weight_curriculum']
        with self.assertRaisesRegex(ValueError,'curriculum'):alg.load(missing)

    def test_goal_passthrough_physical_normalization_and_export(self):
        import io
        obs = TensorDict({
            'policy': torch.tensor([[1.,2.],[3.,4.],[5.,6.],[7.,8.]]),
            'goal': torch.zeros(4,6),
            'privileged': torch.tensor([[2.],[4.],[6.],[8.]]),
        }, batch_size=[4])
        # Deliberately put goal in the middle; do not rely on trailing dimensions.
        model = MLPModel(obs, {'actor':['policy','goal','privileged']}, 'actor',
                         2, hidden_dims=[8], obs_normalization=True)
        model.update_normalization(obs)
        changed = obs.clone()
        changed['goal'][:] = torch.tensor([0.,1.,0.,.4,.5,1.])
        joined = torch.cat([changed[name] for name in model.obs_groups],-1)
        normalized = model.obs_normalizer(joined)
        torch.testing.assert_close(normalized[:,2:8],changed['goal'],rtol=0,atol=0)
        self.assertLess(float(normalized[:,0].mean().abs()),1e-6)
        self.assertFalse(torch.equal(normalized[:,:2],changed['policy']))
        self.assertEqual(model.obs_normalizer.physical._mean.numel(),3)
        model.update_normalization(changed)
        torch.testing.assert_close(model.obs_normalizer(joined)[:,2:8],changed['goal'],rtol=0,atol=0)
        model.eval()
        expected = model(changed)
        scripted = torch.jit.script(model.as_jit())
        buffer = io.BytesIO(); torch.jit.save(scripted,buffer);buffer.seek(0)
        torch.testing.assert_close(torch.jit.load(buffer)(joined),expected)
        torch.testing.assert_close(model.as_onnx(False)(joined),expected)

    def test_legacy_normalization_checkpoint_rejected(self):
        alg, _, _ = self.make_algorithm()
        saved=alg.save()
        del saved['goal_amp_v1']['observation_normalization_version']
        with self.assertRaisesRegex(ValueError,'legacy goal normalization'):
            alg.load(saved)

    def test_mapping_can_be_changed_without_local_normalization(self):
        scores=torch.tensor([-2.,-1.,0.,1.,2.])
        torch.testing.assert_close(mapping(scores,'softplus'),torch.nn.functional.softplus(scores))
        self.assertGreater(mapping(scores,'softplus')[-1].item(),1.)
        alg,obs,modes=self.make_algorithm('lsgan')
        for step in range(4):
            with torch.inference_mode():
                alg.act(obs)
                alg.process_env_step(obs,torch.full((4,),.007),torch.zeros(4,dtype=torch.bool),{
                    'amp_next_state':torch.zeros(4,175),'amp_terminal_mask':torch.zeros(4,dtype=torch.bool),
                    'goal_next_mode':modes,'goal_task_reward':torch.full((4,),.01),
                    'getup_progress':dict(birth_types=torch.full((4,),2),zero_assist_episode=torch.ones(4,dtype=torch.bool))})
        self.assertEqual(len(alg.style_weight_curriculum.records),0)
        expected=torch.tensor([3.,7.,7.,7.])*.01 + 2.*torch.tensor([1.,.5,.5,.5])*.75*.02-.003
        torch.testing.assert_close(alg.storage.rewards[3,:,0],expected)

    def test_knee_gate_optional_but_other_conditions_still_apply(self):
        tree=ast.parse((TASK/'mdp/getup/getup.py').read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GetUpSuccess')
        class Term:
            def __init__(self,cfg,env):pass
        ns=dict(torch=torch,math=math,ManagerTermBase=Term,SceneEntityCfg=types.SimpleNamespace,
                ground_contact_force=lambda env,cfg:env.foot_force)
        exec(compile(ast.Module(body=[cls],type_ignores=[]),'<GetUpSuccess>','exec'),ns)
        w=lambda x:types.SimpleNamespace(torch=x)
        robot=types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=w(torch.tensor([[0.,0.,.64]])),
            projected_gravity_b=w(torch.tensor([[0.,0.,-1.]])),root_lin_vel_w=w(torch.zeros(1,3)),
            root_ang_vel_w=w(torch.zeros(1,3)),joint_pos=w(torch.tensor([[2.,2.]]))))
        scene={'robot':robot}
        class Scene(dict):env_origins=torch.zeros(1,3)
        env=types.SimpleNamespace(num_envs=1,device='cpu',step_dt=.02,scene=Scene(scene),
                                  episode_length_buf=torch.tensor([1]),foot_force=torch.tensor([20.]))
        params=dict(minimum_height=.5,maximum_tilt=.35,maximum_linear_speed=.2,maximum_angular_speed=.5,
                    maximum_knee_angle=None,hold_time=.04,force_threshold=5.,
                    asset_cfg=types.SimpleNamespace(name='robot',joint_ids=[0,1]),ground_sensor_cfgs=(None,None))
        term=ns['GetUpSuccess'](None,env)
        self.assertFalse(term(env,**params).item());env.episode_length_buf+=1
        self.assertTrue(term(env,**params).item())
        term.reset();params['maximum_knee_angle']=1.5;env.episode_length_buf+=1
        self.assertFalse(term(env,**params).item())
        params['maximum_knee_angle']=None;env.foot_force.zero_();env.episode_length_buf+=1
        self.assertFalse(term(env,**params).item())

if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
