"""V140 三专家路由、训练监督与旧模型兼容测试。"""
import unittest

import torch
from tensordict import TensorDict

from scripts.common.replay_cfg import select_actor
from x2_style_mimic.algorithms.moe.moe_actor import ExpertGaussianDistribution, HierarchicalMoEActor
from x2_style_mimic.tasks.manager_based.x2_style_mimic.agents.x2_v140_amp_cfg import X2V140MultiMotionAMPRunnerCfg


class MoETests(unittest.TestCase):
    def setUp(self):
        self.cfg = X2V140MultiMotionAMPRunnerCfg()
        self.obs = TensorDict({
            "policy": torch.randn(6, 465),
            "velocity_command": torch.tensor([
                [0., 0., 0.], [0., 0., .25], [0., 0., -.25],
                [.4, 0., 0.], [0., -.6, 0.], [.15, 0., .2],
            ]),
            "goal": torch.eye(3).repeat(2, 1),
        }, [6])
        self.actor = self.build_actor(self.cfg)
        self.actor.update_normalization(self.obs)

    def build_actor(self, cfg):
        return HierarchicalMoEActor(
            self.obs, cfg.obs_groups, "actor", 29, obs_normalization=True,
            distribution_cfg=cfg.to_dict()["actor"]["distribution_cfg"],
        )

    def test_expert_initialization_and_restore(self):
        dist = self.actor.distribution
        torch.testing.assert_close(dist.log_std_param.exp(), torch.ones(3, 29))
        # 单独验证不同专家标准差的方差混合，不依赖训练默认值。
        dist = ExpertGaussianDistribution(29, init_std=(1., .6, 1.))
        expected = torch.tensor([1., .6, 1.])[:, None].expand(3, 29)
        torch.testing.assert_close(dist.log_std_param.exp(), expected)
        # 纯起身、纯站立、纯行走和零速半权重交接。
        g = torch.tensor([[0.], [1.], [1.], [.5]])
        alpha = torch.tensor([[0.], [0.], [1.], [0.]])
        dist.update((torch.zeros(4, 29), g, alpha))
        effective = torch.tensor([1., .6, 1., .68**.5])
        torch.testing.assert_close(dist.std, effective[:, None].expand(4, 29))
        # 保存的探索参数优先于初始化配置。
        prior = ExpertGaussianDistribution(29, init_std=.8)
        dist.load_state_dict(prior.state_dict(), strict=True)
        torch.testing.assert_close(dist.log_std_param.exp(), torch.full((3, 29), .8))
        for invalid in ((1., .6), (1., 0., 1.), (1., float("inf"), 1.), (1., float("nan"), 1.)):
            with self.assertRaises(ValueError):
                ExpertGaussianDistribution(29, init_std=invalid)

    def test_expert_variance_and_ppo(self):
        actor = self.actor
        actions = actor(self.obs, stochastic_output=True)
        old = actor.output_distribution_params
        g, a, *_ = actor.mlp.components(actor.get_latent(self.obs))
        initial_std = torch.ones_like(g)
        torch.testing.assert_close(old[1], initial_std.expand_as(actions))
        torch.testing.assert_close(old[0], actor(self.obs))
        log_std = actor.distribution.log_std_param
        self.assertEqual(log_std.shape, (3, 29))
        scales = torch.linspace(.1, .97, 87).view(3, 29)
        with torch.no_grad():
            log_std.copy_(scales.log())
        actor(self.obs, stochastic_output=True)
        expected = ((1 - g) * scales[0]**2
                    + g * ((1 - a) * scales[1]**2 + a * scales[2]**2)).sqrt()
        torch.testing.assert_close(actor.output_std, expected)
        torch.testing.assert_close(actor.output_mean, old[0])
        dist = torch.distributions.Normal(old[0], expected)
        torch.testing.assert_close(actor.get_output_log_prob(actions), dist.log_prob(actions).sum(-1))
        torch.testing.assert_close(actor.output_entropy, dist.entropy().sum(-1))
        kl = actor.get_kl_divergence(old, actor.output_distribution_params)
        self.assertTrue((kl > 0).all() and torch.isfinite(kl).all())
        actor.output_entropy.sum().backward()
        self.assertTrue((log_std.grad.abs().sum(-1) > 0).all())
        self.assertTrue(all(p.grad is None for p in actor.mlp.parameters()))

    def test_exploration_gradient_routing(self):
        actor = self.actor
        for i, inactive in ((0, 2), (3, 1)):
            actor.zero_grad()
            actor(self.obs[i:i+1], stochastic_output=True)
            loss = -actor.get_output_log_prob(actor.output_mean.detach() + .5).sum()
            loss.backward()
            norms = actor.distribution.log_std_param.grad.abs().sum(-1)
            self.assertEqual(norms[inactive].item(), 0)
            self.assertEqual((norms > 0).sum().item(), 2)
            self.assertGreater(actor.mlp.gate[-1].weight.grad.norm().item(), 0)

    def test_command_and_fusion(self):
        x = self.actor.get_latent(self.obs)
        torch.testing.assert_close(x[:, -3:], self.obs["velocity_command"])
        g, a, recovery, stand, walk = self.actor.mlp.components(x)
        torch.testing.assert_close(a[:, 0], torch.tensor([0., .5, .5, 1., 1., .5]))
        weights = torch.cat([1 - g, g * (1 - a), g * a], dim=1)
        torch.testing.assert_close(weights.sum(-1), torch.ones(6))
        expected = (weights.unsqueeze(-1) * torch.stack([recovery, stand, walk], 1)).sum(1)
        self.obs["goal"].zero_()
        torch.testing.assert_close(self.actor(self.obs), expected)

    def test_gate_supervision(self):
        self.actor.gate_loss(self.obs).backward()
        for name, p in self.actor.named_parameters():
            self.assertEqual(p.grad is not None, name.startswith("mlp.gate."), name)

    def test_policy_gradients(self):
        for i, active, inactive in ((0, "standing_head", "walk_head"), (3, "walk_head", "standing_head")):
            self.actor.zero_grad()
            self.actor(self.obs)[i].square().sum().backward()
            for key in ("encoder", "gate", "recovery_head", active, inactive):
                norm = getattr(self.actor.mlp, key)[0].weight.grad.norm()
                self.assertEqual(norm.item() > 0, key != inactive, key)

    def test_checkpoint_selection(self):
        state = self.actor.state_dict()
        with self.assertRaises(ValueError):
            select_actor(self.cfg, state)
        arch = dict(self.actor.architecture, command_gate_end=.55)
        self.assertEqual(select_actor(self.cfg, state, arch), 468)
        self.assertEqual(self.cfg.actor.command_gate_end, .55)
        self.assertEqual(arch["type"], "hierarchical_moe_v2")
        self.build_actor(self.cfg).load_state_dict(state, strict=True)
        old_state = dict(state)
        old_state.pop("distribution.log_std_param")
        old_state["distribution.std_param"] = torch.ones(29)
        legacy = X2V140MultiMotionAMPRunnerCfg()
        select_actor(legacy, old_state, dict(self.actor.architecture, type="hierarchical_moe_v1"))
        old_actor = self.build_actor(legacy)
        old_actor.load_state_dict(old_state, strict=True)
        torch.testing.assert_close(old_actor(self.obs), self.actor(self.obs))
        for width in (465, 468):
            cfg = X2V140MultiMotionAMPRunnerCfg()
            old = {f"mlp.{2*i}.weight": torch.empty(out_dim, in_dim)
                   for i, (out_dim, in_dim) in enumerate([(256, width), (256, 256), (128, 256)])}
            self.assertEqual(select_actor(cfg, old), width)
            self.assertNotIn("gate_width", cfg.to_dict()["actor"])
            self.assertEqual(cfg.actor.hidden_dims, [256, 256, 128])
