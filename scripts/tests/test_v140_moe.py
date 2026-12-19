"""V140 三专家路由、训练监督与旧模型兼容测试。"""
import unittest

import torch
from tensordict import TensorDict

from scripts.common.replay_cfg import select_actor
from x2_style_mimic.algorithms.moe.moe_actor import HierarchicalMoEActor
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
        self.actor = HierarchicalMoEActor(self.obs, self.cfg.obs_groups, "actor", 29,
                                          obs_normalization=True)
        self.actor.update_normalization(self.obs)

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
        for width in (465, 468):
            cfg = X2V140MultiMotionAMPRunnerCfg()
            old = {f"mlp.{2*i}.weight": torch.empty(out_dim, in_dim)
                   for i, (out_dim, in_dim) in enumerate([(256, width), (256, 256), (128, 256)])}
            self.assertEqual(select_actor(cfg, old), width)
            self.assertNotIn("gate_width", cfg.to_dict()["actor"])
            self.assertEqual(cfg.actor.hidden_dims, [256, 256, 128])
