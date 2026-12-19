"""V140 共享编码器、起身保护专家和两个直立运动专家。"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from ..amp.goal_model import GoalMLPModel
from ...utils.command_gate import COMMAND_GATE_START, COMMAND_GATE_END, walk_weight


class HierarchicalMoENetwork(nn.Module):
    """部署端只需传入归一化的身体观测和原尺度的三维速度指令。"""

    def __init__(self, hidden_dims, gate_width, command_gate_start, command_gate_end):
        super().__init__()
        if not 0 <= command_gate_start < command_gate_end < math.inf:
            raise ValueError("Command Gate 阈值应满足 0 <= start < end")
        first, shared, expert = hidden_dims
        self.start = float(command_gate_start)
        self.end = float(command_gate_end)

        self.encoder = nn.Sequential(
            nn.Linear(468, first), nn.ELU(),
            nn.Linear(first, shared), nn.ELU(),
        )

        def build_expert():
            return nn.Sequential(
                nn.Linear(shared, expert), nn.ELU(),
                nn.Linear(expert, 29),
            )

        self.recovery_head = build_expert()
        self.standing_head = build_expert()
        self.walk_head = build_expert()
        self.gate = nn.Sequential(
            nn.Linear(shared, gate_width), nn.ELU(),
            nn.Linear(gate_width, 1),
        )
        nn.init.normal_(self.gate[-1].weight, std=0.01)
        nn.init.zeros_(self.gate[-1].bias)

    def command_gate(self, command: torch.Tensor) -> torch.Tensor:
        # 与 AMP 和速度跟踪的分类共用 (vx, vy, yaw_rate) 范数，正反转权重相同。
        return walk_weight(command, self.start, self.end)

    def components(self, x: torch.Tensor):
        features = self.encoder(x)
        g = self.gate(features).sigmoid()
        alpha = self.command_gate(x[..., -3:])
        return (
            g, alpha,
            self.recovery_head(features),
            self.standing_head(features),
            self.walk_head(features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, alpha, recovery, standing, walk = self.components(x)
        locomotion = (1.0 - alpha) * standing + alpha * walk
        return (1.0 - g) * recovery + g * locomotion


class HierarchicalMoEActor(GoalMLPModel):
    """沿用 RSL-RL 归一化、单个高斯分布和导出器，专家只生成动作均值。"""

    def __init__(self, obs, obs_groups, obs_set, output_dim, *, hidden_dims=(512, 256, 128),
                 gate_width=64, command_gate_start=COMMAND_GATE_START, command_gate_end=COMMAND_GATE_END,
                 activation="elu", **kwargs):
        if (obs_set != "actor" or list(obs_groups[obs_set]) != ["policy", "velocity_command"]
                or obs["policy"].shape[-1] != 465 or obs["velocity_command"].shape[-1] != 3
                or output_dim != 29 or activation != "elu"):
            raise ValueError("V140 MoE 要求 policy(465) + velocity_command(3) → 29，激活为 ELU")
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims=hidden_dims,
                         activation=activation, **kwargs)
        self.mlp = HierarchicalMoENetwork(hidden_dims, gate_width, command_gate_start, command_gate_end)
        self.architecture = dict(
            type="hierarchical_moe_v1", hidden_dims=list(hidden_dims), gate_width=gate_width,
            command_gate_start=command_gate_start, command_gate_end=command_gate_end,
        )

    def gate_loss(self, obs, detach_encoder=True):
        # 仅辅助 BCE 切断编码器梯度。PPO、镜像、平滑损失均使用正常的融合前向。
        with torch.set_grad_enabled(not detach_encoder and torch.is_grad_enabled()):
            features = self.mlp.encoder(self.get_latent(obs))
        logits = self.mlp.gate(features).squeeze(-1)
        # 三态 one-hot 为 Recovery / Locomotion / BalanceRecovery。
        return F.binary_cross_entropy_with_logits(logits, obs["goal"][..., 1])
