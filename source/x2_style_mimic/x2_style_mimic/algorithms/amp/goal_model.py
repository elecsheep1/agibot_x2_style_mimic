"""MLP models that normalize physical observations but pass goal features unchanged."""
import torch
from torch import nn
from rsl_rl.models import MLPModel
from rsl_rl.modules import EmpiricalNormalization


class GoalPassthroughNormalization(nn.Module):
    """Empirical statistics cover only non-goal columns, including at export."""

    def __init__(self, width, goal_columns):
        super().__init__()
        goals = set(goal_columns)
        if not goals or any(i < 0 or i >= width for i in goals):
            raise ValueError("Expected nonempty goal columns within observation dimensions")
        columns = [i for i in range(width) if i not in goals]
        if not columns:
            raise ValueError("Expected physical observations in addition to goal")
        self.register_buffer("physical_columns", torch.tensor(columns, dtype=torch.long))
        self.physical = EmpiricalNormalization(len(columns))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.physical(x.index_select(-1, self.physical_columns))
        return x.index_copy(-1, self.physical_columns, normalized)

    @torch.jit.unused
    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        # PPO collects rollouts under inference_mode. Keep statistics as normal
        # tensors so subsequent checkpoint loading can update their buffers.
        with torch.inference_mode(False):
            self.physical.update(x.index_select(-1, self.physical_columns))


class GoalMLPModel(MLPModel):
    """Use the same MLP/distribution with a group-aware observation normalizer."""

    def __init__(self, obs, obs_groups, obs_set, output_dim, **kwargs):
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
        if not {"goal", "velocity_command"}.intersection(self.obs_groups):
            raise ValueError("GoalMLPModel requires goal or velocity_command")
        if self.obs_normalization:
            columns = []
            offset = 0
            for name in self.obs_groups:
                width = obs[name].shape[-1]
                if name in ("goal", "velocity_command", "specialist_context"):
                    columns.extend(range(offset, offset + width))
                offset += width
            self.obs_normalizer = GoalPassthroughNormalization(self.obs_dim, columns)
