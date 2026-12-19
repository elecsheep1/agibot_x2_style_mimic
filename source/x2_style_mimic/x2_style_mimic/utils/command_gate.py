"""Actor 与任务奖励共用的指令过渡区，输入为未归一化的 vx、vy、yaw_rate。"""
import torch

COMMAND_GATE_START = 0.10
COMMAND_GATE_END = 0.40


def walk_weight(command: torch.Tensor, start: float, end: float) -> torch.Tensor:
    strength = torch.linalg.vector_norm(command, dim=-1, keepdim=True)
    x = ((strength - start) / (end - start)).clamp(0.0, 1.0)
    return x.square() * (3.0 - 2.0 * x)
