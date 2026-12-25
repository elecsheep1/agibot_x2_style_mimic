"""AMP 判别器分数到风格奖励的映射。"""

import math

import torch
import torch.nn.functional as F


def fixed_style_settings(settings):
    """兼容已关闭动态权重的历史配置，不静默改变动态训练的续训语义。"""
    settings = settings.copy()
    if settings.pop("weight_curriculum", {}).get("enabled", False):
        raise ValueError("历史动态 AMP 权重需要先迁移为固定权重")
    weight = float(settings["style_reward_weight"])
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("AMP 固定权重必须是非负有限数")
    settings["style_reward_weight"] = weight
    return settings


def style_reward_from_score(
    score: torch.Tensor,
    mapping: str = "lsgan",
) -> torch.Tensor:
    if mapping == "lsgan":
        return (
            1.0 - 0.25 * (score - 1.0).square()
        ).clamp(0.0, 1.0)

    if mapping == "softplus":
        return F.softplus(score)

    raise ValueError(
        f"不支持的 AMP 奖励映射：{mapping}"
    )
