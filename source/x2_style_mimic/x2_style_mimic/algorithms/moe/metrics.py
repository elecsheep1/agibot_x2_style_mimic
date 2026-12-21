"""MoE 诊断。所有统计均脱离反向传播，不改变训练采样或目标。"""
import torch


def _norm(tensors):
    return torch.linalg.vector_norm(torch.stack([x.detach().norm() for x in tensors]))


class MoEMetrics:
    """记录各模块裁剪后的梯度均值和一轮 PPO 的净参数变化。"""

    @torch.no_grad()
    def __init__(self, actor):
        self.groups = {
            name.removesuffix("_head"): tuple(module.parameters())
            for name, module in actor.mlp.named_children()
        }
        self.start = {name: [p.clone() for p in group] for name, group in self.groups.items()}
        self.sums = {}

    @torch.no_grad()
    def record(self, gate_loss):
        values = {"gate_loss": gate_loss.detach()}
        for name, group in self.groups.items():
            values["grad_norm_" + name] = _norm(p.grad for p in group if p.grad is not None)
        for key, value in values.items():
            self.sums[key] = self.sums.get(key, 0.0) + value

    @torch.no_grad()
    def finish(self, updates, coef):
        values = {key: v / updates for key, v in self.sums.items()}
        values["gate_loss_weighted"] = values["gate_loss"] * coef
        for name, group in self.groups.items():
            values["update_norm_" + name] = _norm(
                p - old for p, old in zip(group, self.start[name], strict=True)
            )
        return dict(zip(values, torch.stack(list(values.values())).tolist(), strict=True))


@torch.no_grad()
def routing_metrics(actor, storage, threshold, symmetry):
    """更新前按动作发出时的模式统计。跨模式保留，跨回合差分排除。"""
    obs = storage.observations
    steps, n = obs.batch_size
    x = actor.get_latent(obs)
    g, alpha, recovery, standing, walk = actor.mlp.components(x)
    g, alpha = g.squeeze(-1), alpha.squeeze(-1)
    modes = obs["goal"][..., :3].argmax(-1)
    moving = obs["velocity_command"].norm(dim=-1) >= threshold
    loco = modes == 1
    p = g.clamp(1e-6, 1.0 - 1e-6)
    values = {
        "gate_mean": g.mean(),
        "gate_std": g.std(unbiased=False),
        "gate_entropy": -(p * p.log() + (1 - p) * (1 - p).log()).mean(),
        "weight_recovery": (1 - g).mean(),
        "weight_standing": (g * (1 - alpha)).mean(),
        "weight_walk": (g * alpha).mean(),
        "action_diff_recovery_standing": (recovery - standing).abs().mean(),
        "action_diff_recovery_walk": (recovery - walk).abs().mean(),
        "action_diff_standing_walk": (standing - walk).abs().mean(),
    }
    # 每行取 29 个关节的平均标准差，和终端显示的融合后探索幅度区分开。
    log_std = getattr(actor.distribution, "log_std_param", None)
    if log_std is not None and log_std.ndim == 2:
        for name, std in zip(("recovery", "standing", "walk"), log_std.exp().mean(-1), strict=True):
            values["std_" + name] = std
    counts = {}
    def masked(key, value, mask):
        counts[key] = mask.sum()
        values[key] = (value * mask).sum() / counts[key].clamp_min(1)

    for name, mask in (("recovery", modes == 0), ("standing", loco & ~moving),
                       ("walk", loco & moving), ("balance", modes == 2)):
        masked(name + "_gate", g, mask)
        values[name + "_count"] = counts[name + "_gate"]
    correct = ((g >= 0.5) == loco).float()
    masked("loco_recall", correct, loco)
    masked("non_loco_recall", correct, ~loco)

    done = storage.dones[..., 0].bool()
    valid = ~done[:-1]
    diff = g.diff(dim=0)
    masked("gate_rate", diff.abs(), valid)
    masked("gate_second_difference", diff.diff(dim=0).abs(), valid[:-1] & valid[1:])
    switch = valid & (modes[:-1] != modes[1:])
    masked("switch_gate_delta", diff.abs(), switch)
    mean = (1 - g[..., None]) * recovery + g[..., None] * (
        (1 - alpha[..., None]) * standing + alpha[..., None] * walk
    )
    masked("switch_action_delta", mean.diff(dim=0).abs().mean(-1), switch)
    if steps % 2 == 0:
        # 50 Hz 控制下，完整连续窗口的 Nyquist 分量峰峰值。
        pp = (g[::2] - g[1::2]).mean(0).abs()
        masked("gate_25hz_pp", pp, valid.all(0))

    if symmetry:
        # 对首个控制步的所有环境做一次镜像比较，不增加随机抽样。
        aug, _ = symmetry["data_augmentation_func"](env=symmetry["_env"], obs=obs[0])
        mirrored = actor.mlp.gate(actor.mlp.encoder(actor.get_latent(aug)[n:])).sigmoid()
        values["gate_mirror_error"] = (g[0] - mirrored.squeeze(-1)).abs().mean()

    # 无样本的统计不报零。合并拷回，避免每个指标单独同步 GPU。
    for key, count in counts.items():
        values[key] = torch.where(count > 0, values[key], torch.nan)
    values["gate_balanced_accuracy"] = (values["loco_recall"] + values["non_loco_recall"]) / 2
    return {k: v for k, v in zip(values, torch.stack(list(values.values())).tolist(), strict=True)
            if v == v}
