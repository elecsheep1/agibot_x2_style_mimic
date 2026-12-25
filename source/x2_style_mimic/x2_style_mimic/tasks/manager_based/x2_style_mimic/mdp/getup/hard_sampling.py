"""Recovery 出生课程。只改变 reset 分布，不修改参考库、AMP 或专项环境配额。"""
from collections import deque
from copy import deepcopy

import numpy as np
import torch

from .getup_births import GETUP_BIRTH_NAMES


def _bounded_mix(base, histories, mix, cfg, parent_ratio=1.0):
    """在已经积累足够样本的组内重分配；同时约束条件概率和联合概率。"""
    ready = np.array([len(row) >= cfg["min_episodes"] for row in histories]) & (base > 0)
    if ready.sum() < 2 or not mix:
        return base.copy()
    weights = base[ready]
    failure = np.array([1.0 - np.mean(histories[i]) for i in np.flatnonzero(ready)])
    difficulty = (cfg["epsilon"] + failure) ** cfg["difficulty_power"]
    factors = (1 - mix) + mix * difficulty / np.average(difficulty, weights=weights)

    # 子层的倍率 r 必须同时满足 lower <= r 和 lower <= parent_ratio * r。
    low = cfg["min_weight_ratio"] / min(1.0, parent_ratio)
    high = cfg["max_weight_ratio"] / max(1.0, parent_ratio)
    # 直接 clip 后再归一化会再次越界。用二分求满足原总质量的缩放系数。
    left, right = 0., high / factors.min()
    for _ in range(55):
        mid = (left + right) / 2
        if weights @ np.clip(factors * mid, low, high) < weights.sum():
            left = mid
        else:
            right = mid
    result = base.copy()
    result[ready] = weights * np.clip(factors * right, low, high)
    return result


class RecoverySampler:
    """行表示出生类型，前三行按实际动作编号细分，其他类型仅使用第 0 列。"""

    def __init__(self, cfg, probabilities, dataset, bank):
        self.cfg = c = deepcopy(cfg)
        if not (0 < c["min_weight_ratio"] <= 1 <= c["max_weight_ratio"]
                and 0 <= c["activation_success_rate"] <= 1
                and 0 <= c["birth_mix_ratio"] <= 1 and 0 <= c["motion_mix_ratio"] <= 1
                and 0 < c["ema_alpha"] <= 1 and 0 < c["epsilon"] <= 1
                and 0 < c["difficulty_power"] <= 10
                and 1 <= c["min_episodes"] <= c["window_size"] and c["update_interval"] >= 1):
            raise ValueError("Recovery 困难采样参数无效")
        self.device = dataset.weights.device
        self.names = [p.name for p in dataset.paths]
        motion = dataset.weights.detach().double().cpu().numpy()
        motion /= motion.sum()
        self.types = [i for i in GETUP_BIRTH_NAMES if i < len(probabilities) and probabilities[i]]
        self.base = np.zeros((len(probabilities), len(motion)))
        for i in self.types:
            if i < 3:
                self.base[i] = motion
            else:
                self.base[i, 0] = 1.
            self.base[i] *= probabilities[i]
        if 1 in self.types:
            # 近邻库缺失的动作原本会回退到全库均匀抽行。按真实落到的 motion_id 计算基准。
            counts = np.array([bank.near_rows[j].numel() for j in range(len(motion))])
            if counts.sum() == 0:
                raise ValueError("扰动首帧库缺少可训练状态")
            missing = counts == 0
            self.base[1] += self.base[1, missing].sum() * counts / counts.sum()
            self.base[1, missing] = 0.
        self.base /= self.base.sum()
        self.base_types = self.base.sum(axis=1)
        self.joint = self.base.copy()
        self.iteration = 0
        self.active = False
        self.pending = []
        # 实际出生频数另计，避免用完成数近似短回合和长回合的采样分布。
        with torch.inference_mode(False):
            self.starts = torch.zeros(len(probabilities), dtype=torch.long, device=self.device)
        self.history = {i: deque(maxlen=c["window_size"]) for i in self.types}
        self.detail = {(i, j): deque(maxlen=c["window_size"])
                       for i in self.types if i < 3 for j in range(len(motion))}
        self._publish()

    def _publish(self):
        c = self.cfg
        if (not np.isfinite(self.joint).all() or not np.isclose(self.joint.sum(), 1., atol=1e-10, rtol=0)
                or (self.joint < self.base * c["min_weight_ratio"] - 1e-12).any()
                or (self.joint > self.base * c["max_weight_ratio"] + 1e-12).any()
                or (self.joint[self.base == 0] != 0).any()):
            raise ValueError("Recovery 联合概率越界")
        self.weights = torch.tensor(self.joint.sum(axis=1), device=self.device)
        motion = self.joint[:3].copy()
        motion[motion.sum(axis=1) == 0, 0] = 1.
        self.motion_weights = torch.tensor(motion, device=self.device)

    def sample_motions(self, births):
        # 三种条件分布分别抽样。非参考分支的占位动作随后由状态库覆盖。
        ids = torch.multinomial(self.motion_weights, len(births), replacement=True)
        return ids[births.clamp_max(2), torch.arange(len(births), device=births.device)]

    def count_births(self, birth):
        self.starts.scatter_add_(0, birth, torch.ones_like(birth))

    def record(self, birth, motion, success, force):
        # 在 reset 覆盖旧状态之前保存；每次 PPO 更新只批量传回 CPU 一次。
        self.pending.append(torch.stack((birth, motion, success.long(), (force == 0).long()), 1))

    def _collect(self):
        if not self.pending:
            return
        data = torch.cat(self.pending).cpu().numpy()
        self.pending.clear()
        for i in self.types:
            rows = data[data[:, 0] == i]
            if not len(rows):
                continue
            if i < 3:
                ids = rows[:, 1]
                if (ids < 0).any() or (ids >= self.base.shape[1]).any() or (self.base[i, ids] == 0).any():
                    raise ValueError("出生动作编号与采样分布不匹配")
            if self.cfg["zero_force_only"]:
                rows = rows[rows[:, 3] == 1]
            self.history[i].extend(rows[:, 2].tolist())
            if i < 3:
                for j in np.unique(rows[:, 1]):
                    self.detail[i, j].extend(rows[rows[:, 1] == j, 2].tolist())

    def advance(self):
        self._collect()
        self.iteration += 1
        c = self.cfg
        if self.iteration % c["update_interval"]:
            return {}
        # 固定基准加权，避免某一类重置频繁或采样比例变化影响启动门槛。
        ready = all(len(h) >= c["min_episodes"] for h in self.history.values())
        metrics = {}
        if ready:
            rate = sum(self.base_types[i] * np.mean(h) for i, h in self.history.items())
            metrics["base_success"] = float(rate)
            self.active |= bool(rate >= c["activation_success_rate"])
        if self.active:
            histories = [self.history.get(i, ()) for i in range(len(self.base))]
            birth = _bounded_mix(self.base_types, histories, c["birth_mix_ratio"], c)
            target = np.zeros_like(self.base)
            for i in self.types:
                conditional = self.base[i] / self.base_types[i]
                if i < 3:
                    rows = [self.detail[i, j] for j in range(self.base.shape[1])]
                    conditional = _bounded_mix(conditional, rows, c["motion_mix_ratio"], c,
                                               birth[i] / self.base_types[i])
                target[i] = birth[i] * conditional
            # 联合概率的凸组合仍满足上下限。不要分别平滑两层后再相乘。
            self.joint += c["ema_alpha"] * (target - self.joint)
            self._publish()
        metrics["active"] = float(self.active)
        starts = self.starts.cpu().numpy()
        count = starts[self.types].sum()
        for i, h in self.history.items():
            label = GETUP_BIRTH_NAMES[i]
            metrics[label + "/probability"] = float(self.joint[i].sum())
            if count:
                metrics[label + "/sample_fraction"] = float(starts[i] / count)
            if h:
                metrics[label + "/success"] = float(np.mean(h))
            if i < 3:
                for j in np.flatnonzero(self.base[i]):
                    key = f"{label}/motion_{j:02d}"
                    metrics[key + "/joint_ratio"] = float(self.joint[i, j] / self.base[i, j])
                    if self.detail[i, j]:
                        metrics[key + "/success"] = float(np.mean(self.detail[i, j]))
        self.starts.zero_()
        return {"hard_sampling/" + k: v for k, v in metrics.items()}

    def state_dict(self):
        self._collect()
        return dict(version=1, cfg=deepcopy(self.cfg), names=self.names.copy(), base=self.base.tolist(),
                    iteration=self.iteration, active=self.active, joint=self.joint.tolist(),
                    starts=self.starts.tolist(), history={i: list(h) for i, h in self.history.items()},
                    detail={k: list(h) for k, h in self.detail.items()})

    def load_state_dict(self, state):
        if (state["version"] != 1 or state["cfg"] != self.cfg or state["names"] != self.names
                or not np.allclose(state["base"], self.base, rtol=1e-7, atol=1e-12)):
            raise ValueError("Recovery 困难采样配置或动作分布与 checkpoint 不一致")
        for key, dest in (("history", self.history), ("detail", self.detail)):
            if state[key].keys() != dest.keys():
                raise ValueError("Recovery 统计窗口不匹配")
            for k, row in dest.items():
                row.clear()
                row.extend(state[key][k])
        self.iteration = state["iteration"]
        self.active = state["active"]
        self.starts.copy_(self.starts.new_tensor(state["starts"]))
        self.joint[:] = state["joint"]
        self.pending.clear()
        self._publish()
