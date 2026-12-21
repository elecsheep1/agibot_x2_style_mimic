"""AMP 参考池。仅允许显式指定的起身片段同时用于 Balance。"""
import hashlib
import json
import math
from pathlib import Path

import torch
from ...tasks.manager_based.x2_style_mimic.mdp.motion_dataset import MotionDataset
from ...tasks.manager_based.x2_style_mimic.mdp.amp.amp_process import (
    AMP_JOINT_NAMES, AMP_JOINT_VERSION, align_joint_velocity, name_indices,
)


class PhaseReference:
    MODE_IDS = {"recovery": 0, "standing": 1, "balance_recovery": 2, "walk": 3}

    def __init__(self, cfg, device):
        split = cfg.get("amp_pool_file")
        if cfg.get("multi_head") and not split:
            self.MODE_IDS = {"recovery": 0, "locomotion": 1, "balance_recovery": 2}
        self.cfg = cfg
        self.num_modes = len(cfg.get("task_reward_weights", (1, 1, 1)))
        if split:
            if not cfg.get("multi_head") or self.num_modes != 4:
                raise ValueError("独立站走参考池需要多头 AMP 和四项任务权重")
        self.device = device
        self.steps = int(cfg["num_steps"])
        if self.steps < 2:
            raise ValueError("AMP windows require at least two frames")
        manifest = Path(cfg["manifest_file"])
        entries = json.loads(manifest.read_text())["motions"]
        if split:
            # 使用清单相对路径配对。不要改写供 Walk / Push RSI 使用的原始标签。
            layout = json.loads(Path(split).read_text())
            routes = {}
            for route in ("standing", "walk"):
                for name in layout[route]:
                    if name in routes:
                        raise ValueError(f"重复的站走参考 {name}")
                    routes[name] = route
            if set(routes) != {e["file"] for e in entries if e["mode"] == "locomotion"}:
                raise ValueError("站走分池必须完整覆盖 Locomotion，且不能包含其他状态")
            for entry in entries:
                if entry["mode"] == "locomotion":
                    entry["mode"] = routes[entry["file"]]
        # Fail closed: never silently route unlabelled files by pose or filename.
        for entry in entries:
            if entry.get("mode") not in self.MODE_IDS or self.MODE_IDS[entry["mode"]] >= self.num_modes:
                raise ValueError(
                    f"{entry.get('file')}: invalid or disabled reference mode"
                )
            weight = float(entry.get("weight", 1.0))
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(f"{entry.get('file')}: invalid reference weight")

        self.dataset = MotionDataset(
            cfg["manifest_file"], cfg["robot_joint_names"], cfg["joint_names"],
            device, cfg["step_dt"],
        )
        if cfg.get("amp_joint_version") is not None:
            if cfg["amp_joint_version"] != AMP_JOINT_VERSION:
                raise ValueError("未知关节 AMP 参考版本")
            ids = name_indices(list(cfg["robot_joint_names"]), AMP_JOINT_NAMES)
            for i, clip in enumerate(self.dataset.clips):
                self.dataset.amp_states[i] = torch.cat((
                    self.dataset.amp_states[i], clip["joint_pos"][:, ids], clip["joint_vel"][:, ids],
                ), dim=-1)
        self.pools = [[] for _ in range(self.num_modes)]
        self.report = []
        weights = [[] for _ in range(self.num_modes)]
        digest = hashlib.sha256()
        for path in [manifest, *self.dataset.paths] + ([Path(split)] if split else []):
            blob = path.read_bytes()
            digest.update(len(blob).to_bytes(8, "little"))
            digest.update(blob)
        self.sha256 = digest.hexdigest()

        for index, path in enumerate(self.dataset.paths):
            entry = entries[index]
            mode_name = entry["mode"]
            mode = self.MODE_IDS[mode_name]
            weight = float(entry.get("weight", 1.0))
            count = len(self.dataset.amp_states[index]) - self.steps + 1
            if count <= 0:
                raise ValueError(f"{path.name}: too few frames for AMP windows")
            # 只按清单分池。排除与禁用区间相交的整个窗口，不拼接断点两侧的帧。
            starts = torch.arange(count, dtype=torch.long)
            for lo, hi in entry.get("exclude_frames_inclusive", []):
                if (type(lo) is not int or type(hi) is not int
                        or not 0 <= lo <= hi < count + self.steps - 1):
                    raise ValueError(f"{path.name}: invalid excluded frames [{lo}, {hi}]")
                starts = starts[(starts + self.steps <= lo) | (starts > hi)]
            counts = [0] * self.num_modes
            excluded = count
            if weight > 0.0:
                if not len(starts):
                    raise ValueError(f"{path.name}: no complete windows after exclusion")
                starts = starts.to(device)
                self.pools[mode].append((index, starts))
                weights[mode].append(weight)
                counts[mode] = len(starts)
                excluded = count - len(starts)
            self.report.append(dict(
                file=str(path), mode=mode_name, excluded_windows=excluded,
                recovery_windows=counts[0], **{list(self.MODE_IDS)[1] + "_windows": counts[1]},
                balance_recovery_windows=counts[2], walk_windows=counts[3] if self.num_modes == 4 else 0,
            ))

        if split:
            # 纯摔倒池只用独立文件，兼容旧清单显式借用 Recovery 窗口。
            source = layout.get("balance_source", "mixed")
            if source == "fall_only":
                if "balance_segments" in layout or "balance_weights" in layout:
                    raise ValueError("纯摔倒池不允许混入 Recovery 窗口")
                if any(entries[i].get("reference_group") != "fall_protection"
                       for i, _ in self.pools[2]):
                    raise ValueError("Balance 只允许摔倒保护片段")
            elif source == "mixed":
                self._add_balance_segments(layout, entries, weights[2])
            else:
                raise ValueError(f"未知 Balance 来源 {source}")

        self.effective_windows = []
        self.weights = []
        for mode in range(self.num_modes):
            if not self.pools[mode]:
                raise ValueError(f"Reference pool {mode} is empty; check explicit modes and weights")
            w = torch.tensor(weights[mode], device=device, dtype=torch.float)
            self.weights.append(w / w.sum())
            # Inverse collision probability for weighted clips and uniform window starts.
            self.effective_windows.append(sum(weights[mode])**2 / sum(
                v*v / len(starts) for v, (_, starts) in zip(weights[mode], self.pools[mode])))

    def _add_balance_segments(self, layout, entries, weights):
        """先确定三类概率，再按原参考相对权重分给片段，最后在完整窗口中均匀抽样。"""
        mix = layout["balance_weights"]
        if (set(mix) != {"original", "prone", "supine"}
                or not all(math.isfinite(w) and w > 0 for w in mix.values())
                or not math.isclose(sum(mix.values()), 1.0) or not weights):
            raise ValueError("Balance 需要三组正权重且合计为 1")
        originals = sum(weights)
        weights[:] = [w * mix["original"] / originals for w in weights]
        recovery = {entries[i]["file"]: (i, starts) for i, starts in self.pools[0]}
        groups = {"prone": [], "supine": []}
        seen = set()
        for segment in layout["balance_segments"]:
            name = segment["file"]
            group = segment["group"]
            if name in seen or name not in recovery or group not in groups:
                raise ValueError(f"无效或重复的 Balance 来源 {name}")
            seen.add(name)
            index, starts = recovery[name]
            lo, hi = segment["frames_inclusive"]
            if (type(lo) is not int or type(hi) is not int
                    or not 0 <= lo <= hi < len(self.dataset.amp_states[index])):
                raise ValueError(f"无效的 Balance 帧范围 {name}")
            # 沿用原池的排除范围。整个五帧窗口须位于裁剪段之内。
            valid = starts[(starts >= lo) & (starts + self.steps - 1 <= hi)]
            if not len(valid):
                raise ValueError(f"无可用 Balance 窗口 {name}")
            groups[group].append((index, valid, float(entries[index]["weight"])))
            self.report[index]["balance_recovery_windows"] = len(valid)
        for group, clips in groups.items():
            total = sum(w for _, _, w in clips)
            if not total:
                raise ValueError(f"缺少 Balance 参考 {group}")
            for index, valid, weight in clips:
                self.pools[2].append((index, valid))
                weights.append(mix[group] * weight / total)

    def sample(self, mode, batch):
        if mode not in range(self.num_modes) or batch < 1:
            raise ValueError("Expected enabled mode and positive batch size")
        chosen = torch.multinomial(self.weights[mode], batch, replacement=True)
        output = torch.empty(
            batch, self.steps, self.dataset.amp_states[0].shape[-1], device=self.device,
        )
        offsets = torch.arange(self.steps, device=self.device)
        for bucket, (clip, starts) in enumerate(self.pools[mode]):
            rows = torch.where(chosen == bucket)[0]
            if not len(rows):
                continue
            ids = starts[torch.randint(len(starts), (len(rows),), device=self.device)]
            output[rows] = self.dataset.amp_states[clip][ids[:, None] + offsets[None, :]]
        if self.cfg.get("amp_joint_version"):
            align_joint_velocity(output, self.cfg["step_dt"])
        return output
