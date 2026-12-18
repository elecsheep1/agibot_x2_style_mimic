"""Strict positive pools: each contiguous window belongs to at most one goal."""
import hashlib
import json
import math
from pathlib import Path

import torch
from ...tasks.manager_based.x2_style_mimic.mdp.motion_dataset import MotionDataset


class PhaseReference:
    MODE_IDS = {"recovery": 0, "standing": 1, "balance_recovery": 2, "walk": 3}

    def __init__(self, cfg, device):
        if cfg.get("multi_head"):
            self.MODE_IDS = {"recovery": 0, "locomotion": 1, "balance_recovery": 2}
        self.cfg = cfg
        self.num_modes = len(cfg.get("task_reward_weights", (1, 1, 1)))
        self.device = device
        self.steps = int(cfg["num_steps"])
        if self.steps < 2:
            raise ValueError("AMP windows require at least two frames")
        manifest = Path(cfg["manifest_file"])
        entries = json.loads(manifest.read_text())["motions"]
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
        self.pools = [[] for _ in range(self.num_modes)]
        self.report = []
        weights = [[] for _ in range(self.num_modes)]
        digest = hashlib.sha256()
        for path in [manifest, *self.dataset.paths]:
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
        return output
