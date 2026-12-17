"""Strict positive pools: each contiguous window belongs to at most one goal."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from ...tasks.manager_based.x2_style_mimic.mdp.motion_dataset import MotionDataset


def severe_balance_frames(path, cfg):
    # Same ground-relative pelvis and XYZW body tilt convention as read_goal_geometry.
    with np.load(path, allow_pickle=False) as data:
        h = data["root_pos_w"][:, 2] - float(json.loads(data["metadata_json"].item())["ground_z"])
        torso = data["body_names"].tolist().index("torso_link")
        def up(q):
            return 1 - 2 * np.square(q[:, :2]).sum(1) / np.square(q).sum(1)
        minimum = np.minimum(up(data["root_quat_xyzw"]), up(data["body_quat_xyzw"][:, torso]))
        if not np.isfinite(minimum).all():
            raise ValueError(f"Invalid orientation in {path}")
        return (h < cfg["severe_exit_height"]) | (minimum < math.cos(math.radians(cfg["severe_exit_tilt_deg"])))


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

        routing = cfg.get("balance_routing")
        transferred = []
        if routing and not 0 < routing["recovery_share"] < 1:
            raise ValueError("recovery_share must lie in (0, 1)")
        for index, path in enumerate(self.dataset.paths):
            entry = entries[index]
            mode_name = entry["mode"]
            mode = self.MODE_IDS[mode_name]
            weight = float(entry.get("weight", 1.0))
            count = len(self.dataset.amp_states[index]) - self.steps + 1
            if count <= 0:
                raise ValueError(f"{path.name}: too few frames for AMP windows")
            starts = torch.arange(count, device=device, dtype=torch.long)
            counts = [0] * self.num_modes
            excluded = 0
            if weight > 0.0:
                if routing and mode_name == "balance_recovery":
                    flags = severe_balance_frames(path, routing)
                    windows = np.lib.stride_tricks.sliding_window_view(flags, self.steps)
                    # Never splice disjoint runs or assign mixed windows to either mode.
                    severe = starts[torch.as_tensor(windows.all(1), device=device)]
                    starts = starts[torch.as_tensor(~windows.any(1), device=device)]
                    excluded = count - len(starts) - len(severe)
                    if len(severe):
                        transferred.append((index, severe))
                        counts[0] = len(severe)
                if len(starts):
                    self.pools[mode].append((index, starts))
                    weights[mode].append(weight)
                    counts[mode] = len(starts)
            self.report.append(dict(
                file=str(path), mode=mode_name, excluded_windows=excluded,
                recovery_windows=counts[0], **{list(self.MODE_IDS)[1] + "_windows": counts[1]},
                balance_recovery_windows=counts[2], walk_windows=counts[3] if self.num_modes == 4 else 0,
            ))

        if transferred:
            share = routing["recovery_share"]
            if not weights[0]:
                raise ValueError("Missing original Recovery pool")
            mass = sum(weights[0]) * share / (1.0 - share)
            total = sum(len(starts) for _, starts in transferred)
            self.pools[0].extend(transferred)
            weights[0].extend(mass * len(starts) / total for _, starts in transferred)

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
