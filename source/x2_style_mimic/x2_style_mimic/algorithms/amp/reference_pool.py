"""Strict positive pools: each reference file explicitly belongs to exactly one goal."""
import hashlib
import json
import math
from pathlib import Path

import torch
from ...tasks.manager_based.x2_style_mimic.mdp.motion_dataset import MotionDataset


class PhaseReference:
    MODE_IDS = {"recovery": 0, "standing": 1, "balance_recovery": 2}

    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device
        self.steps = int(cfg["num_steps"])
        if self.steps < 2:
            raise ValueError("AMP windows require at least two frames")
        manifest = Path(cfg["manifest_file"])
        entries = json.loads(manifest.read_text())["motions"]
        # Fail closed: never silently route unlabelled files by pose or filename.
        for entry in entries:
            if entry.get("mode") not in self.MODE_IDS:
                raise ValueError(
                    f"{entry.get('file')}: explicit mode must be recovery, standing or balance_recovery"
                )
            weight = float(entry.get("weight", 1.0))
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(f"{entry.get('file')}: invalid reference weight")

        self.dataset = MotionDataset(
            cfg["manifest_file"], cfg["robot_joint_names"], cfg["joint_names"],
            device, cfg["step_dt"],
        )
        self.pools = [[], [], []]
        self.report = []
        weights = [[], [], []]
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
            starts = torch.arange(count, device=device, dtype=torch.long)
            counts = [0, 0, 0]
            if weight > 0.0:
                self.pools[mode].append((index, starts))
                weights[mode].append(weight)
                counts[mode] = count
            self.report.append(dict(
                file=str(path), mode=mode_name,
                recovery_windows=counts[0], standing_windows=counts[1],
                balance_recovery_windows=counts[2],
            ))

        self.weights = []
        for mode in (0, 1, 2):
            if not self.pools[mode]:
                raise ValueError(f"Reference pool {mode} is empty; check explicit modes and weights")
            w = torch.tensor(weights[mode], device=device, dtype=torch.float)
            self.weights.append(w / w.sum())

    def sample(self, mode, batch):
        if mode not in (0, 1, 2) or batch < 1:
            raise ValueError("Expected mode 0/1/2 and positive batch size")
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
