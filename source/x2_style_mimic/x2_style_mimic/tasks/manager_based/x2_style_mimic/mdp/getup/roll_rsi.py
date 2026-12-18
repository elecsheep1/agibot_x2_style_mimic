"""仅用于训练出生的翻身失败快照，绝不作为 AMP 参考窗口。"""
import json
from pathlib import Path

import numpy as np
import torch

from .getup_births import asset_hashes


class RollFailureBank:
    """按实际回滚方向等概率选取，再在该方向的有效行内均匀抽样。"""

    def __init__(self, path, joint_names, asset_root, step_dt, device):
        with np.load(Path(path), allow_pickle=False) as archive:
            meta = json.loads(archive["metadata_json"].item())
            if (meta.get("schema") != "x2_roll_failure_v1"
                    or meta.get("root_frame") != "link_origin"
                    or meta.get("position_frame") != "environment_local"
                    or meta.get("velocity_frame") != "world_axes"
                    or meta.get("quat_order") != "xyzw"
                    or meta.get("step_dt") != step_dt
                    or meta.get("replay_seconds") != 1.0):
                raise ValueError("翻身失败库的坐标或验证信息不匹配")
            if meta.get("asset_hashes") != asset_hashes(asset_root):
                raise ValueError("翻身失败库与当前机器人资产不匹配")

            names = archive["joint_names"].tolist()
            if len(names) != len(joint_names) or set(names) != set(joint_names):
                raise ValueError("翻身失败库与机器人关节不匹配")
            order = [names.index(j) for j in joint_names]
            side = archive["side"]
            count = len(side)
            if (side.shape != (count,) or set(side.tolist()) != {-1, 1}
                    or count != meta.get("accepted")):
                raise ValueError("翻身失败库的数量或方向不完整")
            chest, hip = archive["chest_deg"], archive["pelvis_deg"]
            if not ((chest > 42) & (chest < 110) & (hip >= 12) & (hip < 90) & (chest > hip)).all():
                raise ValueError("翻身失败库缺少侧翻回落的几何条件")
            peaks = archive["replay_peaks"]
            if (peaks.shape != (count, 6) or not np.isfinite(peaks).all()
                    or (peaks[:, 2] <= 1).any()
                    or (peaks > [3., 12., 6000., .015, .015, .003]).any()):
                raise ValueError("翻身失败库存在未通过复播的状态")

            self.values = {}
            for key, width in (("root_pose", 7), ("root_velocity", 6),
                               ("joint_pos", len(names)), ("joint_vel", len(names))):
                array = archive[key]
                if array.shape != (count, width) or not np.isfinite(array).all():
                    raise ValueError(f"翻身失败库中 {key} 无效")
                if key.startswith("joint_"):
                    array = array[:, order]
                if key == "root_pose":
                    if (not np.allclose(np.linalg.norm(array[:, 3:], axis=1), 1., atol=1e-4)
                            or np.any(array[:, :2] != 0)
                            or np.any((array[:, 2] <= .05) | (array[:, 2] >= .30))):
                        raise ValueError("翻身失败库根位姿无效")
                self.values[key] = torch.as_tensor(array, device=device, dtype=torch.float32)
            weights = np.where(side < 0, 0.5 / (side < 0).sum(), 0.5 / (side > 0).sum())
            self.weights = torch.as_tensor(weights, device=device, dtype=torch.float32)

    def draw(self, mask, pose, velocity, q, dq):
        """只为已选中的翻身失败环境采样快照，并返回对应行号。"""
        rows = torch.full_like(mask, -1, dtype=torch.long)
        selected = torch.where(mask)[0]
        if selected.numel():
            idx = torch.multinomial(self.weights, selected.numel(), replacement=True)
            rows[selected] = idx
            for key, destination in (("root_pose", pose), ("root_velocity", velocity),
                                     ("joint_pos", q), ("joint_vel", dq)):
                destination[selected] = self.values[key][idx]
        return rows
