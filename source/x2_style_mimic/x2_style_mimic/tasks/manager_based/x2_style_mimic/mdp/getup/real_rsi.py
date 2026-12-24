"""从实测卧姿重建的静态训练起点。按实机会话分组，禁止采样留出会话。"""
import json

import numpy as np
import torch

from .getup_births import asset_hashes


class RealStateBank:
    def __init__(self, path, joint_names, asset_root, step_dt, device, base_fraction):
        if not 0 <= base_fraction <= 1:
            raise ValueError("实机原姿态比例必须在 [0, 1] 内")
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(z["metadata_json"].item())
            if (meta.get("schema") != "x2_real_static_v1" or meta.get("step_dt") != step_dt
                    or meta.get("root_frame") != "link_origin" or meta.get("quat_order") != "xyzw"
                    or meta.get("replay_s") != 1. or meta.get("asset_hashes") != asset_hashes(asset_root)):
                raise ValueError("实机 RSI 资产、坐标或复播配置不匹配")
            names = z["joint_names"].tolist()
            if len(names) != len(joint_names) or set(names) != set(joint_names):
                raise ValueError("实机 RSI 关节不匹配")
            session, holdout, base = z["session"], z["holdout"], z["base"]
            pose, q, peaks = z["root_pose"], z["joint_pos"], z["peaks"]

        n = len(session)
        if (session.shape != (n,) or holdout.shape != (n,) or base.shape != (n,)
                or base.dtype != bool or holdout.dtype != bool or not holdout.any()
                or holdout.all() or set(session[holdout]) & set(session[~holdout])):
            raise ValueError("实机 RSI 留出会话划分异常")
        if (pose.shape != (n, 7) or q.shape != (n, len(names)) or peaks.shape != (n, 4)
                or not np.isfinite(q).all() or not np.isfinite(pose).all()
                or not np.allclose(np.linalg.norm(pose[:, 3:], axis=1), 1., atol=1e-5)
                or np.any(pose[:, :2] != 0) or np.any((pose[:, 2] <= .04) | (pose[:, 2] >= .25))
                or not np.isfinite(peaks).all() or (peaks > [2., 10., 25., .015]).any()):
            raise ValueError("实机 RSI 姿态或复播数据异常")

        # 先等概率选训练会话，每个会话内再按固定比例选择原姿态和扰动。
        weights = np.zeros(n)
        for key in np.unique(session[~holdout]):
            initial = (session == key) & base
            variants = (session == key) & ~base
            if initial.sum() != 1 or not variants.any():
                raise ValueError(f"实机 RSI 会话 {key} 缺少原姿态或扰动")
            weights[initial] = base_fraction
            weights[variants] = (1 - base_fraction) / variants.sum()
        self.weights = torch.as_tensor(weights, device=device, dtype=torch.float32)
        self.pose = torch.as_tensor(pose, device=device, dtype=torch.float32)
        self.q = torch.as_tensor(q[:, [names.index(j) for j in joint_names]], device=device, dtype=torch.float32)

    def draw(self, mask, pose, velocity, q, dq):
        rows = torch.full_like(mask, -1, dtype=torch.long)
        ids = torch.where(mask)[0]
        if ids.numel():
            idx = torch.multinomial(self.weights, ids.numel(), replacement=True)
            rows[ids] = idx
            pose[ids] = self.pose[idx]
            q[ids] = self.q[idx]
            velocity[ids] = 0.
            dq[ids] = 0.
        return rows
