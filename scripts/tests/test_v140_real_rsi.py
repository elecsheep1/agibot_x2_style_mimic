"""CPU 检查实机 RSI 的会话隔离、混合采样和重置写入。"""
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

from x2_style_mimic.tasks.manager_based.x2_style_mimic import x2_v140_getup_env_cfg as config
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup import getup
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.getup_births import REAL_RSI


def test_real_state_reset():
    cfg = config.X2V140MultiMotionGetUpEnvCfg()
    p = cfg.events.reset_from_reference.params
    cfg.assist_curriculum_enabled = True
    with np.load(p["real_state_bank"]) as z:
        names = z["joint_names"].tolist()[::-1]
        holdout, base = z["holdout"], z["base"]
        q = torch.tensor(z["joint_pos"][:, ::-1].copy()).float()
        pose = torch.tensor(z["root_pose"]).float()
    with np.load(config.MOTION_MANIFEST.parent / "clips/x2_getup_139_16_arm_ik_A_50hz.npz") as clip:
        order = [clip["joint_names"].tolist().index(j) for j in names]
        limits = torch.tensor(clip["joint_hard_limits"][order])
        assert (q >= limits[:, 0] - .003).all() and (q <= limits[:, 1] + .003).all()
    n = 4096
    robot = NS(cfg=cfg.scene.robot, joint_names=names, data=NS(
        joint_pos_limits=NS(torch=limits.expand(n, -1, -1)),
        joint_vel_limits=NS(torch=torch.full((n, len(names)), 100.))))
    scene = type("Scene", (dict,), {})(robot=robot)
    scene.env_origins = torch.ones(n, 3)
    env = NS(cfg=cfg, scene=scene, step_dt=.02, device="cpu", num_envs=n)
    p["birth_probabilities"] = {k: float(k == "real_rsi") for k in p["birth_probabilities"]}
    with patch.object(getup, "_write_reference_state") as write:
        getup.reset_from_motion_dataset(env, None, **p)
        rows = env._getup_real_row_ids.clone()
        assert (env._getup_birth_types == REAL_RSI).all()
        assert (env._getup_reference_motion_ids == -1).all()
        assert (rows >= 0).all() and not holdout[rows.numpy()].any()
        assert abs(base[rows.numpy()].mean() - .2) < .04
        root, vel, joints, dq = write.call_args.args[-4:]
        torch.testing.assert_close(root, pose[rows] + torch.tensor([1., 1., 1., 0., 0., 0., 0.]))
        torch.testing.assert_close(joints, q[rows])
        assert not vel.any() and not dq.any()
        p["birth_probabilities"] = (1., 0., 0., 0., 0.)
        getup.reset_from_motion_dataset(env, torch.arange(10), **p)
        assert (env._getup_real_row_ids[:10] == -1).all()
        assert torch.equal(rows[10:], env._getup_real_row_ids[10:])
