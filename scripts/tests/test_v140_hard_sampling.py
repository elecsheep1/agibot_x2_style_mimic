"""CPU regression checks for conditional Recovery birth probabilities."""
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from x2_style_mimic.tasks.manager_based.x2_style_mimic import x2_v140_getup_env_cfg as config
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup import specialist
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.getup_births import resolve_birth_probabilities
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.hard_sampling import RecoverySampler


def make(**overrides):
    env = config.X2V140MultiMotionGetUpEnvCfg()
    probs = resolve_birth_probabilities(env.events.reset_from_reference.params["birth_probabilities"])
    dataset = NS(weights=torch.tensor([1., 1., .35]), paths=[Path(x) for x in "abc"])
    bank = NS(near_rows=[torch.empty(n) for n in (3, 1, 0)])
    cfg = dict(env.hard_sampling_cfg, **overrides)
    return RecoverySampler(cfg, probs, dataset, bank), probs


def test_gate_and_zero_force():
    s, _ = make(update_interval=1)
    b = torch.arange(10).repeat(64)
    s.record(b, b*0, b*0+1, b*0+100)
    s.advance()
    assert not s.active and not any(s.history.values())
    s.record(b, b*0, b*0, b*0)
    s.advance()
    assert not s.active
    np.testing.assert_array_equal(s.base, s.joint)
    s.record(b, b*0, (b != 0).long(), b*0)
    s.advance()
    assert s.active and s.weights[0] > s.base_types[0]
    assert not s.weights[[5, 6, 8]].any()
    assert s.joint[1,2] == 0
    np.testing.assert_allclose(s.base[1,0]/s.base_types[1], (1 + .35*.75)/2.35)


def test_joint_bound_slots_and_resume():
    s, probs = make(update_interval=1)
    for i, h in s.history.items():
        h.extend([int(i != 0)]*256)
    for (i,j), h in s.detail.items():
        h.extend([int(j != 2)]*256)
    for _ in range(40):
        s.advance()
        assert np.all(s.joint <= 2*s.base + 1e-12)
        assert np.all(s.joint >= .5*s.base - 1e-12)
        np.testing.assert_allclose(s.joint.sum(), 1., atol=1e-12)
    assert s.joint[0,2] / s.base[0,2] > 1.99
    env = NS(cfg=config.X2V140MultiMotionGetUpEnvCfg(), step_dt=.02, num_envs=4096, device='cpu')
    ids = torch.arange(4096)
    torch.manual_seed(81)
    initial = specialist.sample_births(env, ids, probs)
    env._recovery_sampler = s
    samples = torch.cat([specialist.sample_births(env, ids, probs) for _ in range(50)])
    fixed = env._specialists.active
    assert (samples.view(-1,4096)[:,fixed] == initial[fixed]).all()
    ordinary = samples.view(-1,4096)[:,~fixed].flatten()
    motion = s.sample_motions(ordinary)
    motion[ordinary >= 3] = 0
    freq = torch.bincount(ordinary*3 + motion, minlength=30).view(10,3)/len(ordinary)
    np.testing.assert_allclose(freq.numpy(), s.joint, atol=.004)
    s.count_births(ordinary[:120])
    s.record(ordinary[:120], motion[:120], ordinary[:120]==0, torch.zeros(120))
    restored, _ = make(update_interval=1)
    restored.load_state_dict(s.state_dict())
    assert restored.state_dict() == s.state_dict()
    assert restored.advance() == s.advance()
    state = restored.state_dict()
    state["joint"][0][0] = 4.
    with pytest.raises(ValueError):
        restored.load_state_dict(state)


def test_sparse_motion_and_interval():
    s, _ = make()
    for h in s.history.values():
        h.extend([1]*64)
    s.detail[0,0].extend([1]*64)
    s.detail[0,1].extend([0]*64)
    for _ in range(99):
        assert not s.advance()
    assert not s.active
    s.advance()
    assert s.active and s.joint[0,1] > s.joint[0,0]
    assert s.joint[0,2] == pytest.approx(s.base[0,2])


def test_real_banks_after_activation():
    """使用正式出生清单和倒地库走完整 reset，仿真写入由 mock 替代。"""
    from unittest.mock import patch
    from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup import getup

    cfg = config.X2V140MultiMotionGetUpEnvCfg()
    params = cfg.events.reset_from_reference.params
    probs = params["birth_probabilities"]
    probs["reference_initial"] += probs["walk_rsi"] + probs["standing_rsi"]
    probs["walk_rsi"] = probs["standing_rsi"] = 0.
    with np.load(params["real_state_bank"]) as z:
        names = z["joint_names"].tolist()
    with np.load(config.MOTION_MANIFEST.parent / "clips/x2_getup_139_16_arm_ik_A_50hz.npz") as clip:
        order = [clip["joint_names"].tolist().index(j) for j in names]
        limits = torch.tensor(clip["joint_hard_limits"][order])
    n = 4096
    robot = NS(cfg=cfg.scene.robot, joint_names=names, data=NS(
        joint_pos_limits=NS(torch=limits.expand(n, -1, -1)),
        joint_vel_limits=NS(torch=torch.full((n, len(names)), 100.))))
    scene = type("Scene", (dict,), {})(robot=robot)
    scene.env_origins = torch.zeros(n, 3)
    env = NS(cfg=cfg, scene=scene, step_dt=.02, device="cpu", num_envs=n)
    torch.manual_seed(43)
    with patch.object(getup, "_write_reference_state"):
        getup.reset_from_motion_dataset(env, None, **params)
        s = env._recovery_sampler
        original = env._getup_motion_dataset_cache[1].weights.clone()
        # 禁用的参考保留编号，但不得进入三类参考出生分布。
        active = set(torch.where(original > 0)[0].tolist())
        assert len(original) == 14 and active == set(range(14)) - {1, 5}
        for source in (0, 1, 2):
            assert set(np.flatnonzero(s.base[source])) == active
        s.iteration = 99
        for i, row in s.history.items():
            row.extend([int(i != 1)]*128)
        for (i,j), row in s.detail.items():
            row.extend([int(j != 0)]*128)
        s.advance()
        assert s.active
        assert s.joint[0,0] > s.joint[0,4]
        for _ in range(3):
            getup.reset_from_motion_dataset(env, None, **params)
            b = env._getup_birth_types
            m = env._getup_reference_motion_ids
            f = env._getup_reference_frame_ids
            assert set(b.tolist()) == set(s.types)
            assert (f[b==0] == 0).all() and (f[b==1] == -1).all()
            for source in (0, 1, 2):
                assert set(m[b == source].tolist()) == active
            assert (f[b==2] >= 0).all()
            s.record(b, m, m != 0, torch.zeros(n))
            s.advance()
        assert s.starts.sum() == 3*n
        torch.testing.assert_close(original, env._getup_motion_dataset_cache[1].weights)


def test_extreme_histories_keep_both_bounds():
    rng = np.random.default_rng(51)
    s, _ = make(update_interval=1, ema_alpha=1., birth_mix_ratio=1., motion_mix_ratio=1.)
    s.active = True
    for _ in range(100):
        for h in (*s.history.values(), *s.detail.values()):
            h.clear()
            h.extend([int(rng.integers(2))]*64)
        s.advance()
        for dist in (s.joint, s.base):
            assert dist.sum() == pytest.approx(1.)
        assert (s.joint[s.base == 0] == 0).all()
        for i in s.types:
            ratio = s.joint[i].sum() / s.base_types[i]
            assert .5-1e-10 <= ratio <= 2.+1e-10
            nz = s.base[i] > 0
            joint_ratio = s.joint[i,nz] / s.base[i,nz]
            for r in (joint_ratio, joint_ratio / ratio):
                assert r.min() >= .5-1e-10 and r.max() <= 2.+1e-10
