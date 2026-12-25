"""翻身失败 RSI 的采样、方向、初态验证和 AMP 分池回归。"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

from x2_style_mimic.assets.x2_ultra_v140_cfg import X2_ULTRA_V140_USD
from x2_style_mimic.tasks.manager_based.x2_style_mimic import x2_v140_getup_env_cfg as config
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.getup_births import (
    ROLL_FAILURE_RSI, resolve_birth_probabilities,
)
from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.roll_rsi import RollFailureBank

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checks.collect_v140_roll_failures import failure_frames


class RollFailureTests(unittest.TestCase):
    def test_revised_birth_and_original_bank_sources(self):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.motion_dataset import MotionDataset
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.getup_births import FallenStateBank

        params = config.X2V140MultiMotionGetUpEnvCfg().events.reset_from_reference.params
        manifest = config.MOTION_MANIFEST
        entries = json.loads(manifest.read_text())["motions"]
        amp = json.loads(config.AMP_MOTION_MANIFEST.read_text())["motions"]
        recovery = {item["file"] for item in amp if item["mode"] == "recovery" and item["weight"] > 0}
        revised = [item for item in entries if "arm_ik_A" in item["file"]]
        self.assertEqual(len(revised), 2)
        for item in revised:
            self.assertIn(item["file"], recovery)
            self.assertGreater(item["weight"], 0)
            self.assertNotIn(item["file"], [e["file"] for e in entries[:8]])
            with np.load(manifest.parent / item["file"]) as clip:
                names = clip["joint_names"].tolist()
                np.testing.assert_allclose(clip["time_s"].reshape(-1), np.arange(351) / 50, atol=1e-6)
        dataset = MotionDataset(manifest, names, params["policy_joint_names"], "cpu")
        FallenStateBank(
            path=params["perturb_state_bank"], robot_joint_names=names, device="cpu",
            motion_paths=dataset.bank_reference_paths, asset_root=X2_ULTRA_V140_USD.parent,
        )

    def test_birth_probabilities_before_and_after_walk(self):
        cfg = config.X2V140MultiMotionGetUpEnvCfg()
        mix = cfg.events.reset_from_reference.params["birth_probabilities"]
        expected = [.08, .14, .20, .12, .02, 0., .10, .04, .20, .10]
        for weights in (mix, dict(reversed(mix.items()))):
            np.testing.assert_allclose(resolve_birth_probabilities(weights), expected)
        np.testing.assert_allclose(
            resolve_birth_probabilities(mix, training=False),
            [.08, .14, .64, .12, .02, 0., 0., 0., 0., 0.],
        )
        self.assertEqual(mix["reference_rsi"], .20)
        legacy = dict(mix, reference_rsi=.40, push_rsi=.10)
        del legacy["real_rsi"]
        del legacy["standing_rsi"]
        np.testing.assert_allclose(resolve_birth_probabilities(legacy), [.08, .14, .40, .12, .02, .1, .1, .04])

    def test_legacy_and_fixed_births(self):
        for i in range(5):
            old = tuple(float(i == j) for j in range(5))
            self.assertEqual(resolve_birth_probabilities(old, walk_probability=.1), [*old, 0., 0., 0.])

    def test_invalid_birth_configuration(self):
        cfg = config.X2V140MultiMotionGetUpEnvCfg()
        mix = cfg.events.reset_from_reference.params["birth_probabilities"]
        for invalid in (
            (1., 0.), {**mix, "extra": 0.}, {k: v for k, v in mix.items() if k != "reference_rsi"},
            {**mix, "roll_failure_rsi": .15}, {**mix, "reference_rsi": float("nan")},
            {**mix, "roll_failure_rsi": -.1, "reference_rsi": .60},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                resolve_birth_probabilities(invalid)
        with self.assertRaises(ValueError):
            resolve_birth_probabilities(mix, walk_probability=.9)

    def test_snapshot_on_reversal_not_success(self):
        # 构造以 X 轴为前方、仰卧为零的测试姿态，四元数顺序 XYZW。
        def quat(degrees):
            a = np.radians(degrees) / 2
            c, s = np.cos(a) / np.sqrt(2), np.sin(a) / np.sqrt(2)
            return np.stack((-s, -c, s, c), axis=-1)

        hip = np.array([0, 12, 24, 37, 42, 41, 36, 20, 5, 0])
        chest = np.array([0, 20, 35, 52, 64, 72, 77, 60, 40, 22])
        root = np.zeros((len(hip), 4, 7))
        root[:, :, 2] = .13
        root[:, :, 3:] = quat(np.column_stack([hip, -hip, hip, hip]))
        torso = quat(np.column_stack([chest, -chest, chest, chest * .5]))
        root[7, 2, 3:] = quat(105)
        valid = np.ones(root.shape[:2], dtype=bool)
        rows = failure_frames(root, torso, valid)
        self.assertEqual([r[1] for r in rows], [0, 1])
        self.assertEqual({r[2] for r in rows}, {-1, 1})
        for frame, *_ in rows:
            self.assertLess(hip[frame], hip[frame - 1])
            self.assertGreater(chest[frame], hip[frame])
        self.assertFalse(failure_frames(root, torso, ~valid))

    def test_bank_reindex_and_mask(self):
        path = config.X2V140MultiMotionGetUpEnvCfg().events.reset_from_reference.params["roll_failure_state_bank"]
        with np.load(path) as z:
            names = z["joint_names"].tolist()[::-1]
            bank = RollFailureBank(path, names, X2_ULTRA_V140_USD.parent, .02, "cpu")
            for side in (-1, 1):
                self.assertAlmostEqual(float(bank.weights[z["side"] == side].sum()), .5, places=5)
            for key in ("joint_pos", "joint_vel"):
                np.testing.assert_allclose(bank.values[key].numpy(), z[key][:, ::-1])
            self.assertTrue(np.all(z["root_pose"][:, :2] == 0))
            self.assertTrue(np.all(z["chest_deg"] > z["pelvis_deg"]))
            with self.assertRaises(ValueError):
                RollFailureBank(path, names, X2_ULTRA_V140_USD.parent, .01, "cpu")

        births = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 7])
        fields = [torch.zeros(len(births), v.shape[1]) for v in bank.values.values()]
        mask = births == ROLL_FAILURE_RSI
        rows = bank.draw(mask, *fields)
        torch.testing.assert_close(rows >= 0, mask)
        for value, dest in zip(bank.values.values(), fields):
            torch.testing.assert_close(dest[mask], value[rows[mask]])
            self.assertFalse(dest[~mask].any())

    def test_recovery_roll_weight_and_expanded_births(self):
        entries = json.loads(config.AMP_MOTION_MANIFEST.read_text())["motions"]
        recovery = [r for r in entries if r["mode"] == "recovery"]
        supine = {r["file"]: r["weight"] for r in recovery if "supine_roll" in r["file"]}
        self.assertEqual(len(supine), 6)
        originals = [name for name in supine if not name.endswith("_mirror.npz")]
        self.assertEqual(len(originals), 3)
        # model_7000 的原动作和镜像使用各自的文件哈希前缀。
        active = "clips/97a16b557c_x2_lafan_subject2_supine_roll_getup_umr_50hz.npz"
        active_mirror = "clips/0c6853f525_x2_lafan_subject2_supine_roll_getup_umr_50hz_mirror.npz"
        self.assertIn(active, originals)
        for name in originals:
            mirror = active_mirror if name == active else name.removesuffix(".npz") + "_mirror.npz"
            self.assertEqual(supine[name], .09 if name == active else .03)
            self.assertEqual(supine[name], supine[mirror])
            per_window = []
            for path in (name, mirror):
                with np.load(config.AMP_MOTION_MANIFEST.parent / path) as clip:
                    per_window.append(supine[path] / (len(clip["time_s"]) - 4))
            np.testing.assert_allclose(per_window, per_window[0], rtol=1e-7)
        self.assertAlmostEqual(sum(supine.values()) / sum(r["weight"] for r in recovery), .30)
        self.assertFalse(any("roll_failure" in r["file"] for r in entries))
        originals = json.loads(config.MOTION_MANIFEST.read_text())["motions"]
        self.assertEqual([r["weight"] for r in originals], [1., 0., 1., 1., 1., 0.] + [1.] * 4 + [.35] * 4)
        self.assertEqual(sum("139_17" in r["file"] for r in originals), 2)
        self.assertCountEqual([e["file"] for e in originals[10:]],
                              [f for f in supine if "fallAndGetUp" in f])
        params = config.X2V140MultiMotionGetUpEnvCfg().events.reset_from_reference.params
        bounds = params["transition_frame_ranges"]
        self.assertEqual(len(bounds), len(originals))
        for entry, interval in zip(originals, bounds):
            with np.load(config.MOTION_MANIFEST.parent / entry["file"]) as clip:
                self.assertEqual(interval, (0, len(clip["time_s"]) - 1))
        self.assertAlmostEqual(sum(e["weight"] for e in originals if "supine_roll" in e["file"])
                               / sum(e["weight"] for e in originals), 3.4 / 9.4)



if __name__ == "__main__":
    unittest.main()
