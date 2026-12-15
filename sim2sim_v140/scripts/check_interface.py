"""无动力学步进的接口检查：真实 Isaac 状态 → MuJoCo 观测 → ONNX → 目标。"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

from x2_runtime import ROOT, DEFAULT_BUNDLE, DEFAULT_MODEL, RobotInterface, load_bundle, lookup, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--report', type=Path, default=ROOT / 'reports/interface_check.json')
    args = parser.parse_args(); meta = load_bundle(args.bundle)
    model = mujoco.MjModel.from_xml_path(str(args.model)); data = mujoco.MjData(model)
    robot = RobotInterface(model, meta)
    session = ort.InferenceSession(str(args.bundle / 'policy.onnx'), providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    samples = np.load(args.bundle / 'alignment_samples.npz', allow_pickle=False)
    maxima = dict(last_action=0., observation=0., action=0., target=0., root_velocity=0., fk_position_m=0., fk_angle_rad=0.)
    previous_sequence = None
    body_ids = [lookup(model, mujoco.mjtObj.mjOBJ_BODY, 'pelvis' if n == 'base_link' else n)
                for n in meta['body_names']]
    for i, sequence in enumerate(samples['sequence']):
        fresh = int(sequence) != previous_sequence
        robot.reset_state(data, samples['root_pose'][i], samples['joint_pos'][i],
            samples['root_velocity'][i], samples['joint_vel'][i], reset_controller=fresh)
        if fresh:
            # 首次限速器来自新出生状态；导出环境也以真实出生位置初始化。
            previous_sequence = int(sequence)
        actual_obs = robot.observation(data)
        action = session.run(None, {input_name: actual_obs})[0]
        feedback_error = np.max(np.abs(robot.last_action - samples['last_action'][i]))
        actual_target, robot.last_action = robot.limiter.process(action[0])
        rotation, omega, origin_vel, _ = robot.root_motion(data)
        error = dict(last_action=feedback_error, observation=np.max(np.abs(actual_obs[0] - samples['observation'][i])),
            action=np.max(np.abs(action[0] - samples['action'][i])),
            target=np.max(np.abs(actual_target - samples['target_after'][i])),
            root_velocity=np.max(np.abs(np.r_[origin_vel, omega] - samples['root_velocity'][i])))
        expected = samples['body_pose'][i]
        error['fk_position_m'] = np.linalg.norm(data.xpos[body_ids] - expected[:, :3], axis=1).max()
        # 四元数 q/-q 等价，使用绝对点积计算旋转误差。
        xyzw = data.xquat[body_ids][:, [1, 2, 3, 0]]
        dot = np.abs(np.sum(xyzw * expected[:, 3:], axis=1))
        dot /= np.linalg.norm(xyzw, axis=1) * np.linalg.norm(expected[:, 3:], axis=1)
        error['fk_angle_rad'] = (2 * np.arccos(np.clip(dot, -1., 1.))).max()
        for key, value in error.items():
            maxima[key] = max(maxima[key], float(value))
    # 随机输入也逐条与原 RSL Actor 比较，不把 MuJoCo 闭环效果当推理一致性证据。
    expected = samples['random_actions']
    actual = np.concatenate([session.run(None, {input_name: x[None, :]})[0]
                             for x in samples['random_observations']])
    maxima['random_action'] = float(np.max(np.abs(actual - expected)))
    thresholds = dict(last_action=2e-5, observation=2e-5, action=2e-4, target=2e-5,
        root_velocity=2e-5, fk_position_m=.005, fk_angle_rad=np.deg2rad(.5), random_action=5e-4)
    passed = {key: bool(maxima[key] <= value) for key, value in thresholds.items()}
    result = dict(complete=True, passed=all(passed.values()), checks=passed, maxima=maxima,
        thresholds=thresholds, samples=len(samples['sequence']), model=str(args.model),
        checkpoint=meta['checkpoint'], checkpoint_sha256=meta['checkpoint_sha256'], model_sha256=sha256(args.model),
        note='No dynamics stepped. Passing does not establish contact or PD equivalence.')
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2)); print(json.dumps(result, indent=2))
    if not result['passed']:
        raise SystemExit('接口检查未通过；不要把闭环失败归因为策略鲁棒性')


if __name__ == '__main__':
    main()
