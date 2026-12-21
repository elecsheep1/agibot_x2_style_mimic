"""X2 起身策略 MuJoCo 闭环：中文注释与 Microduck 入口保持相同风格。

策略每 20 ms 更新目标；PD 每个物理步重算。默认零辅助、无额外延迟、无随机化。
只验证仿真，不包含任何实机通信。
"""
import argparse
from collections import deque
from contextlib import nullcontext
from datetime import datetime
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import onnxruntime as ort

from x2_runtime import ROOT, DEFAULT_BUNDLE, DEFAULT_MODEL, RobotInterface, load_bundle, lookup, sha256


def load_simulation_model(path):
    """候选诊断可替换此加载钩子；正式入口始终直接加载原文件。"""
    return mujoco.MjModel.from_xml_path(str(path))


def contact_metrics(model, data):
    """读取真实接触求解结果；地面和自身接触分开，不把撑地计为自碰撞。"""
    by_body = np.zeros((model.nbody, 3)); own = {}; minimum = 0.
    for i in range(data.ncon):
        c = data.contact[i]; a, b = model.geom_bodyid[[c.geom1, c.geom2]]
        force = np.zeros(6); mujoco.mj_contactForce(model, data, i, force)
        vector = c.frame.reshape(3, 3).T @ force[:3]
        minimum = min(minimum, float(c.dist))
        if a == 0 and b != 0:
            by_body[b] += vector
        elif b == 0 and a != 0:
            by_body[a] -= vector
        elif a != b:
            pair = tuple(sorted((int(a), int(b))))
            # 先按刚体对合并各接触点，再取力模长，不把一个刚体对重复计数。
            own[pair] = own.get(pair, np.zeros(3)) + (vector if a < b else -vector)
    pairs = sorted([(float(np.linalg.norm(v)), a, b) for (a, b), v in own.items()], reverse=True)
    return by_body, pairs, minimum


def stand_clearance(model, data):
    """只给默认站立测试消除初始穿地；状态库/动作出生不做此自动修正。"""
    minimum = np.inf
    for geom in range(model.ngeom):
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        kind = model.geom_type[geom]; position = data.geom_xpos[geom]
        rotation = data.geom_xmat[geom].reshape(3, 3)
        if kind == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]; start = model.mesh_vertadr[mesh]; count = model.mesh_vertnum[mesh]
            vertices = model.mesh_vert[start:start + count] @ rotation.T + position
            z = vertices[:, 2].min()
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            z = position[2] - model.geom_size[geom, 0]
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            z = position[2] - np.abs(rotation[2]) @ model.geom_size[geom]
        elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
            radius, half_length = model.geom_size[geom, :2]
            z = position[2] - radius * np.linalg.norm(rotation[2, :2]) - half_length * abs(rotation[2, 2])
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            radius, half_length = model.geom_size[geom, :2]
            z = position[2] - radius - half_length * abs(rotation[2, 2])
        else:
            raise ValueError('默认站姿净空计算遇到未实现的碰撞几何')
        minimum = min(minimum, float(z))
    return minimum


def initial_state(args, meta):
    names = meta['joint_names']; qd = np.zeros(len(names)); velocity = np.zeros(6)
    if args.init == 'stand':
        return np.array(meta['stand_root_pose']), np.array(meta['default_joint_pos']), velocity, qd
    if args.init == 'motion':
        manifest = Path(meta['manifest_file']); motions = json.loads(manifest.read_text())['motions']
        if not 0 <= args.motion_id < len(motions):
            raise ValueError('motion-id 超出清单范围')
        path = manifest.parent / motions[args.motion_id]['file']
        with np.load(path, allow_pickle=False) as z:
            if not 0 <= args.frame < len(z['joint_pos']):
                raise ValueError('参考帧超出范围')
            order = [z['joint_names'].tolist().index(n) for n in names]
            pose = np.r_[z['root_pos_w'][args.frame], z['root_quat_xyzw'][args.frame]].astype(float)
            pose[:2] = 0.; pose[2] += .01
            if args.frame != 0 and not args.zero_velocity:
                velocity = np.r_[z['root_lin_vel_w'][args.frame], z['root_ang_vel_w'][args.frame]]
                qd = z['joint_vel'][args.frame, order]
            return pose, z['joint_pos'][args.frame, order], velocity, qd
    if args.bank is None:
        raise ValueError('状态库回放必须显式提供与 v140 资产匹配的 --bank')
    if args.bank_row is None:
        raise ValueError('状态库出生必须明确提供 --bank-row')
    with np.load(args.bank, allow_pickle=False) as z:
        metadata = json.loads(str(z['metadata_json'].item()))
        if metadata.get('schema') != 'x2_fallen_bank_v1' or metadata.get('quat_order') != 'xyzw':
            raise ValueError('仅接受已验证的静态倒地状态库 v1')
        row = args.bank_row
        if not 0 <= row < len(z['root_pose']):
            raise ValueError('bank-row 超出范围')
        if int(z['split'][row]) != (1 if args.split == 'holdout' else 0):
            raise ValueError('指定状态不属于请求的 train/holdout 分组')
        order = [z['joint_names'].tolist().index(n) for n in names]
        pose = z['root_pose'][row].astype(float).copy(); pose[:2] = 0.
        return pose, z['joint_pos'][row, order], z['root_velocity'][row], z['joint_vel'][row, order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--interface-report', type=Path, default=ROOT / 'reports/interface_check.json')
    parser.add_argument('--mode', choices=['pd', 'policy'], default='policy')
    parser.add_argument('--init', choices=['stand', 'motion', 'bank'], default='motion')
    parser.add_argument('--motion-id', type=int, default=0)
    parser.add_argument('--frame', type=int, default=0)
    parser.add_argument('--zero-velocity', action='store_true')
    parser.add_argument('--bank', type=Path, default=None)
    parser.add_argument('--bank-row', type=int)
    parser.add_argument('--split', choices=['holdout', 'train'], default='holdout')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--max-distance', type=float, default=None, help='可选离出生原点的水平距离上限；默认不因越界退出')
    parser.add_argument('--duration', type=float, default=None, help='可选运行秒数；默认持续运行直到关闭窗口或 Ctrl+C')
    parser.add_argument('--dt', type=float, default=.002)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args(); meta = load_bundle(args.bundle)
    if args.max_distance is not None and (not np.isfinite(args.max_distance) or args.max_distance <= 0):
        parser.error('max-distance 必须为有限正数')
    if args.duration is not None and (not np.isfinite(args.duration) or args.duration <= 0):
        parser.error('duration 必须为有限正数')
    if not np.isfinite(args.dt) or args.dt <= 0:
        parser.error('dt 必须为有限正数')
    max_steps = None if args.duration is None else int(np.ceil(args.duration / args.dt))
    decimation = round(meta['control_dt'] / args.dt)
    if decimation < 1 or not np.isclose(args.dt * decimation, meta['control_dt']):
        parser.error('物理 dt 必须整除策略周期 0.02 秒')
    # 模型或策略换版后必须重做接口检查，避免拿过期的通过报告放行。
    check = json.loads(args.interface_report.read_text())
    if not check['passed'] or check.get('model_sha256') != sha256(args.model) or check.get('checkpoint_sha256') != meta['checkpoint_sha256']:
        parser.error('接口检查未通过或已过期，请先运行 check_interface.py')
    model = load_simulation_model(args.model); model.opt.timestep = args.dt
    data = mujoco.MjData(model); robot = RobotInterface(model, meta)
    pose, q, velocity, qd = initial_state(args, meta)
    robot.reset_state(data, pose, q, velocity, qd)
    if args.init == 'stand':
        # 默认立姿将最低碰撞点放在地面上方 2 mm，不用固定根高度猜脚底位置。
        pose[2] += .002 - stand_clearance(model, data)
        robot.reset_state(data, pose, q, velocity, qd)
    session = ort.InferenceSession(str(args.bundle / 'policy.onnx'), providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    if session.get_inputs()[0].shape[-1] != 465 or session.get_outputs()[0].shape[-1] != 29:
        raise ValueError('ONNX 输入输出维度与控制接口不一致')
    torso = lookup(model, mujoco.mjtObj.mjOBJ_BODY, 'torso_link')
    feet = [lookup(model, mujoco.mjtObj.mjOBJ_BODY, n + '_ankle_roll_link') for n in ('left', 'right')]
    knee_ids = [meta['joint_names'].index(n + '_knee_joint') for n in ('left', 'right')]
    # Isaac 当前 lazy_sensor_update=True：脚底历史在控制步被读取时刷新，取最近3次的最大力。
    # 实测见 sensor_history_probe_active.json。不能用单个2ms瞬时脚力替代成功条件。
    history_length = int(meta.get('ground_contact_history_length', 3))
    foot_history = deque(maxlen=history_length)
    hold = maximum_hold = 0.; succeeded = False; first_success = None; traces = []; reason = 'duration'
    maxima = dict(ground_body_force_n=0., self_pair_force_n=0., root_speed_m_s=0., root_omega_rad_s=0.,
                  joint_limit_violation_rad=0., torque_clip_fraction=0.)
    request_peak = np.zeros_like(robot.effort)
    output_peak = request_peak.copy()
    over98 = request_peak.copy()
    saturated = request_peak.copy()
    any_sat = 0
    peaks = {}; step = 0; cfg = meta['success']; limits = np.asarray(meta['position_limits'])
    if not args.headless:
        from mujoco import viewer as mj_viewer
        context = mj_viewer.launch_passive(model, data)
    else:
        context = nullcontext(None)
    try:
        with context as viewer:
            if viewer is not None:
                viewer.cam.distance = 2.1; viewer.cam.elevation = -25
            while (max_steps is None or step < max_steps) and (viewer is None or viewer.is_running()):
                started = time.perf_counter()
                if step % decimation == 0:
                    obs = robot.observation(data)
                    if args.mode == 'policy':
                        robot.set_action(session.run(None, {input_name: obs})[0][0])
                    # pd 模式保持本次出生位置；不把默认站姿强行施加到倒地状态。
                unclipped, _ = robot.apply_pd(data)
                mujoco.mj_step(model, data); step += 1
                request = np.abs(unclipped)
                np.maximum(request_peak, request, out=request_peak)
                np.maximum(output_peak, np.abs(data.actuator_force[robot.actuators]), out=output_peak)
                over98 += request > .98 * robot.effort
                saturated += request > robot.effort
                any_sat += int(np.any(request > robot.effort))
                if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                    reason = 'nonfinite'; break
                ground, pairs, separation = contact_metrics(model, data)
                ground_norms = np.linalg.norm(ground, axis=1)
                current = dict(ground_body_force_n=float(ground_norms.max()),
                    self_pair_force_n=pairs[0][0] if pairs else 0.,
                    joint_limit_violation_rad=float(np.max(np.abs(data.qpos[robot.qids] - np.clip(data.qpos[robot.qids], limits[:, 0], limits[:, 1])))),
                    torque_clip_fraction=float(np.mean(np.abs(unclipped) > robot.effort)))
                for key, value in current.items():
                    if value > maxima[key]:
                        maxima[key] = value
                        peaks[key] = dict(time_s=float(data.time), value=value,
                            ground_body=mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(ground_norms.argmax())),
                            self_pair=([mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in pairs[0][1:]] if pairs else None),
                            minimum_separation_m=separation)
                if step % decimation == 0:
                    foot_history.append(ground_norms[feet].copy())
                    history_force = np.max(np.stack(foot_history), axis=0)
                    mujoco.mj_forward(model, data)
                    rotation, omega, origin_vel, com_vel = robot.root_motion(data)
                    maxima['root_speed_m_s'] = max(maxima['root_speed_m_s'], float(np.linalg.norm(origin_vel)))
                    maxima['root_omega_rad_s'] = max(maxima['root_omega_rad_s'], float(np.linalg.norm(omega)))
                    # 与 Isaac 相同的高度/姿态/速度/膝角/双脚接触阈值；COM 速度用于成功判断。
                    conditions = dict(height=bool(data.xpos[robot.root_body, 2] > cfg['minimum_height']),
                        root_tilt=bool(rotation[2, 2] > np.cos(cfg['maximum_tilt'])),
                        torso_tilt=bool(data.xmat[torso].reshape(3, 3)[2, 2] > np.cos(cfg['maximum_torso_tilt'])),
                        linear_speed=bool(np.linalg.norm(com_vel) < cfg['maximum_linear_speed']),
                        angular_speed=bool(np.linalg.norm(omega) < cfg['maximum_angular_speed']),
                        knees=bool(cfg.get('maximum_knee_angle') is None or np.max(np.abs(data.qpos[robot.qids][knee_ids])) < cfg['maximum_knee_angle']),
                        feet_contact=bool(np.all(history_force > cfg['force_threshold'])))
                    stable = all(conditions.values())
                    hold = hold + meta['control_dt'] if stable else 0.
                    maximum_hold = max(maximum_hold, hold)
                    if hold + 1e-8 >= cfg['hold_time'] and not succeeded:
                        succeeded = True; first_success = float(data.time)
                    traces.append(dict(t=float(data.time), root_pose=np.r_[data.xpos[robot.root_body], data.xquat[robot.root_body][[1, 2, 3, 0]]].tolist(),
                        root_velocity=np.r_[origin_vel, omega].tolist(), joint_pos=data.qpos[robot.qids].tolist(),
                        joint_target=robot.target.tolist(), hold_s=hold, stable_conditions=conditions,
                        foot_ground_force_n=ground_norms[feet].tolist(),
                        foot_ground_force_history_max_n=history_force.tolist(), com_velocity_w=com_vel.tolist()))
                    if step % round(1. / args.dt) == 0:
                        print(f't={data.time:.2f}s z={data.xpos[robot.root_body,2]:.3f} hold={hold:.2f}s self_peak={maxima["self_pair_force_n"]:.0f}N', flush=True)
                    if viewer is not None:
                        viewer.cam.lookat[:] = data.xpos[robot.root_body]; viewer.sync()
                    # 起身本来就会倒地，不使用 Microduck 的低高度/倾斜终止条件。
                    if args.max_distance is not None and np.linalg.norm(data.xpos[robot.root_body, :2]) > args.max_distance:
                        reason = 'out_of_bounds'; break
                if viewer is not None:
                    remaining = args.dt - (time.perf_counter() - started)
                    if remaining > 0:
                        time.sleep(remaining)
    except KeyboardInterrupt:
        reason = 'interrupted'
    # 用户关闭窗口不等于完成了指定时长，报告必须区分提前结束。
    if reason == 'duration' and (max_steps is None or step < max_steps):
        reason = 'viewer_closed'
    report = args.report or ROOT / 'reports' / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.json')
    report.parent.mkdir(parents=True, exist_ok=True)
    if report.exists():
        raise FileExistsError('报告路径已存在，拒绝覆盖')
    result = dict(complete=reason not in ('interrupted', 'nonfinite', 'viewer_closed'), reason=reason,
        checkpoint=meta['checkpoint'], checkpoint_sha256=meta['checkpoint_sha256'], model_sha256=sha256(args.model),
        init=args.init, motion_id=args.motion_id, frame=args.frame, bank_row=args.bank_row, mode=args.mode,
        physics_dt=args.dt, control_dt=meta['control_dt'], duration_s=float(data.time),
        controller_class=type(robot).__name__, deployment_overrides=getattr(robot, 'deployment_overrides', {}),
        contact_history_length=history_length, contact_history_sample_dt=meta['control_dt'],
        succeeded=succeeded, stable_at_end=hold + 1e-8 >= cfg['hold_time'], first_success_s=first_success,
        maximum_hold_s=maximum_hold, final_hold_s=hold, maxima=maxima, peaks=peaks,
        any_saturation_ms=any_sat * args.dt * 1000,
        torque=dict(request_peak_nm=request_peak.tolist(), output_peak_nm=output_peak.tolist(),
                    limit_nm=robot.effort.tolist(), over98_ms=(over98 * args.dt * 1000).tolist(),
                    saturated_ms=(saturated * args.dt * 1000).tolist()),
        joint_names=meta['joint_names'], traces=traces, residual_differences=meta['residual_differences'])
    report.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ('traces', 'joint_names')}, indent=2))
    print('完整报告：', report)
    if reason == 'nonfinite':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
