"""从 C98 交接包重建静态卧姿。由 MuJoCo 离线筛选，训练不需要原始日志。"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim2sim_v140/scripts"))
from sim2sim_native_pd_candidate import NativePdRobot, app, load_candidate_model

ASSETS = ROOT / "source/x2_style_mimic/x2_style_mimic/assets/robots/x2_ultra_v140"
HOLDOUT = {"prep_0hywytrd", "prep_cuvf7hi8"}
SEED = 10100


def quat_product(a, b):
    result = np.empty(4)
    mj.mju_mulQuat(result, a, b)
    return result / np.linalg.norm(result)


def initial_pose(model, data, robot, q, torso):
    # 先用正向运动学获得相对姿态，再由胸部 IMU 反解骨盆。MuJoCo 使用 wxyz。
    mj.mj_resetData(model, data)
    data.qpos[robot.qids] = q
    data.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
    mj.mj_forward(model, data)
    relative = data.body("torso_link").xquat.copy()
    data.qpos[3:7] = quat_product(torso, relative * [1, -1, -1, -1])
    mj.mj_forward(model, data)
    # 利用碰撞几何的最低点重建地面高度，排除纯视觉网格。
    floor = np.inf
    for i in np.flatnonzero(((model.geom_contype | model.geom_conaffinity) != 0) & (model.geom_bodyid != 0)):
        axis = data.geom_xmat[i, 6:]
        if model.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[i]
            start = model.mesh_vertadr[mesh]
            dz = (model.mesh_vert[start:start + model.mesh_vertnum[mesh]] @ axis).min()
        elif model.geom_type[i] == mj.mjtGeom.mjGEOM_BOX:
            dz = -abs(axis) @ model.geom_size[i]
        else:
            raise ValueError("未知碰撞几何")
        floor = min(floor, data.geom_xpos[i, 2] + dz)
    data.qpos[2] = .001 - floor
    mj.mj_forward(model, data)
    return np.r_[0., 0., data.qpos[2], data.qpos[4:7], data.qpos[3]]


def replay(model, data, robot, q, torso):
    pose = initial_pose(model, data, robot, q, torso)
    if not .04 < pose[2] < .28 or np.min(data.contact.dist, initial=0.) < -.005:
        return None
    data.ctrl[robot.actuators] = q
    # 实机无根高度，直接落下会引入十几厘米的虚假落差。先沉降，再重建接地高度。
    mj.mj_step(model, data, nstep=750)
    if (not np.isfinite(data.qpos).all() or not .04 < data.qpos[2] < .25
            or np.linalg.norm(data.qvel[:3]) > .12 or abs(data.body('torso_link').xmat[8]) > .65):
        return None
    settled = np.clip(data.qpos[robot.qids], *np.asarray(robot.meta["position_limits"]).T)
    chest = data.body("torso_link").xquat.copy()
    pose = initial_pose(model, data, robot, settled, chest)
    if not .04 < pose[2] < .25 or np.min(data.contact.dist, initial=0.) < -.005:
        return None
    data.ctrl[robot.actuators] = settled
    peaks = np.zeros(4)
    for _ in range(100):
        mj.mj_step(model, data, nstep=5)
        peaks = np.maximum(peaks, [
            np.linalg.norm(data.qvel[:3]), np.linalg.norm(data.qvel[3:6]),
            abs(data.qvel[robot.vids]).max(), -np.min(data.contact.dist, initial=0.),
        ])
    if (not np.isfinite(peaks).all() or (peaks > [2., 10., 25., .015]).any()
            or not .04 < data.qpos[2] < .25 or abs(data.body("torso_link").xmat[8]) > .65
            or not np.any(model.geom_bodyid[data.contact.geom] == 0)):
        return None
    return pose, settled, peaks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        resets = json.loads(archive.read("resets.json"))
        meta = json.loads(archive.read("deployment.json"))
    names = meta["joint_names"]
    order = [resets["joint_names"].index(n) for n in names]
    model = load_candidate_model(app.DEFAULT_MODEL)
    model.opt.timestep = .002
    # 固定关节目标复播，不调用 Actor 和动作历史。
    robot = NativePdRobot(model, dict(meta, last_action_mode="raw"))
    data = mj.MjData(model)
    lo, hi = np.asarray(meta["position_limits"]).T
    rng = np.random.default_rng(SEED)
    rows = []
    # 各轴独立扰动，左右臂可独立变化。幅度以度表示。
    amplitude = np.deg2rad([next((v for k, v in [
        ("shoulder", 20), ("elbow", 16), ("wrist", 12), ("waist", 5),
        ("hip", 6), ("knee", 6), ("head", 0)
    ] if k in n), 3) for n in names])
    for state in resets["states"]:
        session = state["session"]
        held = session in HOLDOUT
        raw = np.asarray(state["q_rad"])[order]
        torso = np.asarray(state["torso_xyzw"])[[3, 0, 1, 2]]
        count = 0
        for attempt in range(600):
            q = raw.copy()
            target = torso
            if attempt:
                scale = rng.uniform(.3, 1.)
                q += rng.uniform(-1, 1, len(q)) * amplitude * scale
                rot = np.empty(4)
                mj.mju_euler2Quat(rot, np.deg2rad(rng.uniform(-3, 3, 3)), 'xyz')
                target = quat_product(torso, rot)
            q = np.clip(q, lo, hi)
            result = replay(model, data, robot, q, target)
            if not attempt:
                print(session, 'max_clip_rad', abs(q-raw).max(), 'base', result is not None, flush=True)
            if result is None:
                continue
            pose, settled, peaks = result
            rows.append((session, held, attempt == 0, pose, settled, peaks, raw, q, target[[1,2,3,0]]))
            count += int(attempt != 0)
            if count == 48:
                break
        print(session, 'variants', count, flush=True)
    hashes = {str(p.relative_to(ASSETS)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in ASSETS.rglob('*') if p.suffix.lower() in {'.usd','.usda','.usdc','.stl','.obj','.ply'}}
    info = dict(schema='x2_real_static_v1', seed=SEED, asset_hashes=hashes, step_dt=.02,
                root_frame='link_origin', quat_order='xyzw', replay_s=1., replay_engine='MuJoCo',
                source_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest())
    keys = ['session','holdout','base','root_pose','joint_pos','peaks','measured_q','seed_q','seed_torso_xyzw']
    np.savez_compressed(args.output, metadata_json=json.dumps(info), joint_names=names,
                        **dict(zip(keys, map(np.asarray, zip(*rows)))))


if __name__ == "__main__":
    main()
