"""用 G1 npz 的 body_pos_w/body_quat_w 对 X2 做位置 IK。

第一版：position-only，root 取 G1 pelvis 的缩放位置/朝向，关节用 DLS 求解。
输出 X2 格式 npz，可直接给 scripts/analysis/view_lafan_mujoco.py 验收。
"""

import argparse
import json
import math

import mujoco
import numpy as np

G1_XML = (
    "/home/panda/robotics_ws/x2_style_mimic/AMP_mjlab/"
    "src/assets/robots/unitree_g1/xmls/g1.xml"
)
X2_XML = (
    "/home/panda/robotics_ws/retarget/GMR/assets/agibot_x2/"
    "x2_umr_stable_reproduction.floating_mjcf.xml"
)

# (G1 body, X2 body, weight)
PAIRS = [
    ("pelvis", "pelvis", 2.0),
    ("left_knee_link", "left_knee_link", 1.0),
    ("left_ankle_roll_link", "left_ankle_roll_link", 2.0),
    ("left_elbow_link", "left_elbow_link", 0.5),
    ("left_wrist_roll_link", "left_wrist_roll_link", 1.0),
    ("right_knee_link", "right_knee_link", 1.0),
    ("right_ankle_roll_link", "right_ankle_roll_link", 2.0),
    ("right_elbow_link", "right_elbow_link", 0.5),
    ("right_wrist_roll_link", "right_wrist_roll_link", 1.0),
    ("torso_link", "torso_link", 1.0),
]


def quat_xyzw_to_wxyz(q):
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def quat_wxyz_to_xyzw(q):
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)


def quat_to_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", required=True, help="G1 npz")
    ap.add_argument("--g1-xml", default=G1_XML)
    ap.add_argument("--x2-xml", default=X2_XML)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=0, help="只跑前 N 帧，0=全部")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--damping", type=float, default=1e-3)
    ap.add_argument("--scale", type=float, default=0.0, help="0=按腿长自动")
    args = ap.parse_args()

    d = np.load(args.motion)
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    g1_pos = np.asarray(d["body_pos_w"], dtype=np.float64)
    g1_quat = np.asarray(d["body_quat_w"], dtype=np.float64)
    n_frames = len(g1_pos)
    if args.frames > 0:
        n_frames = min(n_frames, args.frames)

    g1 = mujoco.MjModel.from_xml_path(args.g1_xml)
    x2 = mujoco.MjModel.from_xml_path(args.x2_xml)
    g1_data = mujoco.MjData(g1)
    x2_data = mujoco.MjData(x2)

    # G1 npz 的 body 顺序 = G1 MJCF 去掉 world
    g1_names = [g1.body(i).name for i in range(1, g1.nbody)]
    g1_idx = {n: i for i, n in enumerate(g1_names)}
    x2_idx = {x2.body(i).name: i for i in range(x2.nbody)}

    pairs = [(g1_idx[a], x2_idx[b], w) for a, b, w in PAIRS]

    # X2 默认姿态，用于算腿长
    mujoco.mj_forward(x2, x2_data)
    x2_leg = np.linalg.norm(
        x2_data.xpos[x2_idx["left_ankle_roll_link"]]
        - x2_data.xpos[x2_idx["pelvis"]]
    )
    g1_leg = np.linalg.norm(
        g1_pos[0, g1_idx["left_ankle_roll_link"]]
        - g1_pos[0, g1_idx["pelvis"]]
    )
    scale = args.scale if args.scale > 0 else (x2_leg / max(g1_leg, 1e-6))
    print(f"leg lengths: g1={g1_leg:.3f} x2={x2_leg:.3f} scale={scale:.3f}")

    # X2 qpos：free 7 + hinge
    free_adr = int(x2.jnt_qposadr[
        [j for j in range(x2.njnt) if x2.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]
    ])
    hinge = [j for j in range(x2.njnt) if x2.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    hinge_adr = np.array([int(x2.jnt_qposadr[j]) for j in hinge])
    hinge_lo = np.array([x2.jnt_range[j, 0] for j in hinge])
    hinge_hi = np.array([x2.jnt_range[j, 1] for j in hinge])
    hinge_names = [x2.joint(j).name for j in hinge]

    q_joint = np.zeros(len(hinge))
    root_pos = np.zeros((n_frames, 3))
    root_quat = np.zeros((n_frames, 3, 4))  # 3x? placeholder
    root_quat = np.zeros((n_frames, 4))
    out_joint = np.zeros((n_frames, len(hinge)))
    out_body_pos = np.zeros((n_frames, x2.nbody - 1, 3))
    out_body_quat = np.zeros((n_frames, x2.nbody - 1, 4))

    for t in range(n_frames):
        p_g1 = g1_pos[t]
        q_g1 = quat_xyzw_to_wxyz(g1_quat[t, g1_idx["pelvis"]])
        pelvis = p_g1[g1_idx["pelvis"]]
        rot = quat_to_mat(q_g1)

        # root：G1 pelvis 缩放到 X2
        rp = pelvis * scale
        x2_data.qpos[free_adr : free_adr + 3] = rp
        x2_data.qpos[free_adr + 3 : free_adr + 7] = q_g1
        x2_data.qpos[hinge_adr] = q_joint

        for _ in range(args.iters):
            mujoco.mj_forward(x2, x2_data)
            err = []
            jac = []
            for gi, xi, w in pairs:
                target = pelvis * scale + rot @ ((p_g1[gi] - pelvis) * scale)
                cur = x2_data.xpos[xi]
                err.extend((target - cur) * w)
                jp = np.zeros((3, x2.nv))
                mujoco.mj_jacBody(x2, x2_data, jp, None, xi)
                jac.append(jp[:, 6:] * w)

            e = np.asarray(err)
            J = np.vstack(jac)
            dq = J.T @ np.linalg.solve(
                J @ J.T + args.damping * np.eye(J.shape[0]), e
            )
            q_joint = np.clip(q_joint + dq, hinge_lo, hinge_hi)
            x2_data.qpos[hinge_adr] = q_joint

        mujoco.mj_forward(x2, x2_data)
        root_pos[t] = x2_data.qpos[free_adr : free_adr + 3]
        root_quat[t] = x2_data.qpos[free_adr + 3 : free_adr + 7]
        out_joint[t] = q_joint
        out_body_pos[t] = x2_data.xpos[1:]
        out_body_quat[t] = x2_data.xquat[1:]

    # 速度：有限差分
    dt = 1.0 / fps
    root_vel_w = np.gradient(root_pos, dt, axis=0)
    root_ang_w = np.zeros_like(root_vel_w)
    for i in range(1, n_frames):
        q0 = quat_xyzw_to_wxyz(quat_wxyz_to_xyzw(root_quat[i - 1]))
        q1 = quat_xyzw_to_wxyz(quat_wxyz_to_xyzw(root_quat[i]))
        # small-angle angular velocity
        dq = (q1 - q0) / dt
        root_ang_w[i] = 2.0 * np.array([dq[1], dq[2], dq[3]])

    joint_vel = np.gradient(out_joint, dt, axis=0)

    body_names = [x2.body(i).name for i in range(1, x2.nbody)]
    policy_names = [
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
        "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint", "left_elbow_joint",
        "left_wrist_yaw_joint", "left_wrist_pitch_joint", "left_wrist_roll_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint", "right_elbow_joint",
        "right_wrist_yaw_joint", "right_wrist_pitch_joint", "right_wrist_roll_joint",
    ]
    name_to_i = {n: i for i, n in enumerate(hinge_names)}
    policy_indices = np.array([name_to_i[n] for n in policy_names], dtype=np.int64)

    q = root_quat  # wxyz
    quat_xyzw = np.stack([q[:, 1], q[:, 2], q[:, 3], q[:, 0]], axis=1)

    out = dict(
        time_s=np.arange(n_frames) * dt,
        joint_names=np.array(hinge_names),
        policy_joint_names=np.array(policy_names),
        policy_joint_indices=policy_indices,
        root_pos_w=root_pos,
        root_quat_xyzw=quat_xyzw,
        root_lin_vel_w=root_vel_w,
        root_ang_vel_w=root_ang_w,
        root_lin_vel_b=np.zeros_like(root_vel_w),
        root_ang_vel_b=np.zeros_like(root_ang_w),
        projected_gravity_b=np.zeros((n_frames, 3)),
        joint_pos=out_joint,
        joint_vel=joint_vel,
        policy_joint_pos=out_joint[:, policy_indices],
        policy_joint_vel=joint_vel[:, policy_indices],
        body_names=np.array(body_names),
        body_pos_w=out_body_pos,
        body_quat_xyzw=np.stack(
            [out_body_quat[..., 1], out_body_quat[..., 2],
             out_body_quat[..., 3], out_body_quat[..., 0]], axis=-1
        ),
        joint_hard_limits=np.stack([hinge_lo, hinge_hi], axis=1),
        metadata_json=json.dumps(
            {
                "source": args.motion,
                "scale": scale,
                "method": "g1_position_ik",
                "frames": n_frames,
                "fps": fps,
            }
        ),
    )
    np.savez_compressed(args.out, **out)
    print(f"saved {args.out} frames={n_frames} scale={scale:.3f}")


if __name__ == "__main__":
    main()
