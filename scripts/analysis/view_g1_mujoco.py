"""在 MuJoCo 中播放 AMP_mjlab 的 G1 npz 参考动作。

用法：
  /home/panda/miniconda3/envs/mujoco/bin/python scripts/analysis/view_g1_mujoco.py \
    --motion /home/panda/robotics_ws/x2_style_mimic/AMP_mjlab/src/assets/motions/g1/amp/WalkandRun/idle_turn_270_001__A048.npz

G1 npz 字段：
  fps, joint_pos [T, n_joint], body_pos_w [T, n_body, 3],
  body_quat_w [T, n_body, 4] (xyzw)
"""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

DEFAULT_XML = (
    "/home/panda/robotics_ws/x2_style_mimic/AMP_mjlab/"
    "src/assets/robots/unitree_g1/xmls/scene_g1.xml"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", required=True)
    ap.add_argument("--xml", default=DEFAULT_XML)
    ap.add_argument("--loop", action="store_true", default=True)
    ap.add_argument("--no-loop", dest="loop", action="store_false")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--follow", action="store_true", default=True)
    args = ap.parse_args()

    d = np.load(args.motion)
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    joint_pos = np.asarray(d["joint_pos"], dtype=np.float64)
    body_pos = np.asarray(d["body_pos_w"], dtype=np.float64)
    body_quat = np.asarray(d["body_quat_w"], dtype=np.float64)

    m = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(m)

    # 自由关节（root）的 qpos 地址
    free_ids = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    if len(free_ids) != 1:
        raise RuntimeError(f"期望 1 个自由关节，实际 {len(free_ids)}")
    free_adr = int(m.jnt_qposadr[free_ids[0]])

    hinge_ids = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    hinge_adr = [int(m.jnt_qposadr[j]) for j in hinge_ids]
    n_hinge = len(hinge_adr)

    if joint_pos.shape[1] != n_hinge:
        raise RuntimeError(
            f"joint_pos 维数 {joint_pos.shape[1]} 与 MJCF hinge 关节数 {n_hinge} 不一致；"
            "请检查关节顺序/模型。"
        )

    n_frames = min(len(joint_pos), len(body_pos), len(body_quat))
    if n_frames == 0:
        raise RuntimeError("空动作")
    print(
        f"motion={args.motion}\nfps={fps:.0f} frames={n_frames} "
        f"hinge={n_hinge} free_adr={free_adr}"
    )

    start = max(0, int(args.start * fps))
    dt = 1.0 / (fps * max(args.speed, 1e-6))

    with mujoco.viewer.launch_passive(m, data) as viewer:
        # 初始相机跟随 root
        viewer.cam.distance = 4.0
        viewer.cam.elevation = -20.0
        viewer.cam.azimuth = 90.0
        viewer.cam.lookat[:] = body_pos[start, 0]

        t = start
        while viewer.is_running():
            p = body_pos[t, 0]
            q = body_quat[t, 0]  # xyzw
            data.qpos[free_adr : free_adr + 3] = p
            data.qpos[free_adr + 3 : free_adr + 7] = [q[3], q[0], q[1], q[2]]
            for k, adr in enumerate(hinge_adr):
                data.qpos[adr] = joint_pos[t, k]

            mujoco.mj_forward(m, data)
            if args.follow:
                viewer.cam.lookat[:] = p
            viewer.sync()

            time.sleep(dt)
            t += 1
            if t >= n_frames:
                if not args.loop:
                    break
                t = start


if __name__ == "__main__":
    main()
