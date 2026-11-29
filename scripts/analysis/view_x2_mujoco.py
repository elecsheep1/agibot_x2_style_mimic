"""在 MuJoCo 中播放 X2 retarget npz。

用法：
  /home/panda/miniconda3/envs/mujoco/bin/python scripts/analysis/view_x2_mujoco.py \
    --motion /tmp/g1_idle_x2_ik.npz
"""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

DEFAULT_XML = (
    "/home/panda/robotics_ws/retarget/GMR/assets/agibot_x2/"
    "x2_umr_stable_reproduction.floating_mjcf.xml"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", required=True)
    ap.add_argument("--xml", default=DEFAULT_XML)
    ap.add_argument("--loop", action="store_true", default=True)
    ap.add_argument("--no-loop", dest="loop", action="store_false")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--start", type=float, default=0.0)
    args = ap.parse_args()

    d = np.load(args.motion)
    t = np.asarray(d["time_s"], dtype=np.float64)
    fps = 1.0 / max(float(t[1] - t[0]), 1e-6) if len(t) > 1 else 50.0
    root_pos = np.asarray(d["root_pos_w"], dtype=np.float64)
    root_quat = np.asarray(d["root_quat_xyzw"], dtype=np.float64)  # xyzw
    joint_pos = np.asarray(d["joint_pos"], dtype=np.float64)
    joint_names = [str(x) for x in d["joint_names"]]

    m = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(m)

    free_ids = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    free_adr = int(m.jnt_qposadr[free_ids[0]])
    hinge_ids = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    hinge_names = [m.joint(j).name for j in hinge_ids]
    hinge_adr = np.array([int(m.jnt_qposadr[j]) for j in hinge_ids])

    name_to_col = {n: i for i, n in enumerate(joint_names)}
    cols = np.array([name_to_col[n] for n in hinge_names])
    n_frames = min(len(root_pos), len(joint_pos), len(root_quat))

    print(
        f"motion={args.motion}\nfps={fps:.0f} frames={n_frames} "
        f"hinge={len(hinge_ids)} free_adr={free_adr}"
    )

    start = max(0, int(args.start * fps))
    dt = 1.0 / (fps * max(args.speed, 1e-6))

    with mujoco.viewer.launch_passive(m, data) as viewer:
        viewer.cam.distance = 4.0
        viewer.cam.elevation = -20.0
        viewer.cam.azimuth = 90.0
        viewer.cam.lookat[:] = root_pos[start]

        i = start
        while viewer.is_running():
            q = root_quat[i]
            data.qpos[free_adr : free_adr + 3] = root_pos[i]
            data.qpos[free_adr + 3 : free_adr + 7] = [q[3], q[0], q[1], q[2]]
            data.qpos[hinge_adr] = joint_pos[i, cols]
            mujoco.mj_forward(m, data)
            viewer.cam.lookat[:] = root_pos[i]
            viewer.sync()
            time.sleep(dt)
            i += 1
            if i >= n_frames:
                if not args.loop:
                    break
                i = start


if __name__ == "__main__":
    main()
