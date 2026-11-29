"""在 MuJoCo 中查看 AMASS SMPL-X `stageii.npz`，只显示人体 mesh，不做 retarget。

用法：
  /home/panda/miniconda3/envs/umr/bin/python scripts/analysis/view_amass_smplx.py \
    --motion /home/panda/robotics_ws/retarget/motion_data/BML/BMLmovi/Subject_42_F_MoSh/Subject_42_F_1_stageii.npz
"""

import argparse

import mujoco
import mujoco.viewer
import numpy as np
import smplx
import torch

# smplx.create 会在 model_path 下再拼 "smplx/"，所以这里传 body_models 的父目录
DEFAULT_MODEL_DIR = (
    "/home/panda/robotics_ws/retarget/GMR/assets/body_models"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", required=True)
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--loop", action="store_true", default=True)
    ap.add_argument("--no-loop", dest="loop", action="store_false")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--record", default=None, help="录制 mp4 路径")
    ap.add_argument("--record-width", type=int, default=480)
    ap.add_argument("--record-stride", type=int, default=1)
    args = ap.parse_args()

    d = np.load(args.motion)
    gender = str(np.asarray(d["gender"]).reshape(-1)[0])
    fps = float(np.asarray(d["mocap_frame_rate"]).reshape(-1)[0])
    trans = torch.tensor(d["trans"], dtype=torch.float32)
    root_orient = torch.tensor(d["root_orient"], dtype=torch.float32)
    pose_body = torch.tensor(d["pose_body"], dtype=torch.float32)
    pose_hand = torch.tensor(d["pose_hand"], dtype=torch.float32)
    pose_jaw = torch.tensor(d["pose_jaw"], dtype=torch.float32)
    pose_eye = torch.tensor(d["pose_eye"], dtype=torch.float32)
    betas = torch.tensor(np.asarray(d["betas"]), dtype=torch.float32)
    n = len(trans)
    if args.max_frames:
        n = min(n, args.max_frames)

    model = smplx.create(
        args.model_dir,
        model_type="smplx",
        gender=gender,
        num_betas=len(betas),
        use_pca=False,
        flat_hand_mean=True,
    )
    model.eval()

    # 一次性生成全部 mesh，并把脚底放到 z=0
    print(f"motion={args.motion}\ngender={gender} fps={fps:.0f} frames={n}")
    with torch.no_grad():
        # 注意：smplx 的 forward 参数名不是 AMASS 的字段名
        #   root_orient -> global_orient, pose_body -> body_pose
        #   pose_hand[90] -> left_hand_pose[45] + right_hand_pose[45]
        #   pose_jaw -> jaw_pose, pose_eye[6] -> leye_pose[3] + reye_pose[3]
        out = model(
            transl=trans[:n],
            global_orient=root_orient[:n],
            body_pose=pose_body[:n],
            left_hand_pose=pose_hand[:n, :45],
            right_hand_pose=pose_hand[:n, 45:],
            jaw_pose=pose_jaw[:n],
            leye_pose=pose_eye[:n, :3],
            reye_pose=pose_eye[:n, 3:],
            betas=betas.unsqueeze(0).expand(n, -1),
        )
        # AMASS 的 root_orient 已把 SMPL-X 的 y-up 转到世界 z-up，
        # 这里不能再旋转，否则人会躺下。
        verts = out.vertices.numpy()

    # 用第一帧脚底最低点做地面偏移
    foot_offset = float(verts[0, :, 2].min())
    verts[:, :, 2] -= foot_offset
    print(f"foot offset {foot_offset:.3f} m; floor at z=0")

    faces = np.asarray(model.faces, dtype=np.int32)

    # MuJoCo 模型：地面 + 一个 mesh geom
    spec = mujoco.MjSpec()
    spec.worldbody.add_light(name="light", pos=[0, -3, 3], dir=[0, 0, -1])
    floor = spec.worldbody.add_geom(name="floor")
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [10.0, 10.0, 0.1]
    floor.rgba = [0.6, 0.6, 0.6, 1.0]
    mesh = spec.add_mesh(name="body", uservert=verts[0].ravel(), userface=faces.ravel())
    geom = spec.worldbody.add_geom(name="body")
    geom.type = mujoco.mjtGeom.mjGEOM_MESH
    geom.meshname = "body"
    m = spec.compile()
    data = mujoco.MjData(m)

    mesh_id = m.mesh("body").id
    vert_adr = int(m.mesh_vertadr[mesh_id])
    vert_num = int(m.mesh_vertnum[mesh_id])
    if vert_num != verts.shape[1]:
        raise RuntimeError(f"mesh vertnum {vert_num} != smplx {verts.shape[1]}")

    fps = fps if fps > 0 else 120.0
    dt = 1.0 / (fps * max(args.speed, 1e-6))
    start = max(0, int(args.start * fps))
    pelvis = verts[:, 0, :].mean(axis=0)  # not exactly pelvis, only for camera

    if args.record:
        import imageio

        w = args.record_width
        frames = []
        for i in range(start, n, max(1, args.record_stride)):
            # MuJoCo 不会重新上传改过的 mesh_vert，必须每帧新建 mesh 并 compile
            spec = mujoco.MjSpec()
            spec.worldbody.add_light(name="light", pos=[0, -3, 3], dir=[0, 0, -1])
            fl = spec.worldbody.add_geom(name="floor")
            fl.type = mujoco.mjtGeom.mjGEOM_PLANE
            fl.size = [20.0, 20.0, 0.1]
            fl.rgba = [0.6, 0.6, 0.6, 1.0]
            spec.add_mesh(name="body2", uservert=verts[i].ravel(), userface=faces.ravel())
            gg = spec.worldbody.add_geom(name="body2")
            gg.type = mujoco.mjtGeom.mjGEOM_MESH
            gg.meshname = "body2"
            mm = spec.compile()
            dd = mujoco.MjData(mm)
            mujoco.mj_forward(mm, dd)
            rr = mujoco.Renderer(mm, w, w)
            cam = mujoco.MjvCamera()
            cam.lookat[:] = verts[i].mean(axis=0)
            cam.distance = 3.5
            cam.elevation = -10.0
            cam.azimuth = 90.0
            rr.update_scene(dd, camera=cam)
            frames.append(rr.render())
            rr.close()
        out_fps = (fps / max(1, args.record_stride)) * max(args.speed, 1e-6)
        out_fps = min(out_fps, 60.0)
        imageio.mimsave(args.record, frames, fps=out_fps, macro_block_size=None)
        print(f"recorded {args.record} frames={len(frames)} fps={out_fps:.1f}")
        return

    with mujoco.viewer.launch_passive(m, data) as viewer:
        viewer.cam.distance = 3.0
        viewer.cam.elevation = -15.0
        viewer.cam.azimuth = 90.0

        i = start
        while viewer.is_running():
            m.mesh_vert[vert_adr : vert_adr + vert_num] = verts[i]
            mujoco.mj_forward(m, data)
            center = verts[i].mean(axis=0)
            viewer.cam.lookat[:] = center
            viewer.sync()
            import time

            time.sleep(dt)
            i += 1
            if i >= n:
                if not args.loop:
                    break
                i = start


if __name__ == "__main__":
    main()
