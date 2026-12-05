"""Convert named LAFAN1 BVH frame ranges to UMR-compatible SMPL-X clips."""
import argparse
import ast
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

HERE = Path('/home/panda/robotics_ws/retarget/motion_data/lafan1/umr_getup')
UMR = Path('/home/panda/robotics_ws/retarget/UMR')
sys.path.insert(0, str(UMR / 'scripts'))
sys.path.insert(0, '/home/panda/robotics_ws/retarget/GMR/general_motion_retargeting/utils')
from lafan_vendor.extract import read_bvh
from lafan_vendor.utils import quat_fk
from smplx_model_loader import build_smplx_model
from smplx.joint_names import JOINT_NAMES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bvh', type=Path, required=True)
    parser.add_argument('name', help='Example: fallAndGetUp1_subject1_1060_1150')
    parser.add_argument('--out-dir', type=Path, default=HERE / 'named_smplx')
    args = parser.parse_args()
    parts = args.name.rsplit('_', 2)
    if len(parts) != 3 or not all(p.isdigit() for p in parts[1:]):
        parser.error('Expected NAME_START_END')
    bvh = args.bvh
    if not bvh.is_file():
        parser.error(f'Missing original BVH: {bvh}')
    start, end = map(int, parts[1:])
    if start < 0 or end < start:
        parser.error('Invalid frame range')

    # Reuse the reviewed LAFAN-to-SMPL-X mapping and ten-beta body shape.
    namespace = {'np': np, 'torch': torch, 'R': R}
    tree = ast.parse((HERE / 'vendor/lafan_to_smplx.py').read_text())
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == 'get_smplx_local_joint':
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in {'lafan_frame_offsets', 'smplx_to_lafan_map', 'betas'}
            for target in node.targets
        ):
            keep.append(node)
    exec(compile(ast.Module(body=keep, type_ignores=[]), 'reviewed_mapping', 'exec'), namespace)
    offsets = namespace['lafan_frame_offsets']
    mapping = namespace['smplx_to_lafan_map']
    betas = namespace['betas']['smplx'].numpy().reshape(-1)[:10]

    data = read_bvh(str(bvh))
    if end >= len(data.quats):
        parser.error(f'End frame {end} exceeds BVH length {len(data.quats)}')
    ids = np.arange(start, end + 1)
    count = len(ids)
    rq, rp = quat_fk(data.quats, data.pos, data.parents)
    world = R.from_euler('x', np.pi / 2)
    world_pos = world.apply(rp[ids].reshape(-1, 3)).reshape(count, -1, 3) / 100
    rot = (world * R.from_quat(rq[ids].reshape(-1, 4), scalar_first=True)).as_quat().reshape(count, -1, 4)
    global_rot = {name: R.from_quat(rot[:, i]) for i, name in enumerate(data.bones)}
    poses = np.zeros((count, 55, 3), dtype=np.float32)
    poses[:, 0] = (global_rot['Hips'] * offsets['Hips']).as_rotvec()
    bvh_ids = [data.bones.index('Hips')]
    for i, joint in enumerate(JOINT_NAMES[1:22], start=1):
        name = mapping[joint]
        index = data.bones.index(name)
        parent = data.bones[data.parents[index]]
        poses[:, i] = ((global_rot[parent] * offsets[parent]).inv() *
                       (global_rot[name] * offsets[name])).as_rotvec()
        bvh_ids.append(index)

    torch.set_num_threads(2)
    reconstructed = []
    for begin in range(0, count, 32):
        n = min(32, count - begin)
        model = build_smplx_model(UMR / 'smpl', 'neutral', n)
        with torch.no_grad():
            output = model(
                global_orient=torch.from_numpy(poses[begin:begin+n, 0]),
                body_pose=torch.from_numpy(poses[begin:begin+n, 1:22].reshape(n, -1)),
                betas=torch.tensor(np.repeat(betas[None], n, axis=0)),
                return_verts=False,
            )
        reconstructed.append(output.joints[:, :22].numpy())
    reconstructed = np.concatenate(reconstructed)
    target = world_pos[:, bvh_ids]
    trans = (target.mean(axis=1) - reconstructed.mean(axis=1)).astype(np.float32)
    fit_error = np.linalg.norm(reconstructed + trans[:, None] - target, axis=-1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / (args.name + '.npz')
    np.savez_compressed(out, poses=poses, trans=trans, betas=betas,
                        gender=np.array('neutral'), mocap_frame_rate=np.array(30.),
                        output_up=np.array('z'), source_bvh=np.array(str(bvh)), source_frame_ids=ids)
    print(f'{out}: {count} frames, joint fit mean={fit_error.mean():.3f} m, p95={np.quantile(fit_error, .95):.3f} m', flush=True)


if __name__ == '__main__':
    main()
