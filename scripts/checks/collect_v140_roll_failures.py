"""用冻结的 Actor 采集 V140 仰卧翻身回落初态，并在 PhysX 复播。只输出训练初态。"""
import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.fallen_bank import asset_hashes, sha256

TASK = "X2-V140-Prone-MultiMotion-v0"


def side_angle(quat):
    """躯干或骨盆的水平重力投影相对于仰卧的有符号角，侧卧为 ±90°。"""
    x, y, z, w = np.moveaxis(quat, -1, 0)
    return np.degrees(np.arctan2(-(y*z + w*x), x*z - w*y))


def failure_frames(root, chest, valid):
    """仅在确实翻向侧面又滚回仰卧后回溯取样。每个回合至多一个，避开翻过身的轨迹。"""
    pelvis = side_angle(root[..., 3:7])
    torso = side_angle(chest)
    samples = []
    for col in range(pelvis.shape[1]):
        back = np.abs(torso[:, col])
        hip = np.abs(pelvis[:, col])
        # 只检查首次过侧卧之前的低位段，不能把后来跌倒误判为翻身失败。
        stop = np.flatnonzero((root[:, col, 2] >= .30) | (hip >= 90) | (back >= 110))
        end = int(stop[0]) if len(stop) else len(back)
        peak = 0
        for t in range(1, end):
            if back[t] > back[peak]:
                peak = t
            if back[t] > 28:
                continue
            if back[peak] >= 50 and hip[peak] >= 12:
                # 胸部回落时骨盆可能已经躺平。回溯到骨盆刚反向、躯干仍在侧翻的时刻。
                direction = np.sign(torso[peak, col])
                signed_hip = direction * pelvis[:, col]
                start = max(0, peak - 25)
                turn = start + np.argmax(signed_hip[start:t])
                candidates = np.arange(max(turn + 1, 2), t)
                candidates = candidates[
                    valid[candidates, col]
                    & (signed_hip[candidates] <= signed_hip[turn] - 1)
                    & (signed_hip[candidates] < signed_hip[candidates - 2])
                    & (signed_hip[candidates] >= 12)
                    & (direction * torso[candidates, col] > 42)
                    & (back[candidates] > hip[candidates])
                ]
                if len(candidates):
                    k = int(candidates[0])
                    samples.append((k, col, np.sign(torso[k, col]), back[peak], back[k], hip[k]))
                    break
            peak = t
    return samples


@torch.inference_mode()
def capture(env, actor, obs, steps, output):
    robot = env.unwrapped.scene["robot"]
    d = robot.data
    torso = robot.body_names.index("torso_link")
    frames = []
    for k in range(steps):
        # 前一半使用均值动作，后一半保留训练时策略的探索噪声。
        action = actor(obs)
        start = len(action) // 2
        action[start:] = actor(obs, stochastic_output=True)[start:]
        obs, _, done, _ = env.step(action)
        if done.any():
            raise RuntimeError("采集段出现自动重置，请缩短采集窗口")
        pose = d.root_link_pose_w.torch.clone()
        pose[:, :3] -= env.unwrapped.scene.env_origins
        frames.append(torch.cat((
            pose, d.root_link_vel_w.torch, d.joint_pos.torch, d.joint_vel.torch,
            d.body_link_pose_w.torch[:, torso, 3:7],
        ), dim=-1))
        if k % 100 == 0:
            print("Roll RSI step", k, flush=True)

    z = torch.stack(frames)
    n = len(robot.joint_names)
    pose, vel, q, dq, _ = z.split([7, 6, n, n, 4], dim=-1)
    limits = d.joint_pos_limits.torch
    valid = (
        torch.isfinite(z).all(-1)
        & (pose[..., 2] > .05)
        & (vel[..., :3].norm(dim=-1) < 3)
        & (vel[..., 3:].norm(dim=-1) < 12)
        & (q >= limits[..., 0] - .003).all(-1)
        & (q <= limits[..., 1] + .003).all(-1)
        & (dq.abs() <= d.joint_vel_limits.torch + 1e-4).all(-1)
    )
    if output:
        np.savez(output, data=z.cpu().numpy(), valid=valid.cpu().numpy(),
                 motion=env.unwrapped._getup_reference_motion_ids.cpu().numpy(),
                 frame=env.unwrapped._getup_reference_frame_ids.cpu().numpy(),
                 names=robot.joint_names)
    return select_states(z, valid, env.unwrapped._getup_reference_motion_ids,
                         env.unwrapped._getup_reference_frame_ids)


def select_states(z, valid, motion_ids, frame_ids):
    n = (z.shape[2] - 17) // 2
    pose, vel, q, dq, chest = z.split([7, 6, n, n, 4], dim=-1)
    rows = failure_frames(pose.cpu().numpy(), chest.cpu().numpy(), valid.cpu().numpy())
    if not rows:
        raise RuntimeError("没有符合条件的翻身失败状态")
    step, col, side, peak, angle, hip = zip(*rows)
    states = {
        name: value[list(step), list(col)].clone()
        for name, value in zip(("root_pose", "root_velocity", "joint_pos", "joint_vel"), (pose, vel, q, dq))
    }
    states["root_pose"][:, :2] = 0
    labels = dict(
        source_env=col, source_step=np.array(step)+1, side=np.array(side, dtype=np.int8),
        chest_peak_deg=peak, chest_deg=angle, pelvis_deg=hip,
        source_motion=motion_ids[list(col)].cpu().numpy(),
        source_frame=frame_ids[list(col)].cpu().numpy(),
    )
    return states, labels


@torch.inference_mode()
def replay(u, states):
    """以出生姿态为初始 PD 目标复播 1 秒，检测写回速度、穿透、力峰和数值稳定性。"""
    from checks.build_fallen_state_bank import Contacts
    from checks.revalidate_x2_v140_proxy_banks import ActiveGeometry
    from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.getup import _write_reference_state

    robot = u.scene["robot"]
    d = robot.data
    geo = ActiveGeometry(u.sim.stage, list(robot.body_names), u.device)
    contacts = Contacts(geo, u.num_envs, u.physics_dt, u.device, 1048576)
    n = len(states["root_pose"])
    ids = torch.arange(u.num_envs, device=u.device)
    pose, velocity, q, dq = (
        states[key][ids % n].clone()
        for key in ("root_pose", "root_velocity", "joint_pos", "joint_vel")
    )
    pose[:, :3] += u.scene.env_origins
    u.scene.reset()
    robot.permanent_wrench_composer.reset()
    _write_reference_state(u, ids, robot, pose, velocity, q, dq)
    u.sim.forward()
    u.scene.update(u.physics_dt)
    # 接触状态直接写回时没有原轨迹的求解器缓存。仅补足 3 mm 离地间隙。
    lift = (.003 - geo.minimum_z(robot) + u.scene.env_origins[:, 2]).clamp_min(0)
    pose[:, 2] += lift
    states["root_pose"][:, 2] += lift[:n]
    _write_reference_state(u, ids, robot, pose, velocity, q, dq)
    u.sim.forward()
    u.scene.update(u.physics_dt)
    torch.testing.assert_close(d.root_link_vel_w.torch, velocity, atol=2e-4, rtol=1e-4)
    torch.testing.assert_close(d.joint_vel.torch, dq, atol=2e-4, rtol=1e-4)
    limits = d.joint_pos_limits.torch
    peaks = torch.zeros((u.num_envs, 6), device=u.device)
    for _ in range(round(1. / u.physics_dt)):
        u.scene.write_data_to_sim()
        u.sim.step(render=False)
        u.scene.update(u.physics_dt)
        force, _, ground, own = contacts.metrics()
        vel = d.root_link_vel_w.torch
        pos = d.joint_pos.torch
        violation = (pos - pos.clamp(limits[..., 0], limits[..., 1])).abs().amax(-1)
        floor_depth = u.scene.env_origins[:, 2] - geo.minimum_z(robot)
        now = torch.stack((vel[:, :3].norm(dim=-1), vel[:, 3:].norm(dim=-1),
                           force, torch.maximum(-ground, floor_depth), -own, violation), dim=-1)
        peaks = torch.maximum(peaks, now)
    thresholds = peaks.new_tensor([3., 12., 6000., .015, .015, .003])
    ok = (torch.isfinite(peaks).all(-1) & (peaks <= thresholds).all(-1)
          & (peaks[:, 2] > 1.) & (lift < .015) & (states["root_pose"][ids % n, 2] < .30))
    print("Roll RSI replay", n, "rejected by limit", (peaks[:n] > thresholds).sum(0).tolist(), flush=True)
    return ok[:n].cpu().numpy(), peaks[:n].cpu().numpy(), lift[:n].cpu().numpy()


def main():
    import isaaclab_tasks
    from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    import x2_style_mimic.tasks
    from importlib.metadata import version
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    from rsl_rl.utils import resolve_callable
    from common.replay_cfg import select_actor

    parser = argparse.ArgumentParser(description=__doc__)
    add_launcher_args(parser)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trace", type=Path, help="可选的原始轨迹记录，用于排查筛选条件")
    parser.add_argument("--count", type=int, default=1024)
    parser.add_argument("--seed-value", type=int, default=42)
    args, rest = setup_preset_cli(parser)
    sys.argv = [sys.argv[0], *rest]
    if args.output.exists() or args.output.suffix != ".npz" or args.count < 2:
        parser.error("需要不存在的 .npz 路径和至少两个环境")
    if args.trace:
        if args.trace.exists() or args.trace.suffix != ".npz" or args.trace.resolve() == args.output.resolve():
            parser.error("轨迹文件需使用独立且不存在的 .npz 路径")
        args.trace.parent.mkdir(parents=True, exist_ok=True)
    cfg, agent = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    cfg.scene.num_envs = args.count
    cfg.seed = args.seed_value
    cfg.sim.device = args.device or "cuda:0"
    cfg.log_dir = str(args.output.parent.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cfg.assist_curriculum_enabled = False
    cfg.assist_initial_stage = len(cfg.assist_force_levels) - 1
    cfg.assist_zero_probability = 1.
    params = cfg.events.reset_from_reference.params
    params["birth_probabilities"] = (.5, 0., .5, 0., 0.)
    params["transition_frame_ranges"] = ((0, 42),) * len(params["transition_frame_ranges"])
    model = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    with launch_simulation(cfg, args):
        raw = gym.make(TASK, cfg=cfg)
        try:
            env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
            u = env.unwrapped
            robot = u.scene["robot"]
            # 仅改变本脚本独立进程内的数据集抽样分布，不写出生清单。
            dataset = u._getup_motion_dataset_cache[1]
            ids = [i for i, path in enumerate(dataset.paths) if "supine_roll" in path.name]
            if len(ids) != 2:
                raise ValueError("仰卧参考及其镜像不完整")
            dataset.weights.zero_()
            dataset.weights[ids] = .5
            obs, _ = env.reset()
            agent = handle_deprecated_rsl_rl_cfg(agent, version("rsl-rl-lib"))
            select_actor(agent, model["actor_state_dict"], model.get("actor_architecture"))
            opt = agent.to_dict()["actor"]
            actor_class = resolve_callable(opt.pop("class_name"))
            actor = actor_class(obs, agent.obs_groups, "actor", env.num_actions, **opt)
            actor.load_state_dict(model["actor_state_dict"], strict=True)
            actor.to(u.device).eval()
            print("Roll RSI start", args.checkpoint, ids, flush=True)
            states, labels = capture(env, actor, obs, round(7.8 / u.step_dt), args.trace)
            print("Roll RSI candidates", len(labels["side"]), flush=True)
            ok, peaks, labels["lift_m"] = replay(u, states)
            if set(labels["side"][ok]) != {-1, 1}:
                raise RuntimeError("缺少一个翻身方向，扩大采样后重新检查")
            metadata = dict(
                schema="x2_roll_failure_v1", root_frame="link_origin", quat_order="xyzw",
                position_frame="environment_local", velocity_frame="world_axes", step_dt=u.step_dt,
                replay_seconds=1., replay_scene="training_physx",
                asset_hashes=asset_hashes(Path(robot.cfg.spawn.usd_path).resolve().parent),
                checkpoint=args.checkpoint.name, checkpoint_sha256=sha256(args.checkpoint),
                seed=args.seed_value, environments=u.num_envs, candidates=len(ok), accepted=int(ok.sum()),
                source_files=[dataset.paths[i].name for i in ids],
            )
            data = {name: v.cpu().numpy()[ok] for name, v in states.items()}
            data.update({name: np.asarray(v)[ok] for name, v in labels.items()})
            with args.output.open("xb") as stream:
                np.savez_compressed(stream, **data, joint_names=robot.joint_names,
                                    replay_peaks=peaks[ok], metadata_json=json.dumps(metadata))
            print("Roll RSI saved", args.output, metadata["accepted"], flush=True)
        finally:
            raw.close()


if __name__ == "__main__":
    main()
