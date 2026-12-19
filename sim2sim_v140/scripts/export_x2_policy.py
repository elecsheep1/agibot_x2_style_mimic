"""在 IsaacLab 环境中导出 X2 Actor、真实控制参数和接口对照样本。

只运行独立的零辅助、名义参数环境，不改变训练文件，也不执行优化器更新。
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'scripts'))
ROOT = Path(__file__).resolve().parents[1]
RUN = PROJECT / 'logs/rsl_rl/x2_prone_multimotion/2026-12-12_14-47-30_v140_onboardpd_nogoal_task8_12_10_arm003_friction03_scratch20k'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=RUN / 'model_2400.pt')
    parser.add_argument('--output', type=Path, default=ROOT / 'policies/model_2400')
    parser.add_argument('--seed', type=int, default=42)
    add_launcher_args(parser)
    args, rest = setup_preset_cli(parser); sys.argv = [sys.argv[0]] + rest
    if not args.checkpoint.is_file():
        parser.error('找不到检查点')
    if (args.output / 'deployment.json').exists():
        parser.error('部署包已经存在，请使用新的 --output，避免覆盖冻结版本')
    import x2_style_mimic.tasks
    cfg, agent = resolve_task_config('X2-V140-Prone-MultiMotion-v0', 'rsl_rl_cfg_entry_point')
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    from importlib.metadata import version
    agent = handle_deprecated_rsl_rl_cfg(agent, version('rsl-rl-lib'))
    # 两种观测维度相同，按训练时保存的函数选择语义。
    import yaml
    from isaaclab.envs import mdp
    env_file = args.checkpoint.resolve().parent / "params/env.yaml"
    if not env_file.is_file():
        parser.error("缺少训练目录的 params/env.yaml，无法判断 last_action 语义")
    saved = yaml.load(env_file.read_text(), Loader=yaml.BaseLoader)
    from common.replay_cfg import (
        restore_training_gains, select_actor,
    )
    restore_training_gains(cfg, saved)
    func = saved["observations"]["policy"]["last_action"]["func"].split(":")[-1]
    feedback = cfg.observations.policy.last_action
    if func == "last_action":
        feedback.func = mdp.last_action
        feedback.params = {}
        mode = "raw"
    elif func == "last_sent_action" and feedback.func.__name__ == func:
        mode = "sent_residual"
    else:
        parser.error(f"不支持的 last_action 观测 {func}")
    cfg.scene.num_envs = 1; cfg.seed = args.seed
    cfg.events.randomize_material = None
    cfg.events.randomize_mass = None
    cfg.events.randomize_gains = None
    if hasattr(cfg.events, "randomize_dynamics"):
        cfg.events.randomize_dynamics = None
    cfg.observations.policy.enable_corruption = False
    cfg.actions.joint_pos.communication_delay_min_steps = 0
    cfg.actions.joint_pos.communication_delay_max_steps = 0
    cfg.push_curriculum_cfg = {**cfg.push_curriculum_cfg, "enabled": False}
    cfg.assist_initial_stage = len(cfg.assist_force_levels) - 1
    cfg.assist_zero_probability = 1.; cfg.assist_curriculum_enabled = False
    cfg.events.reset_from_reference.params.update(birth_probabilities=(1., 0., 0., 0., 0.),
        perturb_state_bank=None, recovery_state_bank=None, use_reference_velocity=False)
    if args.device is not None:
        cfg.sim.device = args.device; agent.device = args.device
    with launch_simulation(cfg, args):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.x2_getup_env import X2MultiMotionGetUpEnv
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
        from pxr import Usd, UsdPhysics
        import gymnasium as gym
        env = gym.make("X2-V140-Prone-MultiMotion-v0", cfg=cfg).unwrapped
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        try:
            # 仅导出 Actor，旧策略无需加载已变化的 Critic 和判别器。
            checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
            actor_state = checkpoint["actor_state_dict"]
            width = select_actor(agent, actor_state, checkpoint.get("actor_architecture"))
            runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=agent.device)
            runner.alg.actor.load_state_dict(actor_state, strict=True)
            policy = runner.get_inference_policy(device=env.device)
            obs = wrapped.get_observations()
            robot = env.scene['robot']; term = env.action_manager.get_term('joint_pos')
            names = list(robot.joint_names); policy_ids = list(term._joint_ids)
            policy_names = [names[i] for i in policy_ids]
            def array(name):
                return getattr(robot.data, name).torch[0].detach().cpu().numpy()
            expected_terms = ['base_ang_vel', 'projected_gravity', 'joint_pos_rel', 'joint_vel_rel', 'last_action']
            if env.observation_manager.active_terms['policy'] != expected_terms or obs['policy'].shape != (1, 465):
                raise RuntimeError('Actor 观测布局发生变化，禁止按旧布局导出')
            for name, tcfg in zip(expected_terms, env.observation_manager._group_obs_term_cfgs['policy']):
                if tcfg.scale is not None or tcfg.clip is not None or tcfg.history_length != 5:
                    raise RuntimeError(f'{name} 的 scale/clip/history 与部署实现不一致')
            args.output.mkdir(parents=True, exist_ok=True)
            # 使用 RSL-RL 自己的导出器，保留真实 normalizer，而不是仅导出 MLP 权重。
            runner.export_policy_to_onnx(path=str(args.output), filename='policy.onnx')
            runner.export_policy_to_jit(path=str(args.output), filename='policy.pt')
            limits = array('joint_pos_limits'); velocity_limits = array('joint_vel_limits')
            default_pos, default_vel = array('default_joint_pos'), array('default_joint_vel')
            meta = dict(schema='x2_sim2sim_v1', last_action_mode=mode, checkpoint=str(args.checkpoint.resolve()),
                checkpoint_sha256=digest(args.checkpoint), normalization_inside_model=True,
                observation_dim=width,
                velocity_command_terms=["vx", "vy", "yaw_rate"] if width == 468 else [],
                velocity_command_offset=465 if width == 468 else None, history_length=5, history_order='term_major_oldest_first',
                observation_terms=expected_terms, joint_names=names, policy_joint_names=policy_names,
                default_joint_pos=default_pos.tolist(), default_joint_vel=default_vel.tolist(),
                policy_default_pos=default_pos[policy_ids].tolist(), policy_default_vel=default_vel[policy_ids].tolist(),
                position_limits=limits.tolist(), policy_position_limits=limits[policy_ids].tolist(),
                velocity_limits=velocity_limits.tolist(), policy_velocity_limits=velocity_limits[policy_ids].tolist(),
                kp=array('joint_stiffness').tolist(), kd=array('joint_damping').tolist(),
                armature=array('joint_armature').tolist(), joint_friction=array('joint_friction_coeff').tolist(),
                effort_limits=array('joint_effort_limits').tolist(), action_scale=float(term.cfg.scale),
                target_velocity_fraction=float(term.cfg.target_velocity_fraction), clip_actions=agent.clip_actions,
                control_dt=float(env.step_dt), isaac_physics_dt=float(cfg.sim.dt),
                communication_delay_steps=0, stand_root_pose=[0., 0., .68, 0., 0., 0., 1.], manifest_file=str(cfg.events.reset_from_reference.params['manifest_file']),
                source_xml=str(PROJECT / 'source/x2_style_mimic/x2_style_mimic/assets/robots/x2_ultra_v140/mujoco/x2_v140_proxy.xml'),
                body_names=list(robot.body_names), bodies={}, collision_excludes=[],
                success={k: v for k, v in cfg.terminations.progress.params.items() if isinstance(v, (int, float)) or v is None},
                residual_differences=['PhysX implicit PD versus MuJoCo explicit PD',
                    'Contact solver and collision approximation differ',
                    'MuJoCo does not reproduce PhysX joint velocity constraints by clipping qvel'])
            # 从实际 USD stage 读取惯量与明确的碰撞排除关系，不使用另一台机器的参数。
            stage = env.sim.stage
            body_prims = {prim.GetName(): prim for prim in Usd.PrimRange(
                stage.GetPrimAtPath('/World/envs/env_0/Robot'), Usd.TraverseInstanceProxies())
                if prim.HasAPI(UsdPhysics.RigidBodyAPI)}
            for i, name in enumerate(robot.body_names):
                prim = body_prims[name]; mass = UsdPhysics.MassAPI(prim)
                com = mass.GetCenterOfMassAttr().Get(); inertia = mass.GetDiagonalInertiaAttr().Get()
                axes = mass.GetPrincipalAxesAttr().Get()
                if com is None or inertia is None or axes is None:
                    raise RuntimeError(f'{name} 缺少显式惯量，不能静默猜测')
                meta['bodies'][name] = dict(mass=float(array('body_mass')[i]), com=list(com),
                    diagonal_inertia=list(inertia), principal_quat_wxyz=[axes.GetReal(), *axes.GetImaginary()])
                for rel in prim.GetRelationships():
                    if 'filteredPairs' in rel.GetName():
                        for target in rel.GetTargets():
                            other = stage.GetPrimAtPath(target)
                            while other.IsValid() and not other.HasAPI(UsdPhysics.RigidBodyAPI):
                                other = other.GetParent()
                            if other.IsValid() and other.GetName() in body_prims:
                                pair = sorted([name, other.GetName()])
                                if pair[0] != pair[1] and pair not in meta['collision_excludes']:
                                    meta['collision_excludes'].append(pair)
            # 采集真实 Isaac 状态和连续历史。每个序列 reset 后重新积累，不拼接参考历史。
            samples = {key: [] for key in ('sequence', 'root_pose', 'root_velocity', 'joint_pos',
                'joint_vel', 'last_action', 'observation', 'action', 'target_before', 'target_after', 'body_pose')}
            params = env.event_manager.get_term_cfg('reset_from_reference').params
            for sequence, frame in enumerate((0, 10, 25, 50)):
                params.update(birth_probabilities=(0., 0., 1., 0., 0.),
                    transition_frame_ranges=tuple((frame, frame) for _ in range(8)))
                # Runner 会在 inference_mode 中创建历史缓存；之后的 reset 也使用同一模式。
                with torch.inference_mode():
                    wrapped.reset(); obs = wrapped.get_observations()
                for _ in range(16):
                    with torch.inference_mode():
                        pose = array('root_link_pose_w').copy(); pose[:3] -= env.scene.env_origins[0].cpu().numpy()
                        before = dict(sequence=sequence, root_pose=pose, root_velocity=array('root_link_vel_w'),
                            joint_pos=array('joint_pos'), joint_vel=array('joint_vel'),
                            last_action=(term.sent_action if mode == 'sent_residual' else
                                         env.action_manager.action)[0].cpu().numpy().copy(),
                            observation=torch.cat([obs[key][0] for key in agent.obs_groups['actor']]).cpu().numpy().copy(),
                            target_before=term._previous_target[0].cpu().numpy().copy(),
                            body_pose=array('body_link_pose_w').copy())
                        before['body_pose'][:, :3] -= env.scene.env_origins[0].cpu().numpy()
                        action = policy(obs)
                        _, _, dones, _ = wrapped.step(action)
                        if bool(dones.any()):
                            raise RuntimeError('接口采集提前终止，应先检查出生状态与模型')
                        before.update(action=action[0].cpu().numpy().copy(),
                                      target_after=term._processed_actions[0].cpu().numpy().copy())
                        for key in samples:
                            samples[key].append(before[key])
                    obs = wrapped.get_observations()
            # 额外保存随机输入推理对照，检查 ONNX 是否与真实 RSL Actor 一致。
            gen = torch.Generator().manual_seed(123)
            random_obs = torch.randn((128, width), generator=gen).to(env.device)
            from tensordict import TensorDict
            with torch.inference_mode():
                inputs = {"policy": random_obs[:, :465]}
                if width == 468:
                    inputs["velocity_command"] = random_obs[:, 465:]
                random_actions = policy(TensorDict(inputs, batch_size=[128]))
            np.savez_compressed(args.output / 'alignment_samples.npz',
                **{k: np.asarray(v) for k, v in samples.items()},
                random_observations=random_obs.cpu().numpy(), random_actions=random_actions.cpu().numpy())
            meta['policy_files'] = {p.name: digest(p) for p in args.output.glob('policy*') if p.is_file()}
            from export_x2_collisions import export_collisions
            export_collisions(Path(cfg.scene.robot.spawn.usd_path), args.output / 'collision_shapes.json')
            (args.output / 'deployment.json').write_text(json.dumps(meta, indent=2))
            print(f'[EXPORT] 部署包：{args.output}', flush=True)
            print(f'[EXPORT] 输入{width}，输出29，接口样本{len(samples["sequence"])}条', flush=True)
        finally:
            wrapped.close()


if __name__ == '__main__':
    main()
