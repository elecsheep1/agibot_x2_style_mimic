"""本机参考跟踪验收：固定首帧、关闭噪声和随机化，不更新网络。"""
import argparse
from contextlib import nullcontext, ExitStack
import json
from pathlib import Path
import sys
from train_aligned import PROJECT, launcher_api, load_file
from ground import GroundSettings, apply_ground, checkpoint_ground
from collision_proxy import CollisionSettings, apply_collision_proxy, checkpoint_collision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--collision',choices=('proxy','original'),default='proxy',help='手脚碰撞体；original只用于旧基线对照')
    parser.add_argument('--ground', choices=('box','plane'), default='box',
                        help='默认薄箱；plane仅复现旧平面验收')
    parser.add_argument('--num-envs', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--imagination-horizon', type=int, default=32)
    parser.add_argument('--prediction-overlay', action='store_true')
    parser.add_argument('--overlay-env', type=int, default=-1,
                        help='-1 显示全部环境；非负编号只显示对应环境')
    parser.add_argument('--render-every', type=int, default=1,
                        help='每隔多少个控制步刷新画面，不改变物理或策略周期')
    parser.add_argument('--no-trajectories', action='store_true',
                        help='只验收真实策略，跳过世界模型与轨迹诊断计算')
    parser.add_argument('--ground-audit', action='store_true', help='只读检查手脚网格、PhysX凸包与净接触力')
    parser.add_argument('--audit-contact-last', action='store_true', help='仅穿地诊断对照：关节驱动后求解接触')
    parser.add_argument('--audit-solver-iterations', type=int, help='仅穿地诊断：位置求解迭代次数')
    parser.add_argument('--audit-box-ground', action='store_true', help='仅穿地诊断：顶面z=0的运动学薄箱替代平面')
    parser.add_argument('--show-colliders',action='store_true',help='绿色原凸包、橙色新手脚代理')
    parser.add_argument('--collision-only',action='store_true',help='隐藏显示网格，只看碰撞体')
    parser.add_argument('--collider-env',type=int,default=-1,help='-1显示全部环境')
    parser.add_argument('--audit-solver-type',choices=('pgs','tgs'),help='仅穿地诊断：对照原AMP求解器')
    launcher = launcher_api()
    launcher.add_launcher_args(parser)
    args = launcher.parse_args(parser)
    if args.render_every <= 0:
        raise ValueError('画面刷新间隔必须为正数')
    if args.collision_only and not args.show_colliders:
        raise ValueError('--collision-only 需要 --show-colliders')
    if args.show_colliders and args.prediction_overlay:
        raise ValueError('检查碰撞体时请关闭蓝色预测叠加，避免与实际碰撞形状混淆')
    if args.no_trajectories and args.prediction_overlay:
        raise ValueError('关闭轨迹诊断时不能显示预测机器人，请移除 --prediction-overlay')
    import numpy as np
    import random
    import torch
    from isaaclab.utils import configclass
    from x2_style_mimic.algorithms.supermimic_tracking.config import TrackingTrainCfg
    from x2_style_mimic.algorithms.supermimic_tracking.training import evaluate
    from x2_style_mimic.tasks.manager_based.x2_supermimic_tracking.env_cfg import X2SuperMimicTrackingEnvCfg
    from x2_style_mimic.tasks.manager_based.x2_supermimic_tracking.env import X2SuperMimicTrackingEnv
    checkpoint = args.checkpoint.resolve()
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    reader = load_file('_local_eval_config_reader', PROJECT/'scripts/supermimic_tracking/train.py')
    cfg = TrackingTrainCfg()
    reader.update_config(cfg, ck['config'])
    cfg.device = args.device or cfg.device
    cfg.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.validate()
    env_cfg = X2SuperMimicTrackingEnvCfg()
    collision=CollisionSettings(args.collision)
    collision_contract=apply_collision_proxy(env_cfg,collision)
    env_cfg.scene.num_envs = cfg.num_envs
    env_cfg.seed = cfg.seed
    env_cfg.sim.device = cfg.device
    if args.audit_solver_type:
        if not args.ground_audit:raise ValueError('求解器对照需要 --ground-audit')
        if env_cfg.sim.physics is None:
            from isaaclab_physx.physics import PhysxCfg
            env_cfg.sim.physics=PhysxCfg()
        env_cfg.sim.physics.solver_type=0 if args.audit_solver_type=='pgs' else 1
    if args.audit_contact_last:
        if not args.ground_audit:
            raise ValueError('接触求解对照只允许与 --ground-audit 一起使用')
        if env_cfg.sim.physics is None:
            from isaaclab_physx.physics import PhysxCfg
            env_cfg.sim.physics = PhysxCfg()
        env_cfg.sim.physics.solve_articulation_contact_last = True
    if args.audit_solver_iterations is not None:
        if not args.ground_audit or args.audit_solver_iterations <= 0:
            raise ValueError('求解迭代对照需要 --ground-audit 和正整数')
        env_cfg.scene.robot.spawn.articulation_props.solver_position_iteration_count = args.audit_solver_iterations
    if args.audit_box_ground and not args.ground_audit:
        raise ValueError('薄箱地面对照只允许与 --ground-audit 一起使用')
    ground = GroundSettings('box' if args.audit_box_ground else args.ground)
    ground_contract = apply_ground(env_cfg, ground)
    source_ground = checkpoint_ground(checkpoint)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(checkpoint=str(checkpoint), source_ground=source_ground,
                    source_collision=checkpoint_collision(checkpoint),evaluation_collision=collision_contract,
                    collision_changed=checkpoint_collision(checkpoint)!=collision.contract(),
                    evaluation_ground=ground_contract, ground_changed=source_ground != ground_contract,
                    seed=args.seed, num_envs=args.num_envs, domain_randomization=False,
                    reset_noise=False, obs_noise=False, action_noise_std=0.0)
    (output/'evaluation_protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    print(f'[地面验收] 检查点={source_ground["kind"]}，本次={ground.kind}，'
          f'接触环境改变={protocol["ground_changed"]}',flush=True)
    env_cfg.domain_randomization = False
    env_cfg.reset_noise = False
    env_cfg.obs_noise = False
    env_cfg.actions.joint_pos.noise_std = 0.
    env_cfg.observations.policy.history_length = cfg.policy.history
    env_cfg.root_height_threshold = cfg.world_model.height_threshold
    env_cfg.root_tilt_threshold = cfg.world_model.tilt_threshold
    env_cfg.commands.motion.future_frames = cfg.policy_trainer.future_frames
    env_cfg.commands.motion.sampling_mode = 'start'
    env_cfg.urdf = str(Path.home()/'robotics_ws/agibot_model/agibot_x2_urdf/X2_URDF-v1.3.0/x2_ultra.urdf')
    @configclass
    class EmptyManagerCfg:
        pass
    for name in ('events', 'curriculum'):
        if getattr(env_cfg, name, None) is None:
            setattr(env_cfg, name, EmptyManagerCfg())
    manifest = Path(env_cfg.motion_manifest)
    longest = 0
    for entry in json.loads(manifest.read_text())['motions']:
        with np.load(manifest.parent/entry['file'], allow_pickle=False) as data:
            longest = max(longest, len(data['time_s']))
    env_cfg.episode_length_s = (longest+1)*env_cfg.sim.dt*env_cfg.decimation
    # 叠加由采集器更新姿态后统一渲染，避免环境和采集器重复刷新。
    env_cfg.sim.render_interval = (10**9 if (args.prediction_overlay or args.show_colliders) else
                                   env_cfg.decimation*args.render_every)
    with launcher.launch_simulation(env_cfg, args):
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        env = X2SuperMimicTrackingEnv(env_cfg)
        try:
            from trajectory_capture import TrajectoryCapture
            capture = (nullcontext() if args.no_trajectories else
                       TrajectoryCapture(env, cfg, ck, args.output.resolve(), args.imagination_horizon,
                                         overlay=args.prediction_overlay, overlay_env=args.overlay_env,
                                         render_every=args.render_every))
            with ExitStack() as stack:
                stack.enter_context(capture)
                if args.ground_audit:
                    from ground_audit import GroundAudit
                    stack.enter_context(GroundAudit(env, args.output.resolve()))
                if args.show_colliders:
                    from collision_display import CollisionDisplay
                    stack.enter_context(CollisionDisplay(env,args.collider_env,args.collision_only,args.render_every))
                evaluate(env, cfg, checkpoint, args.output.resolve())
        finally:
            env.close()


if __name__ == '__main__':
    main()
