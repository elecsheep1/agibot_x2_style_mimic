"""开源每卡配置的单 GPU X2 训练入口；沿用正式 ManagerBased 与训练循环。"""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import random
import sys
from zoneinfo import ZoneInfo
from aligned_settings import (EnvironmentSettings,ExecutionSettings,BudgetEnvironment,
                              StageBudgetReached,read_profile,strict_options)
import importlib.util
from types import SimpleNamespace
from ground import GroundSettings, apply_ground, validate_resume_ground
from collision_proxy import CollisionSettings, apply_collision_proxy, validate_resume_collision
PROJECT = Path(__file__).resolve().parents[2]

def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def launcher_api():
    """使用已通过本机最小验证的启动顺序。"""
    from contextlib import contextmanager
    import numpy as np
    import torch
    from isaaclab.app import AppLauncher
    holder = {}

    def parse_args(parser):
        args = parser.parse_args()
        sys.argv = [sys.argv[0]]
        if 'pxr' in sys.modules:
            raise RuntimeError('Kit 启动前意外加载 pxr，停止以避免混入另一套 USD 库')
        holder['app'] = AppLauncher(args)
        return args

    @contextmanager
    def launch_simulation(env_cfg, args):
        launcher = holder['app']
        env_cfg.sim.device = getattr(launcher, 'device', env_cfg.sim.device)
        try:
            yield
        except BaseException:
            import traceback
            traceback.print_exc()
            raise
        finally:
            launcher.app.close()

    return SimpleNamespace(
        add_launcher_args=AppLauncher.add_app_launcher_args,
        parse_args=parse_args,
        launch_simulation=launch_simulation,
        name='本机预览版：数值库 → Kit → 环境与算法',
    )


HERE=Path(__file__).resolve().parent


def parse_settings(path):
    from x2_style_mimic.algorithms.supermimic_tracking.config import TrackingTrainCfg
    values=read_profile(path)
    collision=strict_options(CollisionSettings,values.pop('collision',{}))
    collision.validate()
    ground=strict_options(GroundSettings,values.pop('ground',{}))
    ground.validate()
    environment=strict_options(EnvironmentSettings,values.pop('environment',{}))
    execution=strict_options(ExecutionSettings,values.pop('execution',{}))
    reader=load_file('_aligned_config_reader',PROJECT/'scripts/supermimic_tracking/train.py')
    cfg=TrackingTrainCfg();reader.update_config(cfg,values)
    cfg.policy_trainer.obs_noise=cfg.obs_noise
    cfg.validate();environment.validate();execution.validate(cfg.iterations)
    return cfg,environment,execution,ground,collision


def alignment_record(cfg,environment,execution,ground,collision):
    return dict(target='SuperMimic-Reproduced e8 每卡配置，单 GPU 运行',
        training=asdict(cfg),environment=asdict(environment),execution=asdict(execution),
        ground=ground.contract(),collision=collision.contract(),
        differences=[
            '机器人为 X2，仿真为 IsaacLab 3 PhysX，保留 ManagerBased。',
            '当前数据为 X2 起身参考库，不是 BONES-SEED 全量。',
            '单 GPU 学习率不做原四卡运行的 sqrt(4) 放大；不宣称等同四卡总训练量。',
            '保留 X2 的有界 Actor 输出、实际执行目标裁剪及正确的执行动作记录。',
            '保留现有真实下一状态监督失败头的实现；开源项目在预测下一状态上监督。',
            '失败头参与训练；从头运行不加载诊断模型，续训仅接受此入口检查点；无额外离线预训练阶段。',
            '真实目标的关节／观测维度按 X2 适配，保持未来10帧、历史10帧与想象32步。',
            '阶段预算只截断执行，不改变完整余弦学习率调度。'],
        validation='配置和入口准备；训练效果与硬件容量需要后续运行验证')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=HERE/'configs/reproduced_aligned.toml')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--run-name')
    parser.add_argument('--collision',choices=('proxy','original'),help='默认使用修复后的手脚碰撞代理')
    parser.add_argument('--allow-collision-change',action='store_true',help='显式允许适配新的碰撞几何')
    parser.add_argument('--ground',choices=('box','plane'),help='本机默认薄箱；plane仅用于复现旧基线')
    parser.add_argument('--allow-ground-change',action='store_true',help='显式允许从旧平面检查点适配到薄箱地面')
    parser.add_argument('--stop-after-iterations',type=int)
    parser.add_argument('--urdf',type=Path,default=Path.home()/'robotics_ws/agibot_model/agibot_x2_urdf/X2_URDF-v1.3.0/x2_ultra.urdf')
    parser.add_argument('--motion-manifest',type=Path)
    parser.add_argument('--print-config',action='store_true')
    if '--print-config' in sys.argv:
        parser.add_argument('--device');parser.add_argument('--viz')
        launcher=None
    else:
        launcher=launcher_api()
        launcher.add_launcher_args(parser)
    args=parser.parse_args() if launcher is None else launcher.parse_args(parser)
    cfg,environment,execution,ground,collision=parse_settings(args.config)
    if args.collision: collision=CollisionSettings(args.collision)
    collision_transition=None
    if args.resume:
        collision_transition=validate_resume_collision(args.resume,collision,args.allow_collision_change)
    if args.ground: ground=GroundSettings(args.ground)
    ground_transition = None
    if args.resume:
        ground_transition=validate_resume_ground(args.resume,ground,args.allow_ground_change)
    if args.run_name:cfg.run_name=args.run_name
    if args.device:cfg.device=args.device
    if args.stop_after_iterations is not None:execution.stop_after_iterations=args.stop_after_iterations
    execution.validate(cfg.iterations)
    if args.resume:cfg.resume=str(args.resume.expanduser().resolve())
    metadata=alignment_record(cfg,environment,execution,ground,collision)
    if args.print_config:
        print(json.dumps(metadata,ensure_ascii=False,indent=2));return
    if args.resume:
        previous_path=args.resume.resolve().parent/'alignment.json'
        if not previous_path.is_file():
            raise ValueError('续训只接收此入口的检查点，缺少 alignment.json')
        previous=json.loads(previous_path.read_text())
        if previous['environment']!=asdict(environment):
            raise ValueError('续训的回合时长或参考采样配置发生变化')
    from x2_style_mimic.tasks.manager_based.x2_supermimic_tracking.env_cfg import X2SuperMimicTrackingEnvCfg
    env_cfg=X2SuperMimicTrackingEnvCfg()
    apply_ground(env_cfg,ground)
    collision_contract=apply_collision_proxy(env_cfg,collision)
    print(f'[地面] {ground.contract()}',flush=True)
    # 本机 Manager 延迟解析要求无条目配置也提供 __dict__。
    from isaaclab.utils import configclass
    @configclass
    class EmptyManagerCfg:
        pass
    for name in ('events', 'curriculum'):
        if getattr(env_cfg, name, None) is None:
            setattr(env_cfg, name, EmptyManagerCfg())
    env_cfg.scene.num_envs,env_cfg.seed,env_cfg.sim.device=cfg.num_envs,cfg.seed,cfg.device
    env_cfg.domain_randomization=cfg.domain_randomization
    env_cfg.reset_noise=cfg.reset_noise;env_cfg.obs_noise=cfg.obs_noise
    env_cfg.actions.joint_pos.noise_std=cfg.action_noise_std
    env_cfg.observations.policy.history_length=cfg.policy.history
    env_cfg.root_height_threshold=cfg.world_model.height_threshold
    env_cfg.root_tilt_threshold=cfg.world_model.tilt_threshold
    env_cfg.commands.motion.future_frames=cfg.policy_trainer.future_frames
    env_cfg.episode_length_s=environment.episode_length_s
    for name,value in asdict(environment).items():
        if name!='episode_length_s':setattr(env_cfg.commands.motion,name,value)
    env_cfg.urdf=str(args.urdf.expanduser().resolve())
    if not Path(env_cfg.urdf).is_file():raise FileNotFoundError(env_cfg.urdf)
    if args.motion_manifest:env_cfg.motion_manifest=str(args.motion_manifest.resolve())
    output=PROJECT/'logs/supermimic_tracking'/f'{datetime.now(ZoneInfo("Asia/Shanghai")):%Y-%m-%d_%H-%M-%S}_{cfg.run_name}'
    sys.argv=[sys.argv[0]]
    print(f'[启动接口] {launcher.name}',flush=True)
    with launcher.launch_simulation(env_cfg,args):
        import numpy as np
        import torch
        from x2_style_mimic.tasks.manager_based.x2_supermimic_tracking.env import X2SuperMimicTrackingEnv
        from x2_style_mimic.algorithms.supermimic_tracking.training import TrackingTraining
        random.seed(cfg.seed);np.random.seed(cfg.seed);torch.manual_seed(cfg.seed)
        env=X2SuperMimicTrackingEnv(env_cfg);training=None
        try:
            proxy=BudgetEnvironment(env,execution.stop_after_iterations)
            training=TrackingTraining(proxy,cfg,output)
            proxy.completed=training.iteration
            starting_updates=training.num_updates
            if proxy.completed>=execution.stop_after_iterations:
                raise ValueError('阶段预算不高于已恢复的环境步数，请提高 stop_after_iterations')
            if not all(p.requires_grad for p in training.world.term_head.parameters()):
                raise RuntimeError('对齐配置不应冻结失败头')
            metadata=alignment_record(cfg,environment,execution,ground,collision)
            metadata['motion_manifest']=str(Path(env_cfg.motion_manifest).resolve())
            metadata['motion_count']=len(training.lib.paths)
            metadata['ground_transition']=ground_transition
            metadata['collision']=collision_contract
            metadata['collision_transition']=collision_transition
            metadata['validation']='已创建环境；此记录不代表训练成功'
            (output/'alignment.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
            print(f'[输出目录] {output}',flush=True)
            print(f'[对齐训练] 配置={execution.profile_kind}，环境={cfg.num_envs}，策略批量={cfg.policy_trainer.batch_size}，'
                  f'阶段停止={execution.stop_after_iterations} 环境步，完整调度={cfg.iterations}',flush=True)
            try:
                training.run()
            except StageBudgetReached:
                training.save('stage_complete.pt')
                training.save()
                if training.num_updates<=starting_updates:
                    raise RuntimeError('阶段内没有完成联合更新，不能视为训练检查通过')
                print(f'[阶段完成] 环境步={training.iteration}，联合更新={training.num_updates}',flush=True)
            (output/'stage_result.json').write_text(json.dumps(dict(iteration=training.iteration,
                joint_updates=training.num_updates,profile_kind=execution.profile_kind,
                status='阶段预算完成，效果需要独立验收'),ensure_ascii=False,indent=2))
        finally:
            if training is not None:training.writer.close()
            env.close()


if __name__ == '__main__':
    main()
