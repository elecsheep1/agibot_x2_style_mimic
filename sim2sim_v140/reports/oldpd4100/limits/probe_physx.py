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

PROJECT = Path('/home/panda/robotics_ws/x2_style_mimic/x2_style_mimic')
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
    cfg.scene.num_envs = 128; cfg.seed = args.seed
    cfg.events.randomize_material = None
    cfg.events.randomize_mass = None
    cfg.events.randomize_gains = None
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
            runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=agent.device)
            runner.load(str(args.checkpoint.resolve()), load_cfg=dict(actor=True, critic=True,
                optimizer=False, iteration=False, rnd=False, amp=False, assist_curriculum=False))
            policy = runner.get_inference_policy(device=env.device)
            obs = wrapped.get_observations()
            robot = env.scene['robot']; term = env.action_manager.get_term('joint_pos')
            names = list(robot.joint_names); policy_ids = list(term._joint_ids)
            policy_names = [names[i] for i in policy_ids]
            def array(name):
                return getattr(robot.data, name).torch[0].detach().cpu().numpy()
            with torch.inference_mode():
                ids=env._getup_reference_motion_ids.clone()
                q=[]
                orig=env.scene.update
                def capture(*a,**kw):
                    result=orig(*a,**kw)
                    q.append(robot.data.joint_pos.torch.clone())
                    return result
                env.scene.update=capture
                for i in range(250):
                    obs,_,done,_=wrapped.step(policy(obs))
                    if done.any(): raise RuntimeError('reset')
                print("samples",len(q),cfg.sim.dt,flush=True)
                np.savez_compressed('/tmp/physx4100.npz',ids=ids.cpu().numpy(),names=names,q=torch.stack(q).cpu().numpy(),limits=array('joint_pos_limits'),soft=array('soft_joint_pos_limits'))
        finally:
            env.close()
if __name__ == "__main__":
    main()
