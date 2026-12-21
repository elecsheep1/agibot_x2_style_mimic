"""Read-only support transfer and per-mode AMP audit, all eight births."""
import argparse
import inspect
import json
import math
from pathlib import Path
import sys

import torch


def main():
    torch.set_num_threads(1)
    from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--swap-stochastic', action='store_true',
                        help='Swap mean/stochastic groups while keeping startup seed and env assignment.')
    add_launcher_args(parser)
    args, rest = setup_preset_cli(parser)
    if args.checkpoint is None or args.report is None:
        parser.error('--checkpoint and --report are required')
    sys.argv = [sys.argv[0]] + rest
    import x2_style_mimic.tasks
    from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.motion_dataset import MotionDataset
    from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.getup import reset_from_motion_dataset
    cfg, agent = resolve_task_config('X2-V140-Prone-MultiMotion-v0', 'rsl_rl_cfg_entry_point')
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    from importlib.metadata import version
    agent = handle_deprecated_rsl_rl_cfg(agent, version('rsl-rl-lib'))
    cfg.scene.num_envs = 16
    cfg.seed = 42
    if args.device:
        cfg.sim.device = args.device
        agent.device = args.device
    cfg.push_curriculum_cfg = {**cfg.push_curriculum_cfg, 'enabled': False}
    cfg.assist_curriculum_enabled = False
    cfg.assist_initial_stage = len(cfg.assist_force_levels) - 1
    cfg.assist_zero_probability = 1.
    # Isolate the get-up itself; preserve startup physical randomization and observation noise.
    for name in list(vars(cfg.events)):
        term = getattr(cfg.events, name)
        if getattr(term, 'mode', None) == 'interval':
            setattr(cfg.events, name, None)
    params = cfg.events.reset_from_reference.params
    params.update(birth_probabilities=(1., 0., 0., 0., 0.), transition_frame_ranges=None,
                  perturb_state_bank=None, recovery_state_bank=None)
    original_sample = MotionDataset.sample_reset_states

    def fixed_reset(env, env_ids, **kwargs):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
        motion_ids = ids // 2

        def sample(dataset, count, **unused):
            if count != len(ids):
                raise RuntimeError('Unexpected reset sampling size')
            result = {key: torch.stack([dataset.clips[int(m)][key][0] for m in motion_ids])
                      for key in dataset.clips[0]}
            result.update(motion_ids=motion_ids.clone(), frame_ids=torch.zeros_like(ids),
                          initial_branch=torch.ones_like(ids, dtype=torch.bool))
            return result
        MotionDataset.sample_reset_states = sample
        try:
            reset_from_motion_dataset(env, env_ids, **kwargs)
        finally:
            MotionDataset.sample_reset_states = original_sample

    fixed_reset.__signature__ = inspect.signature(reset_from_motion_dataset)
    cfg.events.reset_from_reference.func = fixed_reset
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    agent.algorithm.amp_cfg = checkpoint['goal_amp_v1']['settings']
    report = dict(complete=False, checkpoint=str(args.checkpoint),
                  conditions='zero assist; fixed frame zero; no interval pushes; startup randomization/noise preserved')
    with launch_simulation(cfg, args):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.x2_v140_getup_env import X2V140MultiMotionGetUpEnv
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.goal_mode import goal_state
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.getup import ground_contact_force
        from isaaclab.managers import SceneEntityCfg
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
        env = X2V140MultiMotionGetUpEnv(cfg=cfg)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        try:
            runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=agent.device)
            runner.load(str(args.checkpoint.resolve()), load_cfg=dict(actor=True, critic=True,
                        optimizer=False, iteration=False, rnd=False, amp=False, assist_curriculum=False))
            runner.get_inference_policy(device=env.device)
            obs = wrapped.get_observations()
            state = goal_state(env)
            robot = env.scene['robot']
            term = env.action_manager.get_term('joint_pos')
            ids = torch.arange(env.num_envs, device=env.device)
            # 报告的 delay 仍按控制周期计，换算到当前训练使用的延迟单位。
            period = cfg.decimation if term._physics_delay else 1
            term._communication_delay_steps.copy_((ids % 2) * period)
            report["delay_unit_ms"] = env.step_dt * 1000.0
            stochastic = torch.zeros_like(ids, dtype=torch.bool)
            if args.swap_stochastic:
                stochastic = ~stochastic
            motion = env._getup_reference_motion_ids.clone()
            active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
            trace, episodes, latest = [], [], {}
            report.update(joint_names=list(robot.joint_names),
                          swapped_stochastic=args.swap_stochastic,
                          action_joint_names=[robot.joint_names[i] for i in term._joint_ids],
                          initial_joint_pos=robot.data.joint_pos.torch.cpu().tolist(),
                          initial_root_pose=torch.cat((robot.data.root_pos_w.torch,
                                                       robot.data.root_quat_w.torch), -1).cpu().tolist())
            report['soft_limits'] = robot.data.soft_joint_pos_limits.torch[0].cpu().tolist()
            report['hard_limits'] = robot.data.joint_pos_limits.torch[0].cpu().tolist()
            report['kp'] = robot.data.joint_stiffness.torch.cpu().tolist()
            report['kd'] = robot.data.joint_damping.torch.cpu().tolist()
            report['effort_limits'] = robot.data.joint_effort_limits.torch.cpu().tolist()
            report['torque_note'] = 'backend_actuation is PhysX getter; pd_estimate is instantaneous Kp error minus Kd velocity, not measured implicit drive force.'
            from x2_style_mimic.algorithms.amp.history import AMPHistory
            ah = AMPHistory(env.num_envs, obs['amp'].shape[-1], 5, env.device)
            mh = torch.full((env.num_envs, 5), -1, device=env.device, dtype=torch.long)
            amp_rows = []
            import warp as wp
            update = state.update

            def capture(height, ru, tu, feet, speed, spin, dt, c, **kwargs):
                old = state.mode.clone()
                update(height, ru, tu, feet, speed, spin, dt, c, **kwargs)
                values = dict(height=height, root_tilt=ru.clamp(-1, 1).acos() * 180 / math.pi,
                              torso_tilt=tu.clamp(-1, 1).acos() * 180 / math.pi,
                              speed=speed, spin=spin, old_mode=old, new_mode=state.mode,
                              joint_pos=robot.data.joint_pos.torch,
                              joint_vel=robot.data.joint_vel.torch,
                              target=term.processed_actions,
                              raw_action=term.raw_actions,
                              pd_estimate=robot.data.joint_stiffness.torch * (robot.data.joint_pos_target.torch-robot.data.joint_pos.torch) + robot.data.joint_damping.torch * (robot.data.joint_vel_target.torch-robot.data.joint_vel.torch),
                              backend_actuation=wp.to_torch(robot.root_physx_view.get_dof_actuation_forces()),
                              pose_score=__import__('x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.getup', fromlist=['goal_pose_score']).goal_pose_score(env))
                for side in ('left', 'right'):
                    for part in ('hand', 'foot'):
                        values[f'{side}_{part}_force'] = ground_contact_force(
                            env, SceneEntityCfg(f'{side}_{part}_ground_contact'))
                latest.clear()
                latest.update({k: v.clone() for k, v in values.items()})

            state.update = capture
            for step in range(1050):
                before = active.clone()
                ah.begin(obs['amp'])
                mode0=obs['goal'][:,:3].argmax(-1)
                mh[ah.counts==1]=-1
                mh[ah.counts==1,-1]=mode0[ah.counts==1]
                mean = runner.alg.actor(obs).clone()
                sampled = runner.alg.actor(obs, stochastic_output=True)
                actions = torch.where(stochastic[:, None], sampled, mean)
                obs, _, done, extras = wrapped.step(actions)
                windows, valid=ah.advance(extras['amp_next_state'], done.bool())
                mode=extras['goal_next_mode'].long()
                mh[:,:-1]=mh[:,1:].clone();mh[:,-1]=mode
                valid &= (mh==mode[:,None]).all(-1) & before
                if step % 5 == 0 and bool(valid.any()):
                    ii=valid.nonzero().flatten()
                    amp_rows.append(dict(windows=windows[ii].cpu(),mode=mode[ii].cpu(),env=ii.cpu(),
                                         t=torch.full((len(ii),), (step+1)*env.step_dt),
                                         score=runner.alg.discriminator(windows[ii],mode[ii]).cpu()))
                mh[done.bool()]=-1
                if True:
                    for i in before.nonzero().flatten().tolist():
                        row = dict(env=i, motion=int(motion[i]), stochastic=bool(stochastic[i]),
                                   delay=i % 2, t=round((step + 1) * env.step_dt, 3))
                        row.update({k: v[i].cpu().tolist() for k, v in latest.items()})
                        trace.append(row)
                for i in (done.bool() & before).nonzero().flatten().tolist():
                    snap = env._getup_progress_snapshot
                    episodes.append(dict(env=i, motion=int(motion[i]), stochastic=bool(stochastic[i]),
                                         delay=i % 2, succeeded=bool(snap['succeeded'][i]),
                                         max_hold=float(snap['max_hold_seconds'][i]),
                                         final_hold=float(snap['hold_seconds'][i]),
                                         duration=(step + 1) * env.step_dt))
                active &= ~done.bool()
                if step % 200 == 0:
                    print('STEP', step, 'active', int(active.sum()), flush=True)
                if not bool(active.any()):
                    break
            report.update(complete=not bool(active.any()), episodes=episodes, trace=trace)
            if amp_rows:
                data={k:torch.cat([r[k] for r in amp_rows]) for k in amp_rows[0]}
                data['state_std']=runner.alg.discriminator.state_std.cpu()
                data['reference_by_mode']=[torch.cat([runner.alg.reference.dataset.amp_states[clip].unfold(0,5,1).permute(0,2,1) for clip, starts in runner.alg.reference.pools[m]]).cpu() for m in range(3)]
                torch.save(data,args.report.with_suffix('.amp.pt'))
            print('RESULT', json.dumps(episodes), flush=True)
        finally:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2))
            wrapped.close()


if __name__ == '__main__':
    with torch.inference_mode():
        main()
