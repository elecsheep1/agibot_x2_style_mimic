"""Real Isaac integration probe. Forced activation is TEST ONLY, never learning evidence."""
import argparse
from copy import deepcopy
from importlib.metadata import version
import json
from pathlib import Path
import sys

import torch


def main():
    torch.set_num_threads(1)
    from isaaclab_tasks.utils import add_launcher_args, launch_simulation, resolve_task_config, setup_preset_cli
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--probe-level', type=int, default=0,
                        help='TEST ONLY: choose the disturbance level without waiting for curriculum promotion.')
    add_launcher_args(parser)
    args, rest = setup_preset_cli(parser)
    if args.checkpoint is None or args.report is None:
        parser.error('--checkpoint and --report are required')
    sys.argv = [sys.argv[0]] + rest
    import x2_style_mimic.tasks
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg, RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    cfg, agent = resolve_task_config('X2-V140-Prone-MultiMotion-v0', 'rsl_rl_cfg_entry_point')
    agent = handle_deprecated_rsl_rl_cfg(agent, version('rsl-rl-lib'))
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    agent.algorithm.amp_cfg = deepcopy(checkpoint['goal_amp_v1']['settings'])
    cfg.scene.num_envs = 16
    cfg.seed = 42
    cfg.assist_curriculum_enabled = False
    cfg.assist_initial_stage = len(cfg.assist_force_levels) - 1
    cfg.assist_zero_probability = 1.
    if args.device:
        cfg.sim.device = args.device
        agent.device = args.device
    report = dict(complete=False, test_only_forced_activation=True, checks={})
    with launch_simulation(cfg, args):
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.x2_v140_getup_env import X2V140MultiMotionGetUpEnv
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.push_curriculum import get_push_curriculum
        from x2_style_mimic.tasks.manager_based.x2_style_mimic.mdp.getup.goal_mode import goal_state
        env = X2V140MultiMotionGetUpEnv(cfg=cfg)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        try:
            course = get_push_curriculum(env)
            assert not course.active
            assert not bool((env._getup_birth_types == 5).any())
            report['checks']['no_standing_births_before_activation'] = True
            # Probe the actual reset path at its production allocation probability.
            course.active = True
            if not 0 <= args.probe_level < len(course.cfg['velocity_levels']):
                raise ValueError('Invalid probe level')
            course.level = args.probe_level
            counts = 0
            for _ in range(20):
                wrapped.reset()
                counts += int((env._getup_birth_types == 5).sum())
            share = counts / (20 * env.num_envs)
            assert .1 < share < .3, share
            report['checks']['standing_birth_share_320_resets'] = share
            # Force all slots into the new branch only to exercise its runtime hooks.
            course.cfg['standing_probability'] = 1.
            obs, _ = wrapped.reset()
            assert bool((env._getup_birth_types == 5).all())
            assert not bool(goal_state(env).succeeded.any())
            assert bool((env._getup_assist.episode_force == 0.).all())
            assert bool((env._getup_reference_motion_ids == -1).all())
            assert not bool(course.pending.any())
            report['checks']['standing_birth_no_fake_success_zero_assist'] = True
            runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=agent.device)
            runner.load(str(args.checkpoint.resolve()), load_cfg=dict(actor=True, critic=True,
                        optimizer=False, iteration=False, rnd=False, amp=False, assist_curriculum=False))
            policy = runner.get_inference_policy(device=env.device)
            first_push = None
            saw_balance = False
            for step in range(1000):
                previous_pushes = course.total_pushes
                obs, _, done, extras = wrapped.step(policy(obs))
                assert bool(torch.isfinite(env.scene['robot'].data.root_pos_w.torch).all())
                if course.total_pushes > previous_pushes:
                    if first_push is None:
                        first_push = (step + 1) * env.step_dt
                    assert first_push >= 3.0 - env.step_dt
                saw_balance |= bool((extras['goal_next_mode'] == 2).any())
                if bool(done.any()):
                    # All probe births are type 5: they must not produce GetUp success logs.
                    assert 'GetUp/success_rate' not in extras['log']
                if step % 200 == 0:
                    print('PUSH PROBE', step, 'pushes', course.total_pushes, flush=True)
                if step >= 600 and course.total_pushes and len(course.push_results):
                    break
            assert first_push is not None, 'No real push was exercised by the probe'
            assert len(course.push_results), 'No push outcome was observed'
            # Verify the actual algorithm checkpoint hook, including fresh per-episode caches.
            saved = runner.alg.save()
            assert 'push_curriculum' in saved
            expected = deepcopy(course.state_dict())
            course.active = False
            runner.alg.load(saved, load_cfg=dict(actor=True, critic=True, optimizer=True,
                           iteration=True, rnd=False, assist_curriculum=False))
            assert course.state_dict() == expected
            assert not bool(course.pending.any())
            report.update(complete=True, first_push_s=first_push, saw_balance=saw_balance,
                          probe_level=args.probe_level,
                          metrics=course.metrics(), production_thresholds_unchanged=True)
            report['checks']['checkpoint_roundtrip'] = True
            print('PUSH PROBE COMPLETE', json.dumps(report), flush=True)
        finally:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2))
            wrapped.close()


if __name__ == '__main__':
    with torch.inference_mode():
        main()
