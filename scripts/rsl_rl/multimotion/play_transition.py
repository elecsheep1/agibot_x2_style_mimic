# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint of an RL agent from RSL-RL."""

import argparse
import math
import types
from transition_diagnostics import TransitionDiagnostics as MultiMotionDiagnostics
from hold_targets import LegTargetHold
import contextlib
import importlib.metadata as metadata
import os
import sys
import time

import gymnasium as gym
import torch
from packaging import version
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.string import list_intersection, string_to_callable

from isaaclab_rl.rsl_rl import (
    RslRlBaseRunnerCfg,
    RslRlVecEnvWrapper,
    export_policy_as_jit,
    export_policy_as_onnx,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import (
    add_launcher_args,
    get_checkpoint_path,
    launch_simulation,
    setup_preset_cli,
)
from isaaclab_tasks.utils.hydra import hydra_task_config

# local imports
import cli_args  # isort: skip

import x2_style_mimic.tasks  # noqa: F401
with contextlib.suppress(ImportError):
    import isaaclab_tasks_experimental  # noqa: F401

# -- argparse ----------------------------------------------------------------
parser = argparse.ArgumentParser(description="Play a checkpoint of an RL agent from RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during play.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, required=True, help="Explicit task compatible with the historical transition algorithm.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--assist-force", type=float, default=0.0,
                    help="Diagnostic force cap in N; same 2-to-5 s fade as training. 0 is unassisted.")
parser.add_argument("--motion-id", type=int, default=-1,
                    help="Fix one manifest motion ID; -1 assigns all enabled motions cyclically at reset.")
parser.add_argument("--birth-frames", type=int, nargs="+", default=None,
                    help="One fixed zero-based birth frame per manifest motion, in manifest order. Default: frame 0.")
parser.add_argument("--hold-leg-targets-after", type=float, default=None,
                    help="First-episode diagnostic: hold hip-pitch/knee final targets after this many seconds.")
parser.add_argument("--eval-episodes-per-env", type=int, default=1,
                    help="Count the first K complete episodes per environment; 0 runs until interrupted.")
parser.add_argument("--amp-window-report", type=str, default=None, help="Save full AMP windows (.pt) and phase analysis (.json).")
parser.add_argument("--diagnostic-interval", type=float, default=10.0)
parser.add_argument("--diagnostic-report", type=str, default=None)
parser.add_argument("--external_callback", default=None, help="Fully qualified path to an externally defined callback.")
cli_args.add_rsl_rl_args(parser)
add_launcher_args(parser)
args_cli, remaining_args = setup_preset_cli(parser)
if not math.isfinite(args_cli.assist_force) or args_cli.assist_force < 0:
    parser.error("--assist-force must be finite and nonnegative")
if args_cli.birth_frames is not None and any(frame < 0 for frame in args_cli.birth_frames):
    parser.error("--birth-frames must contain nonnegative frame indices")
if args_cli.hold_leg_targets_after is not None:
    if not math.isfinite(args_cli.hold_leg_targets_after) or args_cli.hold_leg_targets_after < 0:
        parser.error("--hold-leg-targets-after must be finite and nonnegative")
    if args_cli.eval_episodes_per_env != 1:
        parser.error("Target hold requires --eval-episodes-per-env 1")
if args_cli.eval_episodes_per_env < 0 or args_cli.diagnostic_interval <= 0:
    parser.error("Episode quota must be nonnegative and diagnostic interval positive")

if args_cli.video:
    args_cli.enable_cameras = True


# Call an external callback if requested. This gives opportunity to external code to register the environments
# The function is expected to return a list of arguments that were not consumed by the callback.
remaining_args_env_registration = None
if args_cli.external_callback:
    external_callback_function = string_to_callable(args_cli.external_callback, separator=".")
    remaining_args_env_registration = external_callback_function()

# clear out sys.argv for Hydra
# The remaining arguments are the arguments that were not consumed by both this scripts
# argparser and (optionally) the external callback function.
remaining_args = list_intersection(remaining_args, remaining_args_env_registration)
sys.argv = [sys.argv[0]] + remaining_args

# Check for installed RSL-RL version
installed_version = metadata.version("rsl-rl-lib")


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    with launch_simulation(env_cfg, args_cli):
        # grab task name for checkpoint path
        task_name = args_cli.task.split(":")[-1]
        train_task_name = task_name.replace("-Play", "")

        # override configurations with non-hydra CLI arguments
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

        # handle deprecated configurations
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

        # set the environment seed
        # note: certain randomizations occur in the environment initialization so we set the seed here
        env_cfg.seed = agent_cfg.seed
        env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

        # specify directory for logging experiments
        log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
        log_root_path = os.path.abspath(log_root_path)
        print(f"[INFO] Loading experiment from directory: {log_root_path}")
        if args_cli.use_pretrained_checkpoint:
            resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
            if not resume_path:
                print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
                return
        elif args_cli.checkpoint:
            resume_path = retrieve_file_path(args_cli.checkpoint)
        else:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

        log_dir = os.path.dirname(resume_path)

        # set the log directory for the environment
        env_cfg.log_dir = log_dir

        # Evaluation always uses zero force, irrespective of training curriculum stage.
        env_cfg.assist_curriculum_enabled = False
        if getattr(env_cfg, "push_curriculum_cfg", None):
            env_cfg.push_curriculum_cfg = {**env_cfg.push_curriculum_cfg, "enabled": False}
        env_cfg.assist_force_levels = (float(args_cli.assist_force), 0.0)
        env_cfg.assist_initial_stage = 0
        env_cfg.assist_zero_probability = 0.0 if args_cli.assist_force > 0 else 1.0
        print(f"[转换诊断] 辅助力上限 {args_cli.assist_force:.1f} N；自动课程关闭；训练源码不变。", flush=True)

        reset_params = env_cfg.events.reset_from_reference.params
        reset_params.update(
            transition_frame_ranges=None,
            start_phase=0.0,
            end_phase=0.0,
            birth_probabilities=(1.0, 0.0, 0.0, 0.0, 0.0),
            perturb_state_bank=None,
            recovery_state_bank=None,
        )
        if args_cli.birth_frames is None:
            print("[验收出生] 所有动作从第0帧开始，训练混合出生已关闭。", flush=True)
        else:
            reset_params["birth_probabilities"] = (0.0, 0.0, 1.0, 0.0, 0.0)
            reset_params["transition_frame_ranges"] = tuple((f, f) for f in args_cli.birth_frames)
            print(f"[参考帧对照] 出生帧={args_cli.birth_frames}；不代表第0帧完整起身验收。", flush=True)

        # create isaac environment
        # Diagnostic-only probes: do not change the training scene configuration.
        from isaaclab.sensors import ContactSensorCfg
        for name in ('left_wrist_roll_link', 'right_wrist_roll_link',
                     'left_knee_link', 'right_knee_link',
                     'left_elbow_link', 'right_elbow_link'):
            setattr(env_cfg.scene, 'transition_' + name, ContactSensorCfg(
                prim_path='{ENV_REGEX_NS}/Robot/Geometry/base_link/.*' + name,
                update_period=0.0, history_length=3,
                filter_prim_paths_expr=['/World/ground/GroundPlane/CollisionPlane'],
            ))
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

        # convert to single-agent instance if required by the RL algorithm
        if isinstance(env.unwrapped.cfg, DirectMARLEnvCfg):
            from isaaclab.envs import multi_agent_to_single_agent

            env = multi_agent_to_single_agent(env)

        # wrap for video recording
        if args_cli.video:
            video_kwargs = {
                "video_folder": os.path.join(log_dir, "videos", "play"),
                "step_trigger": lambda step: step == 0,
                "video_length": args_cli.video_length,
                "disable_logger": True,
            }
            print("[INFO] Recording videos during play.")
            print_dict(video_kwargs, nesting=4)
            env = gym.wrappers.RecordVideo(env, **video_kwargs)

        # wrap around environment for rsl-rl
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

        dataset = env.unwrapped._getup_motion_dataset_cache[1]
        active = (dataset.weights > 0).nonzero(as_tuple=False).flatten()
        if args_cli.motion_id >= 0:
            if args_cli.motion_id not in active.tolist():
                raise ValueError("--motion-id must select an enabled manifest entry")
            active = active.new_tensor([args_cli.motion_id])
        elif env.unwrapped.num_envs % len(active):
            raise ValueError("Use a multiple of the number of enabled motions for balanced initial births")
        cursor = [0]
        def diagnostic_motion_ids(this, count):
            ids = active[(torch.arange(count, device=active.device) + cursor[0]) % len(active)]
            cursor[0] += count
            return ids
        dataset._sample_motion_ids = types.MethodType(diagnostic_motion_ids, dataset)
        env.unwrapped.reset()
        print("[转换诊断] 出生动作分配：", env.unwrapped._getup_reference_motion_ids.tolist(), flush=True)

        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        if agent_cfg.class_name == "OnPolicyRunner":
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        elif agent_cfg.class_name == "DistillationRunner":
            runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        else:
            raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
        runner.load(resume_path, load_cfg={
            "actor": True, "critic": True, "optimizer": False,
            "iteration": False, "rnd": False, "amp": True,
            "assist_curriculum": False,
        })

        # obtain the trained policy for inference
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        # export the trained policy to JIT and ONNX formats
        export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")

        if version.parse(installed_version) >= version.parse("4.0.0"):
            # use the new export functions for rsl-rl >= 4.0.0
            runner.export_policy_to_jit(path=export_model_dir, filename="policy.pt")
            runner.export_policy_to_onnx(path=export_model_dir, filename="policy.onnx")
            policy_nn = None  # Not needed for rsl-rl >= 4.0.0
        else:
            # extract the neural network for rsl-rl < 4.0.0
            if version.parse(installed_version) >= version.parse("2.3.0"):
                policy_nn = runner.alg.policy
            else:
                policy_nn = runner.alg.actor_critic

            # extract the normalizer
            if hasattr(policy_nn, "actor_obs_normalizer"):
                normalizer = policy_nn.actor_obs_normalizer
            elif hasattr(policy_nn, "student_obs_normalizer"):
                normalizer = policy_nn.student_obs_normalizer
            else:
                normalizer = None

            # export to JIT and ONNX
            export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
            export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

        dt = env.unwrapped.step_dt
        diagnostics = MultiMotionDiagnostics(
            env.unwrapped,
            episodes_per_env=args_cli.eval_episodes_per_env,
            output_path=args_cli.diagnostic_report or os.path.join(
                log_dir, "diagnostics", f"transition_force{args_cli.assist_force:g}_motion{args_cli.motion_id}.json"
            ),
        )
        interval_steps = max(1, round(args_cli.diagnostic_interval / dt))
        target_hold = LegTargetHold(env.unwrapped, args_cli.hold_leg_targets_after, agent_cfg.clip_actions)
        env.unwrapped._diagnostic_leg_target_hold = target_hold
        if args_cli.hold_leg_targets_after is not None:
            print(f"[髋膝保持对照] {args_cli.hold_leg_targets_after:.2f}秒后保持当时最终目标；"
                  "踝与其他关节由策略控制。结果不代表原策略。", flush=True)

        # reset environment
        obs = env.get_observations()
        amp_audit = None
        if args_cli.amp_window_report:
            from amp_window_audit import AMPWindowAudit
            amp_audit = AMPWindowAudit(env.unwrapped, runner.alg, args_cli.amp_window_report, resume_path, args_cli.eval_episodes_per_env)
        timestep = 0
        # simulate environment
        try:
            while True:
                start_time = time.time()
                # run everything in inference mode
                with torch.inference_mode():
                    # agent stepping
                    if amp_audit is not None:
                        amp_audit.begin(obs)
                    actions = policy(obs)
                    actions = target_hold.apply(actions)
                    # env stepping
                    obs, _, dones, extras = env.step(actions)
                    if amp_audit is not None:
                        amp_audit.advance(dones, extras)
                    diagnostics.update(dones, extras)
                    target_hold.update(dones)
                    # reset recurrent states for episodes that have terminated
                    if version.parse(installed_version) >= version.parse("4.0.0"):
                        policy.reset(dones)
                    else:
                        policy_nn.reset(dones)
                if diagnostics.steps % interval_steps == 0 or diagnostics.complete:
                    diagnostics.report()
                if diagnostics.complete:
                    break
                if args_cli.video:
                    timestep += 1
                    if timestep == args_cli.video_length:
                        break

                sleep_time = dt - (time.time() - start_time)
                if args_cli.real_time and sleep_time > 0:
                    time.sleep(sleep_time)

        except KeyboardInterrupt:
            pass
        finally:
            if diagnostics.reported_steps != diagnostics.steps:
                diagnostics.report()
            if amp_audit is not None:
                amp_audit.close()
            diagnostics.close()
            env.close()


if __name__ == "__main__":
    main()
