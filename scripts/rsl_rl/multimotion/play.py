# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint of an RL agent from RSL-RL."""

import argparse
from diagnostics import MultiMotionDiagnostics
import contextlib
import importlib.metadata as metadata
import os
import sys
import time
from pathlib import Path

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
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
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
parser.add_argument("--task", type=str, default="X2-V140-Prone-MultiMotion-v0", help="Name of the task.")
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
parser.add_argument("--eval-episodes-per-env", type=int, default=4,
                    help="Count the first K complete episodes per environment; 0 runs until interrupted.")
parser.add_argument("--diagnostic-interval", type=float, default=10.0)
parser.add_argument("--diagnostic-report", type=str, default=None)
parser.add_argument("--amp-window-report", type=str, default=None,
                    help="Capture AMP windows and reference-normalized feature errors with the checkpoint discriminator.")
parser.add_argument("--legacy-raw-action", action="store_true",
                    help="Use raw last_action for older V140 checkpoints.")
parser.add_argument("--policy-only", action="store_true",
                    help="Load only the actor and its observation normalizer; for inference across reference/config changes.")
parser.add_argument("--amp-gradient-report", type=str, default=None,
                    help="Read-only stochastic PPO/AMP gradient audit; writes JSON, never updates weights.")
parser.add_argument("--motion-manifest", type=str, default=None,
                    help="Reference manifest for evaluation births (also used to initialize AMP reference data).")
parser.add_argument("--external_callback", default=None, help="Fully qualified path to an externally defined callback.")
cli_args.add_rsl_rl_args(parser)
add_launcher_args(parser)
args_cli, remaining_args = setup_preset_cli(parser)
if args_cli.eval_episodes_per_env < 0 or args_cli.diagnostic_interval <= 0:
    parser.error("Episode quota must be nonnegative and diagnostic interval positive")

if (args_cli.amp_window_report or args_cli.amp_gradient_report) and args_cli.policy_only:
    parser.error("AMP analysis requires the checkpoint discriminator; omit --policy-only")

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

        if args_cli.legacy_raw_action:
            from isaaclab.envs import mdp
            env_cfg.observations.policy.last_action.func = mdp.last_action
            env_cfg.observations.policy.last_action.params = {}
            print("[验收] last_action = raw", flush=True)

        # override configurations with non-hydra CLI arguments
        agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

        # handle deprecated configurations
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

        # set the environment seed
        # note: certain randomizations occur in the environment initialization so we set the seed here
        env_cfg.seed = agent_cfg.seed
        env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
        # Keep inference tensors on the same explicitly requested device as
        # the environment.  Previously ``--device cpu`` changed PhysX only,
        # while the runner still attempted to construct CUDA networks.
        if args_cli.device is not None:
            agent_cfg.device = args_cli.device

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

        # 相同 468 维输入可能对应不同的均值网络和腰部增益。
        actor_state = None
        if train_task_name == "X2-V140-Prone-MultiMotion-v0":
            import yaml
            from common.replay_cfg import (
                restore_training_gains, select_actor,
            )
            checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
            actor_state = checkpoint["actor_state_dict"]
            select_actor(agent_cfg, actor_state, checkpoint.get("actor_architecture"))
            del checkpoint
            env_file = os.path.join(log_dir, "params", "env.yaml")
            if os.path.isfile(env_file):
                with open(env_file) as stream:
                    restore_training_gains(env_cfg, yaml.load(stream, Loader=yaml.BaseLoader))
            else:
                print("[回放] 缺少 params/env.yaml，使用当前配置的 PD，无法验证训练增益。")

        # set the log directory for the environment
        env_cfg.log_dir = log_dir

        # Evaluation always uses zero force, irrespective of training curriculum stage.
        env_cfg.assist_curriculum_enabled = False
        if getattr(env_cfg, "push_curriculum_cfg", None):
            env_cfg.push_curriculum_cfg = {**env_cfg.push_curriculum_cfg, "enabled": False}
        env_cfg.assist_initial_stage = len(env_cfg.assist_force_levels) - 1
        env_cfg.assist_zero_probability = 1.0
        print("[多动作验收] 全程零辅助力；自动课程关闭；成功后继续运行。", flush=True)

        # Full get-up evaluation must not inherit mixed training births.
        reset_params = env_cfg.events.reset_from_reference.params
        if args_cli.motion_manifest:
            manifest_path = os.path.abspath(args_cli.motion_manifest)
            if not os.path.isfile(manifest_path):
                raise FileNotFoundError(manifest_path)
            reset_params["manifest_file"] = manifest_path
            agent_cfg.algorithm.amp_cfg["manifest_file"] = manifest_path
            print(f"[验收参考] {manifest_path}", flush=True)
        reset_params.update(
            transition_frame_ranges=None,
            start_phase=0.0,
            end_phase=0.0,
            birth_probabilities=(1.0, 0.0, 0.0, 0.0, 0.0),
            perturb_state_bank=None,
            recovery_state_bank=None,
        )
        print("[验收出生] 所有动作从第0帧开始，训练混合出生已关闭。", flush=True)

        # create isaac environment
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

        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        if agent_cfg.class_name == "OnPolicyRunner":
            runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        elif agent_cfg.class_name == "DistillationRunner":
            runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        else:
            raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
        if args_cli.policy_only:
            # Legacy GoalAMPWindowPPO.load validates the discriminator even with amp=False.
            if actor_state is None:
                actor_state = torch.load(resume_path, map_location="cpu", weights_only=False)["actor_state_dict"]
            runner.alg.actor.load_state_dict(actor_state, strict=True)
            del actor_state
            print("[纯策略回放] 已严格加载 Actor 和观测归一化参数。", flush=True)
        else:
            runner.load(resume_path, map_location=agent_cfg.device, load_cfg={
                "actor": True, "critic": True, "optimizer": False,
                "iteration": False, "rnd": False, "amp": True,
                "assist_curriculum": False,
            })

        if args_cli.amp_gradient_report:
            from amp_gradient_audit import run_audit
            try:
                run_audit(env, runner, args_cli.amp_gradient_report, resume_path)
            finally:
                env.close()
            return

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
                log_dir, "diagnostics", "multimotion_latest.json"
            ),
        )
        interval_steps = max(1, round(args_cli.diagnostic_interval / dt))

        # reset environment
        obs = env.get_observations()
        amp_audit = None
        if args_cli.amp_window_report:
            from amp_window_audit import AMPWindowAudit
            amp_audit = AMPWindowAudit(env.unwrapped, runner.alg, args_cli.amp_window_report,
                                       resume_path, args_cli.eval_episodes_per_env)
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
                    # env stepping
                    obs, _, dones, extras = env.step(actions)
                    if amp_audit is not None:
                        amp_audit.advance(dones, extras)
                    diagnostics.update(dones, extras)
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
            try:
                if amp_audit is not None:
                    amp_audit.close()
            finally:
                env.close()


if __name__ == "__main__":
    main()
