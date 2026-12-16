"""Standalone V140 three-mode playback. Uses the pinned environment and current motion assets."""
import argparse
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "logs/rsl_rl/x2_prone_multimotion/2026-12-15_00-23-41_v140_originalpd_arm003_friction03_torque090_w030_task8_12_10_style40_50_32_scratch20k"
TASK = "X2-V140-Prone-MultiMotion-v0"


def run(folder):
    # Resolve the historical package before importing any Isaac Lab extensions.
    with tempfile.TemporaryFile() as stream:
        subprocess.run(["git", "archive", "2a88d57", "source"], cwd=ROOT, stdout=stream, check=True)
        stream.seek(0)
        with tarfile.open(fileobj=stream) as archive:
            archive.extractall(folder, filter="data")
    (folder / "data").symlink_to(ROOT / "data", target_is_directory=True)
    sys.path.insert(0, str(folder / "source/x2_style_mimic"))

    import gymnasium as gym
    import torch
    from diagnostics import MultiMotionDiagnostics
    from rsl_rl.models import MLPModel
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    import isaaclab_tasks
    from isaaclab_tasks.utils import add_launcher_args, launch_simulation, setup_preset_cli
    from isaaclab_tasks.utils.hydra import hydra_task_config
    import x2_style_mimic

    if not Path(x2_style_mimic.__file__).resolve().is_relative_to(folder):
        raise RuntimeError("未加载三模式源码，停止回放")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=RUN / "model_7000.pt")
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-episodes-per-env", type=int, default=0)
    parser.add_argument("--diagnostic-report", type=Path)
    add_launcher_args(parser)
    if not any(arg.split("=")[0] in ("--viz", "--visualizer") for arg in sys.argv):
        sys.argv.extend(["--viz", "kit"])
    args, rest = setup_preset_cli(parser)
    sys.argv = [sys.argv[0], *rest]
    path = args.checkpoint.resolve()
    if not path.is_file():
        parser.error(f"找不到模型 {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
    if state["mlp.0.weight"].shape[1] != 465:
        parser.error("仅支持 465 维 V140 三模式 Actor")
    print(f"[旧版回放] {path} | 2a88d57 | 465 维 | 零辅助首帧", flush=True)

    @hydra_task_config(TASK, "rsl_rl_cfg_entry_point")
    def play(cfg, agent):
        cfg.scene.num_envs = args.num_envs
        cfg.seed = args.seed
        cfg.sim.device = args.device or "cuda:0"
        cfg.assist_curriculum_enabled = False
        cfg.assist_initial_stage = len(cfg.assist_force_levels) - 1
        cfg.assist_zero_probability = 1.0
        cfg.push_curriculum_cfg = {**cfg.push_curriculum_cfg, "enabled": False}
        cfg.events.reset_from_reference.params.update(
            transition_frame_ranges=None, start_phase=0.0, end_phase=0.0,
            birth_probabilities=(1., 0., 0., 0., 0.), perturb_state_bank=None, recovery_state_bank=None,
        )
        with launch_simulation(cfg, args):
            raw = gym.make(TASK, cfg=cfg)
            try:
                env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
                obs = env.get_observations()
                params = agent.to_dict()["actor"]
                actor = MLPModel(obs, {"actor": ["policy"]}, "actor", env.num_actions,
                                 hidden_dims=params["hidden_dims"], activation=params["activation"],
                                 obs_normalization=True, distribution_cfg=params["distribution_cfg"])
                actor.load_state_dict(state, strict=True)
                actor.to(env.device).eval()
                report = args.diagnostic_report or path.parent / "diagnostics" / f"legacy_{path.stem}.json"
                diag = MultiMotionDiagnostics(env.unwrapped, episodes_per_env=args.eval_episodes_per_env,
                                              output_path=str(report))
                sim = env.unwrapped.sim
                viewers = tuple(sim.visualizers)
                dt = env.unwrapped.step_dt
                print("[旧版回放] Actor 已加载，Ctrl+C 退出", flush=True)
                try:
                    with torch.inference_mode():
                        while not diag.complete:
                            start = time.monotonic()
                            obs, _, dones, extras = env.step(actor(obs))
                            diag.update(dones, extras)
                            if diag.steps % round(10 / dt) == 0:
                                diag.report()
                            if viewers:
                                if not any(v.is_running() for v in viewers):
                                    break
                                time.sleep(max(0., dt - (time.monotonic() - start)))
                except KeyboardInterrupt:
                    pass
                finally:
                    if diag.reported_steps != diag.steps:
                        diag.report()
            finally:
                raw.close()

    play()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="x2_legacy_") as tmp:
        run(Path(tmp))
