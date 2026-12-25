"""只读回合快照。专项 RSI 与正常起身使用独立分母，结果写入 extras["log"]。"""

import torch

from .mdp.getup.getup_births import (
    GETUP_BIRTH_NAMES,
    PUSH_RSI,
    ROLL_FAILURE_RSI,
    REAL_RSI,
    STANDING_RSI,
    WALK_RSI,
)


def log_episode_metrics(env, log, episode_stats, walk_course):
    """父类重置后调用，出生类型和动作编号均来自刚结束的回合。"""
    if walk_course is not None:
        _log_walk_rsi(log, episode_stats, walk_course)
    _log_standing_rsi(env, log, episode_stats)

    births = episode_stats["birth_types"]
    push = births == PUSH_RSI
    log["PushRSI/episode_fraction"] = push.float().mean()
    if push.any():
        log["PushRSI/sent_rate"] = episode_stats["push_sent"][push].float()
    getup_episode = (births < 5) | (births == ROLL_FAILURE_RSI) | (births == REAL_RSI)
    if hasattr(env, "_roll_failure_bank"):
        log["RollRSI/episode_fraction"] = (births == ROLL_FAILURE_RSI).float()
    if not bool(getup_episode.any()):
        return
    getup_stats = {key: value[getup_episode] for key, value in episode_stats.items()}
    _log_getup(env, log, getup_stats)


def _log_walk_rsi(log, episode_stats, walk_course):
    rsi = episode_stats["birth_types"] == WALK_RSI
    log["WalkRSI/active"] = float(walk_course.active)
    log["WalkRSI/stage"] = float(walk_course.stage)
    log["WalkRSI/static_probability"] = walk_course.static_probability
    log["WalkRSI/episode_fraction"] = rsi.float().mean()
    if rsi.any():
        log["WalkRSI/fall_rate"] = episode_stats["walk_fell"][rsi].float().mean()
        log["WalkRSI/distance"] = episode_stats["walk_distance"][rsi].mean()
        steps = episode_stats["moving_steps"][rsi].sum().clamp_min(1)
        log["WalkRSI/tracking_rate"] = episode_stats["tracked_steps"][rsi].sum() / steps
        if "walk_success" in episode_stats:
            success = episode_stats["walk_success"][rsi].float()
            log["WalkRSI/success_rate"] = success
            if "static_walk_birth" in episode_stats:
                static = episode_stats["static_walk_birth"][rsi]
                for label, mask in (("static", static), ("dynamic", ~static)):
                    if mask.any():
                        log[f"WalkRSI/{label}_success_rate"] = success[mask]


def _log_standing_rsi(env, log, episode_stats):
    births = episode_stats["birth_types"]
    stand = births == STANDING_RSI
    if "standing_source" in episode_stats and stand.any():
        # 末态必须完整走完专项时钟、仍在静站，并满足与普通起身相同的连续保持要求。
        duration = env.cfg.terminations.progress.params["hold_time"]
        finished = episode_stats["finished_specialist_horizon"][stand]
        success = finished & (episode_stats["hold_seconds"][stand] + 1e-6 >= duration)
        log["StandingRSI/success_rate"] = success.float()
        log["StandingRSI/ever_stable_rate"] = episode_stats["succeeded"][stand].float()
        source = episode_stats["standing_source"][stand]
        for index, label in enumerate(("quiet", "transition", "drift")):
            selected = source == index
            log[f"StandingRSI/{label}_fraction"] = selected.float()
            if selected.any():
                log[f"StandingRSI/{label}_success_rate"] = success[selected].float()


def _log_getup(env, log, episode_stats):
    assist = env._getup_assist
    log["Assist/stage"] = float(assist.stage)
    log["Assist/force_cap_n"] = float(assist.levels[assist.stage])
    if getattr(assist, "curriculum_hold", None) is not None and assist.curriculum_enabled:
        for name, value in assist.curriculum_metrics().items():
            log[f"Assist/{name}"] = float(value)
    if "post_assist_succeeded" in episode_stats:
        post_success = episode_stats["post_assist_succeeded"]
        log["Assist/post_withdraw_success_rate"] = post_success.float().mean().item()
        zero = episode_stats["assist_episode_force_n"] == 0
        if bool(zero.any()):
            log["Assist/zero_force_success_rate"] = post_success[zero].float().mean().item()

        if getattr(assist, "curriculum_hold", None) is not None:
            # 与原有零辅助成功率相同，使用正式 3 秒判据。
            for birth, label in ((REAL_RSI, "real_rsi"), (3, "fall")):
                selected = post_success[zero & (episode_stats["birth_types"] == birth)]
                if selected.numel():
                    log[f"Assist/{label}_zero_force_success"] = selected.float()

    succeeded = episode_stats["succeeded"]
    # 只对完整参考首帧统计。使用重置前的出生库 ID，避免中段 RSI 或再次摔倒改变分组。
    initial = episode_stats["birth_types"] == 0
    motion_ids = episode_stats["motion_ids"]
    for label, names in (("prone", ("139_16", "139_17", "_prone_")),
                         ("supine", ("_supine_",))):
        selected = torch.zeros_like(initial)
        for i, path in enumerate(env._getup_reference_motion_paths):
            if any(token in str(path).split("/")[-1] for token in names):
                selected |= motion_ids == i
        mask = initial & selected
        if mask.any():
            log[f"GetUp/{label}_initial/success_rate"] = succeeded[mask].float()

    first_time = episode_stats["first_success_time"]
    max_hold = episode_stats["max_hold_seconds"]
    final_hold = episode_stats["hold_seconds"]
    required_hold = float(env.cfg.terminations.progress.params["hold_time"])
    stable_end = final_hold + 1e-6 >= required_hold
    log["GetUp/success_rate"] = succeeded.float().mean().item()
    log["GetUp/max_hold_seconds"] = max_hold.mean().item()
    log["GetUp/final_hold_seconds"] = final_hold.mean().item()
    log["GetUp/stable_at_end_rate"] = stable_end.float().mean().item()
    if "walk_started" in episode_stats:
        _log_locomotion(log, episode_stats, stable_end, env.step_dt)
    if hasattr(env, "_roll_failure_bank"):
        # 同一方向有多条仰卧动作，先合并首帧样本，避免同名指标被末条动作覆盖。
        for side in ("original", "mirror"):
            mask = torch.zeros_like(initial)
            for i, path in enumerate(env._getup_reference_motion_paths):
                name = str(path).split("/")[-1]
                if "supine_roll" in name and ("mirror" in name) == (side == "mirror"):
                    mask |= initial & (motion_ids == i)
            if mask.any():
                log[f"GetUp/supine_{side}/success_rate"] = succeeded[mask].float()
    for birth_id, birth_name in GETUP_BIRTH_NAMES.items():
        selected = episode_stats["birth_types"] == birth_id
        if not bool(selected.any()):
            continue
        prefix = f"GetUp/{birth_name}"
        log[f"{prefix}/success_rate"] = succeeded[selected].float().mean().item()
        log[f"{prefix}/stable_at_end_rate"] = stable_end[selected].float().mean().item()

    if bool(succeeded.any()):
        log["GetUp/first_success_seconds"] = first_time[succeeded].mean().item()


def _log_locomotion(log, episode_stats, stable_end, step_dt):
    succeeded = episode_stats["succeeded"]
    walked = episode_stats["walk_started"]
    pushed = episode_stats["natural_push"]
    decided = episode_stats["walk_decided"]
    if decided.any():
        rate = walked[decided].float().mean().item()
        log["Locomotion/walk_assignment_rate"] = rate
        log["Locomotion/stand_assignment_rate"] = 1 - rate
        log["Push/assignment_rate"] = pushed[decided].float().mean().item()
        log["Push/actual_push_rate"] = episode_stats["push_sent"][decided].float().mean().item()
    # 分母只包含抽中推扰的回合，避免静止组掩盖行走组未实际受推的情况。
    for label, selected in (("walk", pushed & walked), ("stand", pushed & ~walked)):
        if selected.any():
            log[f"Push/{label}_sent_given_assignment"] = (
                episode_stats["push_sent"][selected].float().mean().item()
            )
    # 只统计实际完成分配的回合，保留逐回合结果供 RSL-RL 拼接后求均值。
    # 站立要求末态站稳，行走还需至少 1 秒运动且至少一半运动步跟踪达标。
    standing = decided & ~walked
    steps = episode_stats["moving_steps"]
    walk_ok = (steps * step_dt >= 1.0) & (episode_stats["tracked_steps"] * 2 >= steps)
    completed = stable_end & (~walked | walk_ok)
    if decided.any():
        log["Locomotion/success_rate"] = completed[decided].float()
    if standing.any():
        log["Locomotion/stand_success_rate"] = stable_end[standing].float()
    if walked.any():
        log["Locomotion/walk_distance"] = episode_stats["walk_distance"][walked].mean().item()
        log["Locomotion/walk_fall_rate"] = episode_stats["walk_fell"][walked].float().mean().item()
        log["Locomotion/walk_completion_rate"] = completed[walked].float()
    interrupted = episode_stats["walk_interrupted"]
    if interrupted.any():
        log["Locomotion/walk_resume_rate"] = episode_stats["walk_resumed"][interrupted].float().mean().item()
    for label, mask in (("walk", walked), ("natural_push", pushed), ("quiet", episode_stats["quiet"])):
        if mask.any():
            log[f"GetUp/{label}/success_rate"] = succeeded[mask].float().mean().item()
            log[f"GetUp/{label}/stable_at_end_rate"] = stable_end[mask].float().mean().item()
