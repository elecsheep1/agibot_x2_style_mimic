"""完整保留训练指标，仅压缩终端的迭代摘要。"""
from contextlib import redirect_stdout
from io import StringIO
from functools import wraps
import math

CONSOLE_KEYS = {
    "Run name", "Steps per second", "Mean reward", "Mean episode length",
    "Mean action std", "Mean value loss", "Iteration time", "Time elapsed", "ETA",
    "Mean amp/policy_score loss", "Mean amp/reference_score loss",
    "Mean amp/task_scaled loss", "Mean amp/style_scaled loss",
    "Mean walk/command_vx loss", "Mean walk/actual_vx loss",
    "GetUp/success_rate", "GetUp/stable_at_end_rate", "Assist/stage",
    "Push/active", "Push/level", "Push/recovery_rate",
    "Mean amp/regularization loss",
    *(f"Mean moe/{key} loss" for key in (
        "gate_loss", "recovery_gate", "standing_gate", "walk_gate", "balance_gate",
    )),
    "Locomotion/success_rate",
    "Push/stand_recovery_rate", "Push/walk_recovery_rate",
    "Assist/zero_force_success_rate",
    *(f"GetUp/{birth}/success_rate" for birth in (
        "reference_initial", "perturbed_initial", "reference_rsi",
        "simulated_fall", "pre_entrapment", "roll_failure_rsi", "real_rsi",
    )),
}

LOSS_TAGS = {
    'balance/valid_amp_fraction': 'Balance/valid_amp_fraction',
    'balance/return_rate': 'Balance/return_rate',
    'balance/fall_rate': 'Balance/fall_rate',
    'balance/mean_duration_s': 'Balance/mean_duration_s',
    'symmetry': 'Summary/Action/mirror_mse',
    'amp/policy_score': 'Summary/AMP/policy_score',
    'amp/reference_score': 'Summary/AMP/reference_score',
    'amp/style_raw': 'Summary/Reward/style_raw',
    'amp/style_scaled': 'Summary/Reward/style_per_step',
    'amp/task_scaled': 'Summary/Reward/task_per_step',
    'amp/regularization': 'Summary/Reward/regularization_per_step',
    'amp/style_weight': 'Summary/AMP/style_weight',
    'amp/discriminator_updates': 'Summary/AMP/discriminator_updates',
}
EPISODE_TAGS = {
    'GetUp/success_rate': 'Summary/GetUp/success_rate',
    'GetUp/stable_at_end_rate': 'Summary/GetUp/stable_at_end_rate',
    'GetUp/final_hold_seconds': 'Summary/GetUp/final_hold_seconds',
    'Assist/stage': 'Summary/Assist/stage',
    'Assist/force_cap_n': 'Summary/Assist/force_cap_n',
    'Push/active': 'Summary/Push/active',
    'Push/level': 'Summary/Push/level',
    'Push/gate_success_rate': 'Summary/Push/gate_success_rate',
    'Push/gate_stable_rate': 'Summary/Push/gate_stable_rate',
    'Push/eligible_episode_count': 'Summary/Push/eligible_episode_count',
    'Push/standing_birth_fraction': 'Summary/Push/standing_birth_fraction',
    'Push/total_pushes': 'Summary/Push/total_pushes',
    'Push/delta_v_max': 'Summary/Push/delta_v_max',
    'Push/recovery_rate': 'Summary/Push/recovery_rate',
    'Push/balance_entry_rate': 'Summary/Push/balance_entry_rate',
    **{f'Push/{d}_recovery_rate': f'Summary/Push/{d}_recovery_rate'
       for d in ('forward', 'left', 'backward', 'right')},
}


class ActionMetrics:
    """Reduce over all environments, controls and joints in one rollout."""

    def __init__(self):
        self.steps = []

    def record(self, raw, excess):
        import torch
        magnitude = raw.detach().abs()
        over = excess.detach().abs()
        self.steps.append(torch.stack((
            magnitude.mean(), magnitude.amax(), (over > 0).float().mean(), over.mean(),
        )))

    def flush(self):
        if not self.steps:
            return {}
        import torch
        samples = torch.stack(self.steps)
        self.steps.clear()
        values = samples.mean(0)
        values[1] = samples[:, 1].amax()
        # Excess is radians averaged over all commands, including legal ones.
        return dict(zip(("raw_abs_mean", "raw_abs_max", "target_limit_fraction",
                         "target_limit_excess"), values.tolist()))


def include_sparse_metrics(records):
    """RSL-RL 只遍历第一步的键。空张量参加拼接但不改变有效样本均值。"""
    if not records:
        return
    import torch
    first = dict(records[0])
    missing = set().union(*(row.keys() for row in records)) - first.keys()
    for key in sorted(missing):
        first[key] = torch.empty(0)
    records[0] = first


def task_success_summary(records, losses):
    """返回本轮各任务成功率和分母。回合按个数加权，无样本时不写零。"""
    import torch
    count = int(losses.get("balance/completed", 0))
    result = {"Balance": (losses.get("balance/return_rate") if count else None, count)}
    for label, key in (
        ("ProneInitial", "GetUp/prone_initial/success_rate"),
        ("SupineInitial", "GetUp/supine_initial/success_rate"),
        ("Walk", "Locomotion/walk_completion_rate"),
        ("Standing", "Locomotion/stand_success_rate"),
        ("StandingRSI", "StandingRSI/success_rate"),
        ("WalkRSI", "WalkRSI/success_rate"),
    ):
        rows = [torch.as_tensor(row[key]).reshape(-1) for row in records if key in row]
        count = sum(row.numel() for row in rows)
        rate = torch.cat(rows).float().mean().item() if count else None
        result[label] = (rate, count)
    return result


def install_goal_tensorboard_summary(runner):
    """Add concise aliases using the existing writer, without changing optimization."""
    logger = runner.logger
    if getattr(logger, '_goal_summary_installed', False):
        return
    original = logger.log
    metrics = ActionMetrics()
    env = getattr(runner.alg, "_getup_env", None)
    if env is not None and "balance_impact" in getattr(getattr(env, "reward_manager", None), "active_terms", ()):
        from .protection_metrics import ProtectionMetrics
        env._protection_monitor = ProtectionMetrics(env)
    if env is not None and "joint_pos" in env.action_manager.active_terms:
        term = env.action_manager.get_term("joint_pos")
        if hasattr(term, "action_metrics"):
            term.action_metrics = metrics

    @wraps(original)
    def log_with_summary(*args, **kwargs):
        # RSL-RL invokes Logger.log with keywords. Preserve positional callers too.
        import inspect
        values = inspect.signature(original).bind(*args, **kwargs).arguments
        action_values = metrics.flush()
        protection = getattr(env, "_protection_monitor", None)
        protection_values = protection.flush() if protection is not None else {}
        summary = {}
        if getattr(runner.alg, "multi_head", False):
            summary = task_success_summary(logger.ep_extras, values["loss_dict"])
        writer = logger.writer
        if writer is not None:
            it = values['it']
            losses = values['loss_dict']
            def write(tag, value):
                number = float(value)
                if math.isfinite(number):
                    writer.add_scalar(tag, number, it)
            for label, (rate, count) in summary.items():
                write(f"Summary/{label}/completed", count)
                if rate is not None:
                    write(f"Summary/{label}/success_rate", rate)
            for key, value in protection_values.items():
                write(key, value)
            for key, value in action_values.items():
                write("Action/" + key, value)
            for key, value in losses.items():
                if key.startswith("moe/"):
                    write("MoE/" + key[4:], value)
            for key, tag in LOSS_TAGS.items():
                if key in losses:
                    write(tag, losses[key])
            # Missing episode types are omitted, never reported as zero successes.
            for key, tag in EPISODE_TAGS.items():
                samples = []
                for info in logger.ep_extras:
                    if key in info:
                        value = info[key]
                        samples.append(float(value.float().mean()) if hasattr(value, 'float') else float(value))
                if samples:
                    write(tag, sum(samples) / len(samples))
            for key, value in getattr(runner.alg, 'tensorboard_metrics', {}).items():
                write('Summary/Goal/' + key, value)
            task = losses.get('amp/task_scaled')
            style = losses.get('amp/style_scaled')
            reg = losses.get('amp/regularization')
            if task is not None and style is not None:
                total = float(task) + float(style)
                if total > 1e-12:
                    write('Summary/Reward/style_share_positive', float(style) / total)
                if float(style) > 1e-12:
                    write('Summary/Reward/task_to_style_ratio', float(task) / float(style))
                if reg is not None:
                    write('Summary/Reward/total_per_step', total + float(reg))
        if not getattr(runner.alg, "multi_head", False):
            return original(*args, **kwargs)

        # RSL-RL 同一函数先写日志再打印，过滤最终文本，不删减 loss_dict 或 ep_extras。
        include_sparse_metrics(logger.ep_extras)
        output = StringIO()
        with redirect_stdout(output):
            result = original(*args, **kwargs)
        printed = False
        for line in output.getvalue().splitlines():
            key = line.strip().partition(":")[0]
            if key == "Mean action std" and not printed:
                for label, (rate, count) in summary.items():
                    value = f"{rate:.4f}" if rate is not None else "N/A"
                    print(f"{label + '/success_rate':>39}: {value} (n={count})")
                printed = True
            if (key in CONSOLE_KEYS or key.startswith("Episode_Reward/")
                    or "Learning iteration" in line or ":" not in line):
                if line.strip():
                    print(line)
        return result

    logger.log = log_with_summary
    logger._goal_summary_installed = True
