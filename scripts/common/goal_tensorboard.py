"""Compact TensorBoard-only dashboard; leave RSL-RL console output and old tags intact."""
from functools import wraps
import math

LOSS_TAGS = {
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


def install_goal_tensorboard_summary(runner):
    """Add concise aliases using the existing writer, without changing optimization."""
    logger = runner.logger
    if getattr(logger, '_goal_summary_installed', False):
        return
    original = logger.log

    @wraps(original)
    def log_with_summary(*args, **kwargs):
        # RSL-RL invokes Logger.log with keywords. Preserve positional callers too.
        import inspect
        values = inspect.signature(original).bind(*args, **kwargs).arguments
        writer = logger.writer
        if writer is not None:
            it = values['it']
            losses = values['loss_dict']
            def write(tag, value):
                number = float(value)
                if math.isfinite(number):
                    writer.add_scalar(tag, number, it)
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
        return original(*args, **kwargs)

    logger.log = log_with_summary
    logger._goal_summary_installed = True
