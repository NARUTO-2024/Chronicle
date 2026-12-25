"""Per-optimizer-update channel metrics; callers SUM numerators across ranks."""
import math
import warnings


def summarize_update(stats, totals, grad_norm, max_grad_norm, update_id):
    result = {key: stats[key] for key in ('task_valid_groups', 'task_comparable_groups',
        'task_constant_y_groups', 'local_valid_groups', 'task_valid_tokens', 'local_valid_tokens',
        'overlap_valid_tokens', 'lambda_task_eff', 'task_channel_empty', 'local_channel_empty')}
    result.update(global_optimizer_step=int(update_id), task_empty_reason=stats.get('task_empty_reason'))
    for channel in ('task', 'local'):
        count = stats[channel + '_valid_tokens']
        if totals[channel + '_count'] != count:
            raise ValueError('Actual consumed channel tokens differ from the whole-update denominator')
        result[channel + '_loss_mean'] = totals[channel + '_loss_sum'] / count if count else 0.
        result[channel + '_clipped_token_frac'] = totals[channel + '_clipped_count'] / count if count else None
    result['weighted_task_loss'] = result['lambda_task_eff'] * result['task_loss_mean']
    result['weighted_local_loss'] = .5 * result['local_loss_mean']
    result['total_policy_loss'] = result['weighted_task_loss'] + result['weighted_local_loss']
    # HF clip_grad_norm_ returns the preclip norm; DeepSpeed exposes the
    # unscaled global norm computed before its own ZeRO gradient clipping.
    norm = float(grad_norm) if grad_norm is not None else None
    if norm is not None and not math.isfinite(norm):
        raise FloatingPointError('Nonfinite official preclip gradient norm')
    result['grad_norm_preclip'] = norm
    # Both torch.clip_grad_norm_ and the pinned DeepSpeed ZeRO-2 path
    # use max_norm / (unscaled_norm + 1e-6), clamped to at most one.
    result['grad_clip_triggered'] = (bool(max_grad_norm and max_grad_norm > 0 and norm + 1e-6 > max_grad_norm)
                                     if norm is not None else None)
    result['grad_clip_epsilon'] = 1e-6
    result['grad_norm_source'] = 'trainer_unscaled_preclip_global_norm' if norm is not None else 'backend_did_not_report'
    if stats['task_valid_groups'] == 1:
        warnings.warn('task_valid_groups=1: terminal coefficient is reduced by G_valid/G_min', RuntimeWarning)
        result['warning'] = 'single_valid_terminal_group'
    return result
