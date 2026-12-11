import math
from collections.abc import Callable
from typing import Any

import torch


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (values * mask).sum() / torch.clamp(mask.sum(), min=1.0)


def compute_star_policy_loss(
    *,
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str,
    config: Any,
    ref_log_prob: torch.Tensor | None,
    teacher_topk_log_probs: torch.Tensor | None,
    student_topk_log_probs: torch.Tensor | None,
    current_global_step: int | None,
    rollout_is_weights: torch.Tensor | None,
    aggregate_loss: Callable[..., torch.Tensor],
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute the sampled reverse-KL backbone and the STAR teacher path."""
    if ref_log_prob is None:
        raise ValueError("STAR requires ref_log_prob from the teacher model.")
    if teacher_topk_log_probs is None or student_topk_log_probs is None:
        raise ValueError("STAR requires teacher and student log probabilities on the teacher top-k support.")
    if rollout_is_weights is not None:
        raise ValueError("STAR expects on-policy rollouts without rollout correction weights.")
    expected_shape = log_prob.shape
    for name, tensor in (
        ("old_log_prob", old_log_prob),
        ("ref_log_prob", ref_log_prob),
        ("response_mask", response_mask),
    ):
        if tensor.shape != expected_shape:
            raise ValueError(f"{name} shape {tensor.shape} does not match log_prob shape {expected_shape}.")
    if teacher_topk_log_probs.shape != student_topk_log_probs.shape:
        raise ValueError("Teacher and student top-k log-probability tensors must have identical shapes.")
    if teacher_topk_log_probs.shape[:2] != expected_shape:
        raise ValueError("Top-k log-probability tensors must align with the response-token dimensions.")

    mask = response_mask.to(dtype=log_prob.dtype)
    old_log_prob = old_log_prob.detach()
    teacher_log_prob = ref_log_prob.detach()

    ratio = torch.exp(log_prob - old_log_prob)
    clip_low = float(config.get("clip_ratio_low", config.get("clip_ratio", 0.2)))
    clip_high = float(config.get("clip_ratio_high", config.get("clip_ratio", 0.2)))
    teacher_advantage = (teacher_log_prob - old_log_prob).detach()
    base_unclipped = -teacher_advantage * ratio
    base_clipped = -teacher_advantage * torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
    base_per_token = torch.maximum(base_unclipped, base_clipped)

    eps = 1e-8
    student_prob = student_topk_log_probs.exp()
    teacher_prob = teacher_topk_log_probs.detach().exp()
    student_mass = torch.clamp(student_prob.sum(dim=-1), min=eps)
    teacher_mass = torch.clamp(teacher_prob.sum(dim=-1), min=eps)
    student_conditional = student_prob / student_mass.unsqueeze(-1)
    teacher_conditional = teacher_prob / teacher_mass.unsqueeze(-1)

    support_per_token = -torch.log(student_mass)
    allocation_per_token = (
        teacher_conditional
        * (torch.log(teacher_conditional + eps) - torch.log(student_conditional + eps))
    ).sum(dim=-1)

    support_gradient = -student_conditional * (1.0 - student_mass).unsqueeze(-1)
    allocation_gradient = student_conditional - teacher_conditional
    norm_product = torch.linalg.vector_norm(support_gradient, dim=-1) * torch.linalg.vector_norm(
        allocation_gradient, dim=-1
    )
    cosine = (support_gradient * allocation_gradient).sum(dim=-1) / (norm_product + eps)

    conflict_lambda = float(config.get("star_conflict_lambda", 0.5))
    raw_weight = 1.0 - conflict_lambda * cosine
    weight = (raw_weight / torch.clamp(_masked_mean(raw_weight, mask).detach(), min=eps)).detach()

    total_steps = max(1, int(config.get("star_progress_total_steps", 174)))
    step = int(current_global_step or 1)
    progress = min(max((step - 1.0) / max(total_steps - 1.0, 1.0), 0.0), 1.0)
    allocation_coefficient = 0.5 * (1.0 - math.cos(math.pi * progress))
    star_per_token = support_per_token + allocation_coefficient * weight * allocation_per_token

    aggregate_kwargs = config.global_batch_info
    base_loss = aggregate_loss(
        loss_mat=base_per_token,
        loss_mask=mask,
        loss_agg_mode=loss_agg_mode,
        **aggregate_kwargs,
    )
    star_loss = aggregate_loss(
        loss_mat=star_per_token,
        loss_mask=mask,
        loss_agg_mode=loss_agg_mode,
        **aggregate_kwargs,
    )
    total_loss = base_loss + star_loss

    clip_fraction = _masked_mean(
        ((ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)).to(mask.dtype),
        mask,
    )
    metrics = {
        "actor/rev_kl": _masked_mean(old_log_prob - teacher_log_prob, mask).detach().item(),
        "actor/pg_clipfrac": clip_fraction.detach().item(),
        "actor/ppo_kl": _masked_mean(log_prob - old_log_prob, mask).detach().item(),
        "actor/star_loss": star_loss.detach().item(),
        "actor/star_progress": float(progress),
        "actor/star_allocation_coefficient": float(allocation_coefficient),
        "actor/star_weight_mean": _masked_mean(weight, mask).detach().item(),
        "actor/star_conflict_rate": _masked_mean((cosine < 0.0).to(mask.dtype), mask).detach().item(),
        "actor/star_support_mass_mean": _masked_mean(student_mass, mask).detach().item(),
        "actor/star_support_loss_mean": _masked_mean(support_per_token, mask).detach().item(),
        "actor/star_allocation_loss_mean": _masked_mean(allocation_per_token, mask).detach().item(),
    }
    return total_loss, metrics
