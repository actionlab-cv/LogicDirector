"""Product fuzzy logic over attention-derived predicates.

Temporal operators consume raw frame activations alpha; only the existence
term applies sigmoid calibration. AFTER(p,q) scores q before p.
"""

import torch
from .config import LogicConfig


def frame_scores(maps, topk_ratio=0.05):
    """Top-k spatial mean, maps [B,F,H,W] -> alpha [B,F]."""
    if not 0 < topk_ratio <= 1:
        raise ValueError("topk_ratio must be in (0,1]")
    flat = maps.flatten(-2)
    k = max(1, round(topk_ratio * flat.shape[-1]))
    return flat.topk(k, dim=-1).values.mean(-1)


def existence_loss(alpha, threshold, scale=100.0, eps=1e-6):
    """-log(1-prod_t(1-sigmoid(scale*(alpha-threshold))))."""
    p = torch.sigmoid(scale * (alpha - threshold)).clamp(max=1 - eps)
    score = -torch.expm1(torch.log1p(-p).sum(-1))
    return -score.clamp_min(eps).log()


def _normalize_per_frame(maps, eps):
    low = maps.amin(dim=(-2, -1), keepdim=True)
    high = maps.amax(dim=(-2, -1), keepdim=True)
    return (maps - low) / (high - low + eps)


def binding_loss(action_map, entity_maps, eps=1e-6, *, normalize=True):
    """Average -log fuzzy implication over participants and space-time."""
    if not entity_maps:
        raise ValueError("Action must have a bound entity")
    if normalize:
        action_map = _normalize_per_frame(action_map, eps)
        entity_maps = [_normalize_per_frame(e, eps) for e in entity_maps]
    return torch.stack(
        [
            -(1 - action_map * (1 - e)).clamp_min(eps).log().flatten(1).mean(-1)
            for e in entity_maps
        ]
    ).mean(0)


def temporal_loss(relation, p, q, cfg=None):
    """Temporal objectives, one loss per sample.

    AFTER and THEN enforce their configured separation and penalize all pairs
    outside the valid region. BEFORE uses a one-frame strict ordering.
    """
    cfg = cfg or LogicConfig()
    eps = cfg.eps
    if p.ndim != 2 or p.shape != q.shape:
        raise ValueError("Temporal inputs must be matching [B,F] tensors")
    if relation == "until":
        occurrence = -torch.expm1(torch.log1p(-q.clamp(0, 1 - eps)).cumsum(-1))
        frames = p.shape[-1]
        hold_occurrence, stop_occurrence = occurrence, occurrence
        gap = min(cfg.until_gap_allowance, frames)
        delay = min(cfg.until_stop_delay, frames)
        if gap:
            hold_occurrence = torch.cat(
                (occurrence[:, gap:], torch.ones_like(occurrence[:, :gap])), dim=-1
            )
        if delay:
            stop_occurrence = torch.cat(
                (
                    torch.zeros_like(occurrence[:, :delay]),
                    occurrence[:, : frames - delay],
                ),
                dim=-1,
            )
        pre = 1 - hold_occurrence
        hold = -(pre * p.clamp_min(eps).log()).sum(-1)
        stop = -(stop_occurrence * torch.log1p(-p.clamp(max=1 - eps))).sum(-1)
        if cfg.until_phase_normalize:
            hold = hold / (pre.sum(-1) + eps)
            stop = stop / (stop_occurrence.sum(-1) + eps)
        else:
            hold, stop = hold / frames, stop / frames
        loss = cfg.until_hold_weight * hold + cfg.until_stop_weight * stop
        early_steps = min(cfg.until_min_hold_steps, frames)
        if cfg.until_early_weight and early_steps:
            early = -torch.log1p(-q[:, :early_steps].clamp(0, 1 - eps)).mean(-1)
            loss = loss + cfg.until_early_weight * early
        return loss
    if relation == "after":
        p, q = q, p
        min_gap = cfg.after_gap
    elif relation == "then":
        min_gap = cfg.then_gap
    elif relation == "before":
        min_gap = 1
    else:
        raise ValueError(f"Unsupported temporal relation {relation}")
    t = torch.arange(p.shape[-1], device=p.device)
    dt = t[None, :] - t[:, None]
    valid = dt >= min_gap
    pair = (p[:, :, None] * q[:, None, :]).clamp(0, 1 - eps)
    log_not = torch.log1p(-pair)
    occurrence = -torch.expm1((log_not * valid).sum((-1, -2)))
    reverse = -(log_not * ~valid).sum((-1, -2))
    return -occurrence.clamp_min(eps).log() + reverse


def predicate_maps(attention, token_sets, shape, aggregation="mean"):
    """Average layers (collector) and heads, then aggregate each label's tokens."""
    frames, height, width = shape
    if attention.shape[2] != frames * height * width:
        raise ValueError("Attention tokens do not match latent grid")
    base = attention.float().mean(1)
    result = {}
    for label, ids in token_sets.items():
        if not ids or min(ids) < 0 or max(ids) >= base.shape[-1]:
            raise ValueError(f"Unaligned predicate: {label}")
        pooled = base[:, :, ids]
        pooled = pooled.mean(-1) if aggregation == "mean" else pooled.sum(-1)
        result[label] = pooled.reshape(base.shape[0], frames, height, width)
    return result


def logic_loss(attention, token_sets, shape, propositions, cfg):
    """Weighted mean predicate, action and relation losses, one score per sample."""
    maps = predicate_maps(attention, token_sets, shape, cfg.token_aggregation)
    actions = propositions["Implication"]
    labels = set(propositions["Existence"]) | set(actions)
    existence = torch.stack(
        [
            existence_loss(
                frame_scores(maps[c], cfg.topk_ratio),
                cfg.action_threshold if c in actions else cfg.entity_threshold,
                cfg.sigmoid_scale,
                cfg.eps,
            )
            for c in sorted(labels)
        ]
    ).mean(0)
    binding = torch.stack(
        [
            binding_loss(
                maps[a], [maps[e] for e in es], cfg.eps, normalize=cfg.binding_normalize
            )
            for a, es in actions.items()
        ]
    ).mean(0)
    relations = [
        temporal_loss(
            rel,
            frame_scores(maps[p], cfg.temporal_topk()),
            frame_scores(maps[q], cfg.temporal_topk()),
            cfg,
        )
        for rel, (p, q) in propositions["Temporal_Relation"].items()
    ]
    temporal = torch.stack(relations).mean(0)
    relation = next(iter(propositions["Temporal_Relation"]))
    w_exist, w_bind, w_temp = cfg.weights(relation)
    return w_exist * existence + w_bind * binding + w_temp * temporal
