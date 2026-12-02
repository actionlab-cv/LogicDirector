"""Paper Section 3.3: gradient-free re-noising and iterative candidate selection."""

import torch


def diffusion_clean(latents, prediction, alpha, prediction_type):
    """Pure clean estimate; never advances the stateful diffusion scheduler."""
    alpha = torch.as_tensor(alpha, device=latents.device, dtype=latents.dtype)
    if prediction_type == "epsilon":
        return (latents - (1 - alpha).sqrt() * prediction) / alpha.sqrt()
    if prediction_type == "v_prediction":
        return alpha.sqrt() * latents - (1 - alpha).sqrt() * prediction
    if prediction_type == "sample":
        return prediction
    raise ValueError(f"Unsupported diffusion prediction type: {prediction_type}")


def refine(
    latents,
    prediction,
    conditional,
    attention,
    *,
    evaluate,
    unconditional,
    clean_estimate,
    renoise,
    score,
    cfg_scale,
    budget,
    generator,
):
    """Score all proposals conditionally; compute unconditional CFG for winner only.

    Includes the original latent in the candidate set. Ties retain it. Every
    proposal is evaluated at the same timestep, without scheduler.step calls.
    """
    best_loss = score(attention)[0]
    updates = 0
    for _ in range(budget.inner_iterations):
        clean = clean_estimate(latents, prediction)
        expanded = clean.repeat(budget.num_proposals, 1, 1, 1, 1)
        noise = torch.randn(
            expanded.shape,
            device=expanded.device,
            dtype=expanded.dtype,
            generator=generator,
        )
        candidates = renoise(expanded, noise)
        candidate_cond, candidate_attention = evaluate(candidates)
        losses = score(candidate_attention)
        if not torch.isfinite(losses).all() or not torch.isfinite(best_loss):
            raise RuntimeError("Nonfinite logic loss")
        value, index = losses.min(0)
        if value < best_loss:
            idx = int(index)
            latents = candidates[idx : idx + 1]
            conditional = candidate_cond[idx : idx + 1]
            if cfg_scale > 1:
                uncond = unconditional(latents)
                prediction = uncond + cfg_scale * (conditional - uncond)
            else:
                prediction = conditional
            best_loss = value
            updates += 1
    return latents, prediction, updates
