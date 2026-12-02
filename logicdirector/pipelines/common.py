"""Shared denoising loop; adapters supply native prediction and noising rules."""

from contextlib import nullcontext
import torch
from ..attention import AttnCollector, capture_attention
from ..logic import logic_loss
from ..search import refine


@torch.no_grad()
def denoise(
    pipe,
    adapter,
    latents,
    cond,
    uncond,
    timesteps,
    shape,
    token_sets,
    props,
    cfg,
    generator,
    guided,
):
    collector = AttnCollector()
    updates = 0
    proposal_generator = generator
    if guided and cfg.search.proposal_seed is not None:
        proposal_generator = torch.Generator(device=latents.device).manual_seed(
            cfg.search.proposal_seed
        )
    with capture_attention(
        pipe.transformer, cfg.backbone, collector, cfg.search.attention_layers, guided
    ):
        with pipe.progress_bar(total=len(timesteps)) as progress:
            for i, t in enumerate(timesteps):
                active = (
                    guided
                    and cfg.search.start_step <= i < cfg.search.end_step
                    and cfg.search.inner_iterations > 0
                )
                collector.reset()
                with nullcontext() if active else collector.disabled():
                    conditional = adapter.forward(latents, t, cond)
                attention, _ = collector.aggregate()

                def unconditional(z):
                    with collector.disabled():
                        return adapter.forward(z, t, uncond)

                prediction = conditional
                if cfg.guidance_scale > 1:
                    negative = unconditional(latents)
                    prediction = negative + cfg.guidance_scale * (
                        conditional - negative
                    )
                if active:
                    if attention is None:
                        raise RuntimeError("No attention evidence was captured")

                    def evaluate(z):
                        collector.reset()
                        pred = adapter.forward(z, t, cond)
                        maps, _ = collector.aggregate()
                        if maps is None:
                            raise RuntimeError("No candidate attention was captured")
                        return pred, maps

                    score = lambda a: logic_loss(a, token_sets, shape, props, cfg.logic)
                    latents, prediction, n = refine(
                        latents,
                        prediction,
                        conditional,
                        attention,
                        evaluate=evaluate,
                        unconditional=unconditional,
                        clean_estimate=lambda z, p: adapter.clean(z, p, t, i),
                        renoise=lambda z, n: adapter.renoise(z, n, t, i),
                        score=score,
                        cfg_scale=cfg.guidance_scale,
                        budget=cfg.search,
                        generator=proposal_generator,
                    )
                    updates += n
                latents = adapter.step(latents, prediction, t, i)
                progress.update()
    return latents, updates
