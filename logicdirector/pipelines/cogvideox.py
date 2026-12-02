"""CogVideoX-2B adapter: joint attention and native diffusion parameterization."""

import torch
from diffusers import CogVideoXPipeline, CogVideoXDPMScheduler
from ..attention import align_tokens
from ..search import diffusion_clean
from .common import denoise


class CogVideoXAdapter:
    def __init__(self, pipe, cfg):
        self.pipe, self.cfg = pipe, cfg
        self.rotary = None
        self.previous_clean = None

    def forward(self, z, t, embeds):
        p = self.pipe
        z = p.scheduler.scale_model_input(z, t).to(p.transformer.dtype)
        return p.transformer(
            hidden_states=z,
            encoder_hidden_states=embeds.repeat(z.shape[0], 1, 1),
            timestep=t.expand(z.shape[0]),
            image_rotary_emb=self.rotary,
            return_dict=False,
        )[0].float()

    def clean(self, z, pred, t, index):
        s = self.pipe.scheduler
        return diffusion_clean(
            z, pred, s.alphas_cumprod[t.long()], s.config.prediction_type
        )

    def renoise(self, z, noise, t, index):
        return self.pipe.scheduler.add_noise(z, noise, t.expand(z.shape[0])).to(
            self.pipe.transformer.dtype
        )

    def step(self, z, pred, t, index):
        scheduler = self.pipe.scheduler
        if isinstance(scheduler, CogVideoXDPMScheduler):
            z, self.previous_clean = scheduler.step(
                pred,
                self.previous_clean,
                t,
                scheduler.timesteps[index - 1] if index else None,
                z,
                return_dict=False,
            )
        else:
            z = scheduler.step(pred, t, z, return_dict=False)[0]
        return z.to(self.pipe.transformer.dtype)


@torch.no_grad()
def generate(pipe, prompt, props, cfg, generator, guided=True, negative_prompt=""):
    device = pipe._execution_device
    # These are also used by native pipeline helpers/properties.
    pipe._guidance_scale = cfg.guidance_scale
    pipe._attention_kwargs = None
    pipe._interrupt = False
    cond, uncond = pipe.encode_prompt(
        prompt=prompt,
        negative_prompt=negative_prompt,
        do_classifier_free_guidance=cfg.guidance_scale > 1,
        max_sequence_length=cfg.max_sequence_length,
        device=device,
    )
    pipe.scheduler.set_timesteps(cfg.steps, device=device)
    latents = pipe.prepare_latents(
        1,
        pipe.transformer.config.in_channels,
        cfg.num_frames,
        cfg.height,
        cfg.width,
        cond.dtype,
        device,
        generator,
    )
    patch = pipe.transformer.config.patch_size
    frames = latents.shape[1]
    height = latents.shape[-2] // patch
    width = latents.shape[-1] // patch
    adapter = CogVideoXAdapter(pipe, cfg)
    if pipe.transformer.config.use_rotary_positional_embeddings:
        adapter.rotary = pipe._prepare_rotary_positional_embeddings(
            cfg.height, cfg.width, frames, device
        )
    tokens = (
        align_tokens(pipe.tokenizer, prompt, props, cfg.max_sequence_length)
        if guided
        else {}
    )
    latents, updates = denoise(
        pipe,
        adapter,
        latents,
        cond,
        uncond,
        pipe.scheduler.timesteps,
        (frames, height, width),
        tokens,
        props,
        cfg,
        generator,
        guided,
    )
    video = pipe.decode_latents(latents)
    if video.shape[2] < cfg.num_frames:
        raise RuntimeError("Decoder returned fewer frames than requested")
    video = video[:, :, : cfg.num_frames]
    video = pipe.video_processor.postprocess_video(video=video, output_type="np")
    pipe.maybe_free_model_hooks()
    return video[0], updates


def load_pipeline(cfg, device):
    return CogVideoXPipeline.from_pretrained(
        cfg.model_id, torch_dtype=getattr(torch, cfg.dtype)
    ).to(device)
