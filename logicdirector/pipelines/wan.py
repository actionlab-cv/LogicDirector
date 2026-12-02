"""Wan2.1-1.3B adapter: explicit cross-attention and flow-matching inversion."""

import torch
from diffusers import WanPipeline, AutoencoderKLWan, UniPCMultistepScheduler
from diffusers.pipelines.wan.pipeline_wan import prompt_clean
from ..attention import align_tokens
from .common import denoise


class WanAdapter:
    def __init__(self, pipe, cfg):
        self.pipe, self.cfg = pipe, cfg

    def forward(self, z, t, embeds):
        return self.pipe.transformer(
            hidden_states=z.to(self.pipe.transformer.dtype),
            encoder_hidden_states=embeds.repeat(z.shape[0], 1, 1),
            timestep=t.expand(z.shape[0]),
            return_dict=False,
        )[0]

    def sigma(self, index, z):
        return self.pipe.scheduler.sigmas[index].to(device=z.device, dtype=z.dtype)

    def clean(self, z, pred, t, index):
        return z - self.sigma(index, z) * pred

    def renoise(self, z, noise, t, index):
        sigma = self.sigma(index, z)
        return ((1 - sigma) * z + sigma * noise).to(self.pipe.transformer.dtype)

    def step(self, z, pred, t, index):
        return self.pipe.scheduler.step(pred, t, z, return_dict=False)[0]


@torch.no_grad()
def generate(pipe, prompt, props, cfg, generator, guided=True, negative_prompt=""):
    device = pipe._execution_device
    prompt = prompt_clean(prompt)
    pipe._guidance_scale = cfg.guidance_scale
    pipe._attention_kwargs = None
    pipe._interrupt = False
    cond, uncond = pipe.encode_prompt(
        prompt=prompt,
        negative_prompt=negative_prompt,
        do_classifier_free_guidance=cfg.guidance_scale > 1,
        max_sequence_length=cfg.max_sequence_length,
        device=device,
        dtype=pipe.transformer.dtype,
    )
    pipe.scheduler.set_timesteps(cfg.steps, device=device)
    latents = pipe.prepare_latents(
        1,
        pipe.transformer.config.in_channels,
        cfg.height,
        cfg.width,
        cfg.num_frames,
        torch.float32,
        device,
        generator,
    )
    patch = pipe.transformer.config.patch_size
    shape = (
        latents.shape[2] // patch[0],
        latents.shape[3] // patch[1],
        latents.shape[4] // patch[2],
    )
    if patch[0] != 1:
        raise ValueError("This adapter supports Wan2.1 temporal patch size 1")
    tokens = (
        align_tokens(pipe.tokenizer, prompt, props, cfg.max_sequence_length)
        if guided
        else {}
    )
    latents, updates = denoise(
        pipe,
        WanAdapter(pipe, cfg),
        latents,
        cond,
        uncond,
        pipe.scheduler.timesteps,
        shape,
        tokens,
        props,
        cfg,
        generator,
        guided,
    )
    latents = latents.to(pipe.vae.dtype)
    mean = torch.as_tensor(
        pipe.vae.config.latents_mean, device=device, dtype=latents.dtype
    ).view(1, -1, 1, 1, 1)
    std = torch.as_tensor(
        pipe.vae.config.latents_std, device=device, dtype=latents.dtype
    ).view(1, -1, 1, 1, 1)
    video = pipe.vae.decode(latents * std + mean, return_dict=False)[0]
    video = pipe.video_processor.postprocess_video(video=video, output_type="np")
    pipe.maybe_free_model_hooks()
    return video[0], updates


def load_pipeline(cfg, device):
    vae = AutoencoderKLWan.from_pretrained(
        cfg.model_id, subfolder="vae", torch_dtype=torch.float32
    )
    pipe = WanPipeline.from_pretrained(
        cfg.model_id, vae=vae, torch_dtype=getattr(torch, cfg.dtype)
    ).to(device)
    pipe.scheduler = UniPCMultistepScheduler(
        prediction_type="flow_prediction",
        use_flow_sigmas=True,
        num_train_timesteps=1000,
        flow_shift=cfg.flow_shift,
    )
    return pipe
