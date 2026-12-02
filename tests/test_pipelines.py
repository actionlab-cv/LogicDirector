"""Exercise actual Diffusers transformers/schedulers with tiny random weights.

No pretrained checkpoints or network. These validate integration, not quality.
"""

from types import MethodType
import torch
import pytest
from diffusers import (
    CogVideoXPipeline,
    CogVideoXTransformer3DModel,
    AutoencoderKLCogVideoX,
    CogVideoXDDIMScheduler,
    WanPipeline,
    WanTransformer3DModel,
    AutoencoderKLWan,
    UniPCMultistepScheduler,
)
from logicdirector.config import GenerationConfig
from logicdirector.pipelines import cogvideox, wan

PROPS = {
    "Existence": ["frog"],
    "Implication": {"jumps": ["frog"], "lands": ["frog"]},
    "Temporal_Relation": {"before": ["jumps", "lands"]},
}


class TinyTokenizer:
    all_special_ids = [0, 1]

    def __call__(self, text, **kw):
        return {
            "input_ids": [0, 4, 5, 6, 1, 0, 0, 0],
            "offset_mapping": [
                (0, 0),
                (0, 4),
                (5, 10),
                (11, 16),
                (0, 0),
                (0, 0),
                (0, 0),
                (0, 0),
            ],
        }


def fixture(backbone):
    torch.manual_seed(10)
    cfg = GenerationConfig(
        backbone=backbone,
        height=16,
        width=16,
        num_frames=5,
        steps=2,
        dtype="float32",
        max_sequence_length=8,
    )
    cfg.search.inner_iterations = 1
    cfg.search.end_step = 1
    if backbone == "cogvideox":
        transformer = CogVideoXTransformer3DModel(
            num_attention_heads=2,
            attention_head_dim=8,
            in_channels=4,
            out_channels=4,
            text_embed_dim=16,
            time_embed_dim=16,
            num_layers=1,
            sample_height=2,
            sample_width=2,
            sample_frames=5,
            max_text_seq_length=8,
        )
        vae = AutoencoderKLCogVideoX(
            block_out_channels=(8, 8, 8, 8),
            latent_channels=4,
            layers_per_block=1,
            norm_num_groups=4,
        )
        pipe = CogVideoXPipeline(
            vae=vae,
            text_encoder=None,
            tokenizer=None,
            transformer=transformer,
            scheduler=CogVideoXDDIMScheduler(),
        )
    else:
        transformer = WanTransformer3DModel(
            num_attention_heads=2,
            attention_head_dim=8,
            in_channels=4,
            out_channels=4,
            text_dim=16,
            freq_dim=16,
            ffn_dim=32,
            num_layers=1,
        )
        vae = AutoencoderKLWan(
            base_dim=8,
            z_dim=4,
            dim_mult=[1, 1, 1, 1],
            num_res_blocks=1,
            latents_mean=[0.0] * 4,
            latents_std=[1.0] * 4,
        )
        pipe = WanPipeline(
            vae=vae,
            text_encoder=None,
            tokenizer=None,
            transformer=transformer,
            scheduler=UniPCMultistepScheduler(
                prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=8.0
            ),
        )
    embeddings = torch.randn(1, 8, 16)

    def encode(self, *args, **kwargs):
        return embeddings, torch.zeros_like(embeddings)

    pipe.encode_prompt = MethodType(encode, pipe)
    pipe.tokenizer = TinyTokenizer()
    pipe.set_progress_bar_config(disable=True)
    return pipe, cfg


@pytest.mark.parametrize("backbone", ["cogvideox", "wan"])
@pytest.mark.parametrize("relation", [None, "before", "after", "then", "until"])
def test_full_adapter_with_real_tiny_models(backbone, relation):
    guided = relation is not None
    props = {**PROPS, "Temporal_Relation": {relation or "before": ["jumps", "lands"]}}
    pipe, cfg = fixture(backbone)
    processors = [id(v) for v in pipe.transformer.attn_processors.values()]
    module = cogvideox if backbone == "cogvideox" else wan
    video, updates = module.generate(
        pipe, "frog jumps lands", props, cfg, torch.Generator().manual_seed(42), guided
    )
    assert video.shape == (5, 16, 16, 3)
    assert torch.isfinite(torch.from_numpy(video)).all()
    assert [id(v) for v in pipe.transformer.attn_processors.values()] == processors
    if not guided:
        assert updates == 0


@pytest.mark.parametrize("backbone", ["cogvideox", "wan"])
@pytest.mark.parametrize("relation", ["after", "then", "until"])
def test_temporal_controls_with_real_tiny_models(backbone, relation):
    pipe, cfg = fixture(backbone)
    cfg.logic.after_gap = 1
    cfg.logic.then_gap = 1
    cfg.logic.temporal_topk_ratio = 0.75
    cfg.logic.until_phase_normalize = True
    cfg.search.num_proposals = 2
    props = {**PROPS, "Temporal_Relation": {relation: ["jumps", "lands"]}}
    module = cogvideox if backbone == "cogvideox" else wan
    video, updates = module.generate(
        pipe, "frog jumps lands", props, cfg, torch.Generator().manual_seed(42), True
    )
    assert video.shape == (5, 16, 16, 3)
    assert torch.isfinite(torch.from_numpy(video)).all()
    assert 0 <= updates <= cfg.search.inner_iterations


@pytest.mark.parametrize("backbone", ["cogvideox", "wan"])
def test_vanilla_latents_match_native_pipeline(backbone):
    pipe, cfg = fixture(backbone)
    module = cogvideox if backbone == "cogvideox" else wan
    # Capture the latents delivered to the real decoder while preserving its output.
    captured = []
    if backbone == "cogvideox":
        decode = pipe.decode_latents

        def recording(z):
            captured.append(z.detach().clone())
            return decode(z)

        pipe.decode_latents = recording
    else:
        decode = pipe.vae.decode

        def recording(z, *a, **kw):
            captured.append(z.detach().clone())
            return decode(z, *a, **kw)

        pipe.vae.decode = recording
    module.generate(
        pipe, "frog jumps lands", PROPS, cfg, torch.Generator().manual_seed(42), False
    )
    pipe(
        prompt="frog jumps lands",
        height=16,
        width=16,
        num_frames=5,
        num_inference_steps=2,
        guidance_scale=cfg.guidance_scale,
        max_sequence_length=8,
        generator=torch.Generator().manual_seed(42),
        output_type="np",
    )
    torch.testing.assert_close(captured[0], captured[1], atol=2e-5, rtol=2e-5)


def test_wan_bfloat16_vanilla_latents_match_native_pipeline():
    """Mixed-precision CFG must retain Wan's native arithmetic before the solver."""
    pipe, cfg = fixture("wan")
    pipe.transformer.to(torch.bfloat16)
    embeddings = torch.randn(1, 8, 16, dtype=torch.bfloat16)

    def encode(self, *args, **kwargs):
        return embeddings, torch.zeros_like(embeddings)

    pipe.encode_prompt = MethodType(encode, pipe)
    captured = []
    decode = pipe.vae.decode

    def recording(z, *args, **kwargs):
        captured.append(z.detach().clone())
        return decode(z, *args, **kwargs)

    pipe.vae.decode = recording
    wan.generate(
        pipe, "frog jumps lands", PROPS, cfg, torch.Generator().manual_seed(42), False
    )
    pipe(
        prompt="frog jumps lands",
        height=16,
        width=16,
        num_frames=5,
        num_inference_steps=2,
        guidance_scale=cfg.guidance_scale,
        max_sequence_length=8,
        generator=torch.Generator().manual_seed(42),
        output_type="np",
    )
    torch.testing.assert_close(captured[0], captured[1], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("proposal_seed", [None, 20260115])
def test_search_can_use_an_independent_proposal_stream(monkeypatch, proposal_seed):
    from logicdirector.pipelines import common

    pipe, cfg = fixture("wan")
    cfg.search.proposal_seed = proposal_seed
    initial = torch.Generator().manual_seed(42)
    refine = common.refine
    observed = []

    def recording(*args, **kwargs):
        observed.append(kwargs["generator"])
        return refine(*args, **kwargs)

    monkeypatch.setattr(common, "refine", recording)
    wan.generate(pipe, "frog jumps lands", PROPS, cfg, initial, True)
    assert observed
    for generator in observed:
        if proposal_seed is None:
            assert generator is initial
        else:
            assert (
                generator is not initial and generator.initial_seed() == proposal_seed
            )
