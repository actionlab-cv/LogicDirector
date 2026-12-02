from types import SimpleNamespace
import pytest
import torch
from diffusers.models.attention_processor import Attention, CogVideoXAttnProcessor2_0
from diffusers.models.transformers.transformer_wan import WanAttnProcessor2_0
from logicdirector.attention import (
    AttnCollector,
    LoggingCrossAttnProcessor,
    LoggingCrossAttnProcessor_Wan,
    capture_attention,
    align_tokens,
)


def test_cog_processor_preserves_native_output():
    torch.manual_seed(1)
    attn = Attention(query_dim=16, heads=2, dim_head=8, bias=True, qk_norm="layer_norm")
    video = torch.randn(1, 5, 16)
    text = torch.randn(1, 4, 16)
    expected = CogVideoXAttnProcessor2_0()(attn, video, text)
    collector = AttnCollector()
    actual = LoggingCrossAttnProcessor(collector)(attn, video, text)
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e)
    maps, _ = collector.aggregate()
    assert maps.shape == (1, 2, 5, 4)
    torch.testing.assert_close(maps.sum(-1), torch.ones(1, 2, 5))


def test_wan_processor_preserves_native_output():
    torch.manual_seed(1)
    attn = Attention(
        query_dim=16,
        cross_attention_dim=16,
        heads=2,
        kv_heads=2,
        dim_head=8,
        bias=True,
        qk_norm="rms_norm_across_heads",
    )
    z = torch.randn(1, 5, 16)
    text = torch.randn(1, 4, 16)
    expected = WanAttnProcessor2_0()(attn, z, text)
    collector = AttnCollector()
    actual = LoggingCrossAttnProcessor_Wan(collector)(attn, z, text)
    torch.testing.assert_close(actual, expected)
    assert collector.aggregate()[0].shape == (1, 2, 5, 4)


def test_restore_each_original_processor_after_exception():
    blocks = [
        SimpleNamespace(attn2=Attention(query_dim=8, heads=1, dim_head=8))
        for _ in range(3)
    ]
    original = [b.attn2.processor for b in blocks]
    with pytest.raises(RuntimeError):
        with capture_attention(
            SimpleNamespace(blocks=blocks), "wan", AttnCollector(), "0,2"
        ):
            assert blocks[1].attn2.processor is original[1]
            raise RuntimeError("interrupt")
    assert all(b.attn2.processor is orig for b, orig in zip(blocks, original))


class Tokenizer:
    all_special_ids = [0, 1]

    def __call__(self, text, **kwargs):
        return {
            "input_ids": [0, 5, 6, 1],
            "offset_mapping": [(0, 0), (0, 4), (5, 10), (0, 0)],
        }


def test_alignment_keeps_leading_special_token_offset():
    props = {
        "Existence": ["frog"],
        "Implication": {"jumps": ["frog"]},
        "Temporal_Relation": {},
    }
    assert align_tokens(Tokenizer(), "frog jumps", props, 4) == {
        "frog": [1],
        "jumps": [2],
    }
