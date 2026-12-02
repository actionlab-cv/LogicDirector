"""Conditional video-to-text evidence, with native model attention preserved."""

from contextlib import contextmanager
from typing import Optional
import torch
import torch.nn.functional as F
from diffusers.models.embeddings import apply_rotary_emb as diffusers_apply_rotary_emb
from diffusers.models.attention_processor import Attention


class AttnCollector:
    def __init__(self, require_grad: bool = False):
        self.require_grad = require_grad
        self.enabled = True
        self.reset()

    def reset(self):
        self.sum_p = None
        self.count = 0
        self.T = None

    def capture(self, attn_map: torch.Tensor, T: int):
        if not self.enabled:
            return

        p = attn_map
        if not self.require_grad:
            p = p.detach()

        self.T = T
        if self.sum_p is None:
            self.sum_p = p.clone()
        else:
            self.sum_p = self.sum_p + p
        self.count += 1

    def aggregate(self):
        if self.count == 0:
            return None, None
        return self.sum_p / self.count, self.T

    @contextmanager
    def disabled(self):
        prev_enabled = self.enabled
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = prev_enabled


class LoggingCrossAttnProcessor(torch.nn.Module):
    """A custom attention processor that logs video-to-text attention maps."""

    def __init__(self, collector=None, apply_rotary_emb=None):
        super().__init__()
        self.collector = collector
        self.apply_rotary_emb = apply_rotary_emb or diffusers_apply_rotary_emb

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        image_rotary_emb=None,
    ):
        B, V, C = hidden_states.shape
        T = encoder_hidden_states.shape[1]
        L = T + V
        combined = torch.cat([encoder_hidden_states, hidden_states], dim=1)

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, L, B)
            attention_mask = attention_mask.view(
                B, attn.heads, -1, attention_mask.shape[-1]
            )

        q = attn.to_q(combined)
        k = attn.to_k(combined)
        v = attn.to_v(combined)
        H, Dh = attn.heads, k.shape[-1] // attn.heads
        q, k, v = [x.view(B, -1, H, Dh).transpose(1, 2) for x in (q, k, v)]

        if attn.norm_q is not None:
            q = attn.norm_q(q)
        if attn.norm_k is not None:
            k = attn.norm_k(k)

        if (image_rotary_emb is not None) and (self.apply_rotary_emb is not None):
            q[:, :, T:] = self.apply_rotary_emb(q[:, :, T:], image_rotary_emb)
            if not getattr(attn, "is_cross_attention", False):
                k[:, :, T:] = self.apply_rotary_emb(k[:, :, T:], image_rotary_emb)

        context = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )

        if self.collector is not None and self.collector.enabled:
            qv = q[:, :, T:, :]
            kt = k[:, :, :T, :].detach()
            logits_text = torch.einsum("bhvd,bhtd->bhvt", qv, kt) * (Dh**-0.5)
            attn_map = torch.softmax(logits_text, dim=-1)
            self.collector.capture(attn_map=attn_map, T=T)

        out = context.transpose(1, 2).reshape(B, L, H * Dh)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        text_out, video_out = out.split([T, V], dim=1)
        return video_out, text_out


class LoggingCrossAttnProcessor_Wan(torch.nn.Module):
    """
    A custom attention processor for WanPipeline that mimics WanAttnProcessor2_0
    but explicitly computes and logs the video-to-text attention map.

    This is designed to be patched into 'block.attn2' (cross-attention).
    """

    def __init__(self, collector: AttnCollector):
        super().__init__()
        self.collector = collector
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("LoggingCrossAttnProcessor_Wan requires PyTorch 2.0.")

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[torch.Tensor] = None,
        **kwargs,  # Accept any other args
    ) -> torch.Tensor:

        if attn.add_k_proj is not None:
            raise ValueError("Only Wan2.1 text-to-video cross-attention is supported")
        encoder_hidden_states_text = encoder_hidden_states

        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states_text)
        value = attn.to_v(encoder_hidden_states_text)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        B, V, C = query.shape
        T_text = key.shape[1]
        Dh = C // attn.heads

        query = query.unflatten(2, (attn.heads, -1)).transpose(1, 2)
        key = key.unflatten(2, (attn.heads, -1)).transpose(1, 2)
        value = value.unflatten(2, (attn.heads, -1)).transpose(1, 2)

        if self.collector is not None and self.collector.enabled:
            # Manually compute video-to-text attention map (q=video, k=text).
            logits_text = torch.einsum("bhvd,bhtd->bhvt", query, key) * (Dh**-0.5)
            attn_map = torch.softmax(logits_text, dim=-1)
            self.collector.capture(attn_map=attn_map, T=T_text)

        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )
        hidden_states = hidden_states.transpose(1, 2).flatten(2, 3)
        hidden_states = hidden_states.type_as(query)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states


def layer_indices(selection, count):
    if selection == "all":
        return list(range(count))
    indices = set()
    try:
        for item in selection.split(","):
            bounds = item.split("-")
            if len(bounds) == 1:
                indices.add(int(item))
            elif len(bounds) == 2:
                first, last = map(int, bounds)
                if first > last:
                    raise ValueError("Reversed layer range")
                indices.update(range(first, last + 1))
            else:
                raise ValueError("Invalid layer selection")
    except (ValueError, AttributeError) as exc:
        raise ValueError("Use all or layer indices such as 0,3-5") from exc
    if not indices or min(indices) < 0 or max(indices) >= count:
        raise ValueError(f"Attention layer index outside [0,{count})")
    return sorted(indices)


@contextmanager
def capture_attention(transformer, backbone, collector, selection="all", enabled=True):
    """Restore each block's own processor even if generation raises."""
    if not enabled:
        yield
        return
    blocks = (
        transformer.transformer_blocks
        if backbone == "cogvideox"
        else transformer.blocks
    )
    saved = []
    try:
        for idx in layer_indices(selection, len(blocks)):
            attn = blocks[idx].attn1 if backbone == "cogvideox" else blocks[idx].attn2
            saved.append((attn, attn.processor))
            processor = (
                LoggingCrossAttnProcessor(collector)
                if backbone == "cogvideox"
                else LoggingCrossAttnProcessor_Wan(collector)
            )
            attn.set_processor(processor)
        yield
    finally:
        for attn, processor in saved:
            attn.set_processor(processor)


def align_tokens(tokenizer, prompt, propositions, max_length):
    """Match label words at original encoder positions, retaining special tokens.

    Repeated words pool all occurrences, as in the research implementation.
    The slow-tokenizer fallback matches both leading-space and bare word IDs.
    Missing or truncated words fail before any denoising starts.
    """
    import re
    from .specification import labels

    kwargs = dict(
        add_special_tokens=True,
        padding="max_length",
        max_length=max_length,
        truncation=True,
    )
    try:
        encoded = tokenizer(prompt, return_offsets_mapping=True, **kwargs)
        offsets = encoded["offset_mapping"]
    except (NotImplementedError, ValueError, TypeError):
        encoded = tokenizer(prompt, **kwargs)
        offsets = None
    ids = encoded["input_ids"]
    special = set(tokenizer.all_special_ids)
    result = {}
    for label in labels(propositions):
        positions = set()
        for word in label.split():
            found = set()
            if offsets is not None:
                for match in re.finditer(
                    r"(?<!\w)" + re.escape(word) + r"(?!\w)", prompt
                ):
                    start, end = match.span()
                    found.update(
                        i
                        for i, (a, b) in enumerate(offsets)
                        if b > a and b > start and a < end and ids[i] not in special
                    )
            else:
                for variant in [word, " " + word]:
                    word_ids = tokenizer(variant, add_special_tokens=False)["input_ids"]
                    if not word_ids:
                        continue
                    for i in range(len(ids) - len(word_ids) + 1):
                        if ids[i : i + len(word_ids)] == word_ids and not any(
                            v in special for v in word_ids
                        ):
                            found.update(range(i, i + len(word_ids)))
            if not found:
                raise ValueError(
                    f"Cannot align word {word!r} from {label!r}; check spelling or max_sequence_length"
                )
            positions.update(found)
        result[label] = sorted(positions)
    return result
