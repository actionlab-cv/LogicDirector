"""Serializable configuration; every scientific control has a public field."""

from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path

import yaml

DEFAULT_CONFIG = Path(__file__).parent / "configs/wan.yaml"


def _read_yaml(path):
    data = yaml.safe_load(Path(path).read_text())
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Configuration must be a YAML mapping")
    return data


class _Configuration:
    def __init__(self, **overrides):
        data = _read_yaml(DEFAULT_CONFIG)
        if self._section is not None:
            data = data[self._section]
        data = _merge(data, overrides)
        unknown = set(data) - {f.name for f in fields(self)}
        if unknown:
            raise ValueError(f"Unknown {type(self).__name__} fields: {sorted(unknown)}")
        if self._section is None:
            for key, cls in (("logic", LogicConfig), ("search", SearchConfig)):
                if isinstance(data[key], dict):
                    data[key] = cls(**data[key])
        for f in fields(self):
            setattr(self, f.name, data[f.name])


@dataclass(init=False)
class LogicConfig(_Configuration):
    _section = "logic"
    entity_threshold: float
    action_threshold: float
    sigmoid_scale: float
    topk_ratio: float
    temporal_topk_ratio: float | None
    token_aggregation: str
    binding_normalize: bool
    w_exist: float | None
    w_bind: float | None
    w_temp: float | None
    relation_weights: dict
    after_gap: int
    then_gap: int
    until_hold_weight: float
    until_stop_weight: float
    until_early_weight: float
    until_min_hold_steps: int
    until_gap_allowance: int
    until_stop_delay: int
    until_phase_normalize: bool
    eps: float

    def weights(self, relation):
        preset = self.relation_weights[relation]
        return tuple(
            preset[i] if v is None else v
            for i, v in enumerate((self.w_exist, self.w_bind, self.w_temp))
        )

    def temporal_topk(self):
        return (
            self.topk_ratio
            if self.temporal_topk_ratio is None
            else self.temporal_topk_ratio
        )


@dataclass(init=False)
class SearchConfig(_Configuration):
    _section = "search"
    num_proposals: int
    inner_iterations: int
    start_step: int
    end_step: int
    attention_layers: str
    proposal_seed: int | None


@dataclass(init=False)
class GenerationConfig(_Configuration):
    _section = None
    backbone: str
    model_id: str
    height: int
    width: int
    num_frames: int
    fps: int
    steps: int
    guidance_scale: float
    flow_shift: float
    max_sequence_length: int
    dtype: str
    vae_slicing: bool
    vae_tiling: bool
    logic: LogicConfig
    search: SearchConfig

    def validate(self):
        if self.backbone not in {"cogvideox", "wan"}:
            raise ValueError("Unsupported backbone")
        if min(self.height, self.width, self.num_frames, self.fps, self.steps) <= 0:
            raise ValueError("Generation sizes and steps must be positive")
        if self.height % 16 or self.width % 16 or (self.num_frames - 1) % 4:
            raise ValueError("Resolution must be divisible by 16; frames must be 4k+1")
        if self.dtype not in {"float16", "bfloat16", "float32"}:
            raise ValueError("Invalid dtype")
        if self.search.num_proposals < 1 or self.search.inner_iterations < 0:
            raise ValueError("Invalid search budget")
        if not 0 <= self.search.start_step <= self.search.end_step:
            raise ValueError("Invalid guidance window")
        proposal_seed = self.search.proposal_seed
        if proposal_seed is not None and (
            type(proposal_seed) is not int or not 0 <= proposal_seed < 2**63
        ):
            raise ValueError("Proposal seed must be an integer in [0, 2**63)")
        c = self.logic
        if c.token_aggregation not in {"sum", "mean"}:
            raise ValueError("Invalid aggregation")
        if not 0 < c.topk_ratio <= 1 or c.sigmoid_scale <= 0 or c.eps <= 0:
            raise ValueError("Invalid evidence calibration")
        if c.temporal_topk_ratio is not None and (
            type(c.temporal_topk_ratio) not in (int, float)
            or not math.isfinite(c.temporal_topk_ratio)
            or not 0 < c.temporal_topk_ratio <= 1
        ):
            raise ValueError("Temporal top-k ratio must be in (0,1]")
        for gap in (c.after_gap, c.then_gap):
            if type(gap) is not int or gap < 1:
                raise ValueError("Temporal gaps must be positive integers")
        for relation in ("before", "after", "then", "until"):
            if (
                relation not in c.relation_weights
                or len(c.relation_weights[relation]) != 3
                or min(c.weights(relation)) < 0
            ):
                raise ValueError("Invalid relation weights")
        if min(c.until_hold_weight, c.until_stop_weight, c.until_early_weight) < 0:
            raise ValueError("Loss weights must be nonnegative")
        for value in (
            c.until_min_hold_steps,
            c.until_gap_allowance,
            c.until_stop_delay,
        ):
            if type(value) is not int or value < 0:
                raise ValueError("UNTIL intervals must be nonnegative integers")
        if (
            type(c.binding_normalize) is not bool
            or type(c.until_phase_normalize) is not bool
        ):
            raise ValueError("Normalization controls must be booleans")
        return self

    def to_dict(self):
        return asdict(self)


def load_config(path=None, overrides=()):
    data = _read_yaml(DEFAULT_CONFIG)
    if path is not None:
        _merge(data, _read_yaml(path))
    for setting in overrides:
        key, sep, value = setting.partition("=")
        if not sep:
            raise ValueError("Override must have form section.field=value")
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            pass
        parts = key.split(".")
        target = data
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = value
    return GenerationConfig(**data).validate()


def _merge(defaults, overrides):
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(defaults.get(key), dict):
            _merge(defaults[key], value)
        else:
            defaults[key] = value
    return defaults
