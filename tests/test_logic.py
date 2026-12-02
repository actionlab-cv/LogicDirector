import torch
import pytest
from dataclasses import replace
from logicdirector.config import LogicConfig
from logicdirector.logic import existence_loss, binding_loss, temporal_loss, logic_loss


def test_existence_matches_product_equation():
    a = torch.tensor([[0.01, 0.04, 0.08]])
    probs = torch.sigmoid(100 * (a - 0.04))
    expected = -torch.log(1 - torch.prod(1 - probs, dim=-1))
    torch.testing.assert_close(existence_loss(a, 0.04), expected)


def test_binding_matches_raw_fuzzy_implication():
    a = torch.tensor([[[[0.1, 0.8], [0.3, 0.5]]]])
    e = torch.tensor([[[[0.4, 0.9], [0.1, 0.7]]]])
    torch.testing.assert_close(
        binding_loss(a, [e], normalize=False),
        -torch.log(1 - a * (1 - e)).flatten(1).mean(-1),
    )
    assert binding_loss(a, [torch.ones_like(a)], normalize=False) == 0


def test_binding_normalizes_each_map_and_frame_without_mutation():
    a = torch.tensor([[[[0.0, 0.25, 0.5]], [[0.4, 0.7, 1.0]]]])
    e = torch.tensor([[[[0.1, 0.3, 0.5]], [[0.3, 0.4, 0.5]]]])
    original_a, original_e = a.clone(), e.clone()
    # Both pairs of frames become [0, 0.5, 1]; aligned evidence has low loss.
    torch.testing.assert_close(
        binding_loss(a, [e]),
        torch.tensor([-torch.log(torch.tensor(0.75)) / 3]),
        atol=1e-5,
        rtol=1e-5,
    )
    shift = torch.tensor([[[[0.2]], [[-0.2]]]])
    torch.testing.assert_close(
        binding_loss(a + shift, [e - shift]), binding_loss(a, [e])
    )
    torch.testing.assert_close(a, original_a)
    torch.testing.assert_close(e, original_e)
    assert torch.isfinite(binding_loss(torch.zeros_like(a), [torch.ones_like(e)])).all()


def test_binding_configuration_does_not_change_other_evidence():
    props = {
        "Existence": ["person"],
        "Implication": {"sits": ["person"], "stands": ["person"]},
        "Temporal_Relation": {"until": ["sits", "stands"]},
    }
    attn = torch.tensor(
        [[[[0.2, 0.3, 0.5], [0.4, 0.5, 0.1], [0.3, 0.2, 0.5], [0.1, 0.6, 0.3]]]]
    )
    ids = {"person": [0], "sits": [1], "stands": [2]}
    for weights in ((1, 0, 0), (0, 0, 1), (0, 1, 0)):
        cfg = LogicConfig(w_exist=weights[0], w_bind=weights[1], w_temp=weights[2])
        normalized = logic_loss(attn, ids, (2, 1, 2), props, cfg)
        cfg.binding_normalize = False
        raw = logic_loss(attn, ids, (2, 1, 2), props, cfg)
        if weights[1]:
            assert not torch.allclose(normalized, raw)
        else:
            torch.testing.assert_close(normalized, raw)


def test_before_after_and_then_semantics():
    early = torch.tensor([[0.8, 0, 0, 0, 0.0]])
    late = torch.tensor([[0, 0, 0, 0, 0.8]])
    c = LogicConfig(then_gap=3)
    assert temporal_loss("before", early, late, c) < temporal_loss(
        "before", late, early, c
    )
    torch.testing.assert_close(
        temporal_loss("after", late, early, c), temporal_loss("then", early, late, c)
    )
    assert temporal_loss("then", early, late, c) < temporal_loss("then", late, early, c)
    near = torch.tensor([[0, 0.8, 0, 0, 0.0]])
    assert temporal_loss("then", early, near, c) > temporal_loss(
        "before", early, near, c
    )


@pytest.mark.parametrize("relation", ["after", "then"])
def test_separated_relations_penalize_extra_premature_activation(relation):
    early = torch.tensor([[0.8, 0, 0, 0, 0, 0.0]])
    late = torch.tensor([[0, 0, 0, 0, 0, 0.8]])
    premature = torch.tensor([[0, 0.8, 0, 0, 0, 0.8]])

    def score(q):
        return (
            temporal_loss(relation, q, early)
            if relation == "after"
            else temporal_loss(relation, early, q)
        )

    # The same valid late pair exists in both cases; extra activation inside
    # the required gap must still make the candidate worse.
    assert score(premature) > score(late)


def test_after_and_then_gaps_are_independent_and_after_keeps_semantic_order():
    early = torch.tensor([[0.8, 0, 0, 0.0]])
    late = torch.tensor([[0, 0, 0.8, 0.0]])
    cfg = LogicConfig(after_gap=2, then_gap=3)
    assert temporal_loss("after", late, early, cfg) < temporal_loss(
        "then", early, late, cfg
    )
    torch.testing.assert_close(
        temporal_loss("after", late, early, cfg),
        temporal_loss("then", early, late, replace(cfg, then_gap=2)),
    )
    assert temporal_loss("after", late, early, cfg) < temporal_loss(
        "after", early, late, cfg
    )
    torch.testing.assert_close(
        temporal_loss("after", late, early, replace(cfg, after_gap=1)),
        temporal_loss("before", early, late, cfg),
    )


def test_until_includes_hold_and_post_trigger_stop():
    q = torch.tensor([[0.001, 0.001, 0.95, 0.001, 0.001]])
    correct = torch.tensor([[0.9, 0.9, 0.1, 0.1, 0.1]])
    persisting = torch.full_like(correct, 0.9)
    assert temporal_loss("until", correct, q) < temporal_loss("until", persisting, q)
    occurrence = 1 - torch.cumprod(1 - q, dim=-1)
    expected = -(
        (1 - occurrence) * correct.log() + occurrence * torch.log1p(-correct)
    ).mean(-1)
    torch.testing.assert_close(
        temporal_loss("until", correct, q, LogicConfig(until_phase_normalize=False)),
        expected,
    )


def test_all_relations_batch_and_extremes_are_finite():
    for rel in ["before", "after", "then", "until"]:
        for v in [0.0, 1.0]:
            result = temporal_loss(
                rel, torch.full((3, 13), v), torch.full((3, 13), 1 - v)
            )
            assert result.shape == (3,) and torch.isfinite(result).all()


def test_until_early_penalty_is_optional_and_additive():
    p = torch.tensor([[0.8, 0.6, 0.2, 0.1]])
    q = torch.tensor([[0.2, 0.4, 0.8, 0.1]])
    base = temporal_loss("until", p, q)
    torch.testing.assert_close(
        base, temporal_loss("until", p, q, LogicConfig(until_min_hold_steps=0))
    )
    cfg = LogicConfig(until_early_weight=0.3, until_min_hold_steps=2)
    expected_extra = -0.3 * torch.log(torch.tensor(0.8 * 0.6)) / 2
    torch.testing.assert_close(temporal_loss("until", p, q, cfg), base + expected_extra)
    cfg.until_min_hold_steps = 0
    torch.testing.assert_close(temporal_loss("until", p, q, cfg), base)


def test_until_optional_grace_intervals_relax_boundaries():
    q = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
    ends_early = torch.tensor([[0.9, 0.01, 0.01, 0.01]])
    ends_late = torch.tensor([[0.9, 0.9, 0.9, 0.01]])
    assert temporal_loss(
        "until", ends_early, q, LogicConfig(until_gap_allowance=1)
    ) < temporal_loss("until", ends_early, q)
    assert temporal_loss(
        "until", ends_late, q, LogicConfig(until_stop_delay=1)
    ) < temporal_loss("until", ends_late, q)
    for gap, delay in ((4, 0), (0, 4), (10, 10)):
        cfg = LogicConfig(
            until_gap_allowance=gap, until_stop_delay=delay, until_phase_normalize=True
        )
        assert torch.isfinite(temporal_loss("until", ends_late, q, cfg)).all()


def test_until_phase_normalization_preserves_separate_phase_means():
    p = torch.tensor([[0.8, 0.2, 0.2, 0.2]])
    q = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    cfg = LogicConfig()
    assert cfg.until_phase_normalize
    # One pre-trigger frame and three post-trigger frames have the same penalty.
    torch.testing.assert_close(
        temporal_loss("until", p, q, cfg),
        -2 * torch.log(torch.tensor([0.8])),
        atol=1e-5,
        rtol=1e-5,
    )


@pytest.mark.parametrize("weights", [(1, 0, 0), (0, 1, 0), (0.7, 0.3, 0.2)])
def test_objective_averages_predicates_and_actions_per_sample(weights):
    props = {
        "Existence": ["person"],
        "Implication": {"sits": ["person"], "stands": ["person"]},
        "Temporal_Relation": {"before": ["sits", "stands"]},
    }
    attn = torch.tensor(
        [
            [
                [
                    [0.01, 0.02, 0.03],
                    [0.02, 0.01, 0.02],
                    [0.03, 0.02, 0.01],
                    [0.01, 0.03, 0.02],
                ]
            ],
            [
                [
                    [0.02, 0.01, 0.02],
                    [0.01, 0.03, 0.01],
                    [0.02, 0.01, 0.03],
                    [0.01, 0.02, 0.03],
                ]
            ],
        ]
    )
    ids = {"person": [0], "sits": [1], "stands": [2]}
    cfg = LogicConfig(
        w_exist=weights[0],
        w_bind=weights[1],
        w_temp=weights[2],
        binding_normalize=False,
    )
    maps = [attn[:, 0, :, i].reshape(2, 2, 1, 2) for i in range(3)]
    scores = [m.amax(dim=(-2, -1)) for m in maps]
    existence = (
        sum(
            existence_loss(
                scores[i],
                cfg.entity_threshold if i == 0 else cfg.action_threshold,
            )
            for i in range(3)
        )
        / 3
    )
    binding = (
        sum(
            -(1 - action * (1 - maps[0])).log().flatten(1).mean(-1)
            for action in maps[1:]
        )
        / 2
    )
    temporal = temporal_loss("before", scores[1], scores[2], cfg)
    expected = weights[0] * existence + weights[1] * binding + weights[2] * temporal
    result = logic_loss(attn, ids, (2, 1, 2), props, cfg)
    assert result.shape == (2,)
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("weights", [(1, 0, 0), (0, 1, 0), (0, 0, 1)])
def test_temporal_pooling_is_independent_of_existence_and_binding(weights):
    props = {
        "Existence": ["person"],
        "Implication": {"sits": ["person"], "stands": ["person"]},
        "Temporal_Relation": {"until": ["sits", "stands"]},
    }
    attention = torch.tensor(
        [[[[0.2, 0.3, 0.5], [0.4, 0.5, 0.1], [0.3, 0.2, 0.5], [0.1, 0.6, 0.3]]]]
    )
    ids = {"person": [0], "sits": [1], "stands": [2]}
    cfg = LogicConfig(
        topk_ratio=0.5,
        temporal_topk_ratio=None,
        w_exist=weights[0],
        w_bind=weights[1],
        w_temp=weights[2],
    )
    fallback = logic_loss(attention, ids, (2, 1, 2), props, cfg)
    cfg.temporal_topk_ratio = 0.5
    torch.testing.assert_close(
        logic_loss(attention, ids, (2, 1, 2), props, cfg), fallback
    )
    cfg.temporal_topk_ratio = 1.0
    changed = logic_loss(attention, ids, (2, 1, 2), props, cfg)
    if weights[2]:
        assert not torch.allclose(changed, fallback)
    else:
        torch.testing.assert_close(changed, fallback)
