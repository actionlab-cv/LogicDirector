from types import SimpleNamespace
import torch
from diffusers import CogVideoXDDIMScheduler
from logicdirector.search import diffusion_clean, refine


def test_clean_estimate_matches_native_scheduler_without_advancing_it():
    for kind in ["epsilon", "v_prediction", "sample"]:
        s = CogVideoXDDIMScheduler(prediction_type=kind)
        s.set_timesteps(5)
        t = s.timesteps[0]
        z = torch.randn(1, 3, 2, 2, 2)
        prediction = torch.randn_like(z)
        expected = s.step(prediction, t, z).pred_original_sample
        actual = diffusion_clean(z, prediction, s.alphas_cumprod[t], kind)
        torch.testing.assert_close(actual, expected)


def test_search_includes_original_and_skips_unconditional_for_rejected_proposals():
    z = torch.zeros(1, 1, 1, 1, 1)
    calls = []
    evaluate = lambda candidates: (candidates, torch.full((3,), 10.0))
    result, pred, updates = refine(
        z,
        z,
        z,
        torch.tensor([1.0]),
        evaluate=evaluate,
        unconditional=lambda z: calls.append(z),
        clean_estimate=lambda z, p: z,
        renoise=lambda z, n: n,
        score=lambda a: a,
        cfg_scale=6,
        budget=SimpleNamespace(inner_iterations=3, num_proposals=3),
        generator=torch.Generator().manual_seed(1),
    )
    assert updates == 0 and not calls
    torch.testing.assert_close(result, z)


def test_search_scores_candidates_conditionally_then_cfg_only_winner():
    z = torch.zeros(1, 1, 1, 1, 1)
    calls = []

    def uncond(z):
        calls.append(z)
        return torch.zeros_like(z)

    result, pred, updates = refine(
        z,
        z,
        z,
        torch.tensor([10.0]),
        evaluate=lambda c: (c, torch.tensor([4.0, 1.0, 3.0])),
        unconditional=uncond,
        clean_estimate=lambda z, p: z,
        renoise=lambda z, n: torch.arange(3.0).reshape(3, 1, 1, 1, 1),
        score=lambda a: a,
        cfg_scale=2,
        budget=SimpleNamespace(inner_iterations=1, num_proposals=3),
        generator=torch.Generator().manual_seed(1),
    )
    assert updates == 1 and len(calls) == 1
    assert result.item() == 1 and pred.item() == 2
