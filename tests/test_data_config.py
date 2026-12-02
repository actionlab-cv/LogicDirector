import json
import re
import shlex
from pathlib import Path
import subprocess
import sys
import pytest
from logicdirector.config import LogicConfig, load_config
from logicdirector.specification import TEMPBENCH, load_entries, select_entries

ROOT = Path(__file__).parents[1]


def test_all_200_prompts_are_valid_and_after_uses_semantic_operands():
    entries = load_entries(TEMPBENCH)
    assert len(entries) == 200
    assert all(e["entities"] and len(e["events"]) == 2 for e in entries)
    assert {
        r: sum(r in e["propositions"]["Temporal_Relation"] for e in entries)
        for r in ["before", "after", "then", "until"]
    } == {r: 50 for r in ["before", "after", "then", "until"]}
    after = next(e for e in entries if e["id"] == "0051")
    assert after["propositions"]["Temporal_Relation"]["after"] == [
        "sits down",
        "picking up",
    ]
    assert "picks up" in after["events"][0]["caption"].lower()
    assert "sits down" in after["events"][1]["caption"].lower()


@pytest.mark.parametrize("relation", ["before", "after", "then", "until"])
def test_relation_selection_needs_no_split_file(relation):
    entries = load_entries(TEMPBENCH)
    selected = select_entries(entries, relation=relation)
    assert len(selected) == 50
    assert all(e["temporal_relation"] == relation for e in selected)
    assert select_entries(entries, relation=relation, limit=1) == selected[:1]


def test_invalid_or_inconsistent_selection_fails():
    entries = load_entries(TEMPBENCH)
    with pytest.raises(ValueError):
        select_entries(entries, relation="before", sample_id="0051")
    with pytest.raises(ValueError):
        select_entries(entries, limit=0)


def test_nested_config_override_preserves_other_defaults(tmp_path):
    path = tmp_path / "overrides.yaml"
    path.write_text(
        "# Only override one relation; inherit the other settings.\n"
        "logic:\n  relation_weights:\n    after: [2, 0.2, 0.02]\n"
    )
    cfg = load_config(path)
    assert cfg.logic.weights("after") == (2, 0.2, 0.02)
    assert cfg.logic.weights("before") == (1, 0.05, 0.01)
    assert load_config(ROOT / "logicdirector/configs/wan.yaml").logic.weights(
        "after"
    ) == (1, 0.1, 0.005)


def test_yaml_cli_precedence_and_independent_config_instances(tmp_path):
    path = tmp_path / "custom.yaml"
    path.write_text(
        "vae_tiling: false\n"
        "search:\n  proposal_seed: null\n"
        "logic:\n  then_gap: 7\n  relation_weights:\n    after: [2, 0.2, 0.02]\n"
    )
    cfg = load_config(path, ["logic.then_gap=4", "vae_tiling=true"])
    assert cfg.logic.then_gap == 4 and cfg.vae_tiling is True
    assert cfg.search.proposal_seed is None
    assert cfg.logic.weights("after") == (2, 0.2, 0.02)
    cfg.logic.relation_weights["before"][0] = 99
    assert load_config().logic.weights("before") == (1, 0.05, 0.01)


@pytest.mark.parametrize("content", ["[1, 2]\n", "42\n"])
def test_yaml_config_requires_a_mapping(tmp_path, content):
    path = tmp_path / "invalid.yaml"
    path.write_text(content)
    with pytest.raises(ValueError, match="YAML mapping"):
        load_config(path)


def test_backbone_defaults_and_overrides():
    for backbone, gap in [("wan", 3), ("cogvideox", 5)]:
        cfg = load_config(ROOT / f"logicdirector/configs/{backbone}.yaml")
        assert cfg.logic.then_gap == gap
        assert cfg.logic.after_gap == 3
        assert cfg.logic.temporal_topk_ratio == (0.05 if backbone == "wan" else 0.1)
        assert cfg.logic.binding_normalize is True
        assert cfg.logic.until_early_weight == 0
        assert cfg.logic.until_gap_allowance == cfg.logic.until_stop_delay == 0
        assert cfg.logic.until_phase_normalize is True
        assert cfg.search.num_proposals == 1 and cfg.search.inner_iterations == 3
        custom = load_config(
            ROOT / f"logicdirector/configs/{backbone}.yaml",
            ["logic.w_temp=0.2", "search.attention_layers=0-2"],
        )
        assert (
            custom.logic.weights("then")[2] == 0.2
            and custom.search.attention_layers == "0-2"
        )
    with pytest.raises(ValueError):
        load_config(ROOT / "logicdirector/configs/wan.yaml", ["logic.unknown=3"])


def test_readme_frog_command_resolves_explicit_settings():
    blocks = re.findall(r"```bash\n(.*?)\n```", (ROOT / "README.md").read_text(), re.S)
    demo = next(b for b in blocks if "--sample-id 0043" in b)
    command = shlex.split(demo.replace("\\\n", " "))
    assert command[:2] == ["CUDA_VISIBLE_DEVICES=0", "python"]
    result = subprocess.run(
        [sys.executable, *command[2:], "--dry-run"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(result.stdout)
    cfg = info["config"]
    assert cfg["logic"]["entity_threshold"] == 0.02
    assert LogicConfig(**cfg["logic"]).weights("before") == (1.0, 0.05, 0.01)
    assert cfg["search"]["proposal_seed"] == 20260115
    assert cfg["vae_slicing"] is cfg["vae_tiling"] is False
    assert info["samples"][0]["seed"] == 601734463


@pytest.mark.parametrize(
    "setting",
    [
        "logic.until_early_weight=-1",
        "logic.until_min_hold_steps=-1",
        "logic.until_stop_delay=1.5",
        "logic.until_gap_allowance=-1",
        "logic.binding_normalize=1",
        "logic.until_phase_normalize=1",
        "logic.after_gap=0",
        "logic.after_gap=1.5",
        "logic.then_gap=true",
        "logic.temporal_topk_ratio=0",
        "logic.temporal_topk_ratio=1.1",
        "logic.temporal_topk_ratio=NaN",
        "logic.temporal_topk_ratio=true",
        'logic.temporal_topk_ratio="invalid"',
    ],
)
def test_invalid_optional_controls_are_rejected(setting):
    with pytest.raises(ValueError):
        load_config(ROOT / "logicdirector/configs/wan.yaml", [setting])


def test_optional_controls_round_trip():
    cfg = load_config(
        ROOT / "logicdirector/configs/wan.yaml",
        [
            "logic.binding_normalize=false",
            "logic.until_early_weight=1",
            "logic.until_min_hold_steps=5",
            "logic.until_gap_allowance=1",
            "logic.until_stop_delay=2",
            "logic.until_phase_normalize=true",
        ],
    )
    assert cfg.to_dict()["logic"]["binding_normalize"] is False
    assert cfg.logic.until_phase_normalize and cfg.logic.until_early_weight == 1


def test_dry_run_does_not_import_ml_or_call_api():
    result = subprocess.run(
        [
            sys.executable,
            "generate.py",
            "--backbone",
            "wan",
            "--sample-id",
            "0043",
            "--dry-run",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(result.stdout)
    assert info["samples"][0]["id"] == "0043" and info["mode"] == "guided"


@pytest.mark.parametrize(
    "arguments,backbone",
    [
        (["--sample-id", "0043"], "wan"),
        (["--relation", "before", "--limit", "1"], "wan"),
        (
            [
                "--input",
                str(TEMPBENCH),
                "--sample-id",
                "0043",
            ],
            "wan",
        ),
        (["--prompt", "A frog jumps onto a lily pad before a bird flies away."], "wan"),
        (["--config", "logicdirector/configs/wan.yaml", "--sample-id", "0043"], "wan"),
        (["--backbone", "cogvideox", "--sample-id", "0043"], "cogvideox"),
    ],
)
def test_inputs_use_backbone_defaults_without_implicit_demo_settings(
    arguments, backbone
):
    result = subprocess.run(
        [sys.executable, "generate.py", "--dry-run", *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    cfg = json.loads(result.stdout)["config"]
    assert cfg == load_config(ROOT / f"logicdirector/configs/{backbone}.yaml").to_dict()


@pytest.mark.parametrize("seed", ["-1", "true", "1.5", str(2**63)])
def test_invalid_proposal_seed_is_rejected(seed):
    with pytest.raises(ValueError):
        load_config(
            ROOT / "logicdirector/configs/wan.yaml", [f"search.proposal_seed={seed}"]
        )


def test_temporal_controls_round_trip_through_cli():
    result = subprocess.run(
        [
            sys.executable,
            "generate.py",
            "--dry-run",
            "--input",
            str(TEMPBENCH),
            "--set",
            "logic.after_gap=2",
            "--set",
            "logic.then_gap=6",
            "--set",
            "logic.temporal_topk_ratio=0.15",
            "--set",
            "logic.until_phase_normalize=false",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    cfg = json.loads(result.stdout)["config"]["logic"]
    assert cfg["after_gap"] == 2 and cfg["then_gap"] == 6
    assert cfg["topk_ratio"] == 0.05 and cfg["temporal_topk_ratio"] == 0.15
    assert cfg["until_phase_normalize"] is False and cfg["until_early_weight"] == 0
