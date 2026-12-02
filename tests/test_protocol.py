import pytest
import json
import subprocess
import sys
from pathlib import Path
from logicdirector.specification import TEMPBENCH, select_entries
from logicdirector.evaluation import evaluate
from logicdirector.evaluation.protocol import load_protocol
from logicdirector.evaluation.evaluate import evaluate_sample
from logicdirector.evaluation.metrics import summarize

ENTRY = {
    "id": "0001",
    "prompt": "sits after picks",
    "temporal_relation": "after",
    "entities": ["person"],
    "events": [
        {"event_id": "E1", "caption": "picks"},
        {"event_id": "E2", "caption": "sits"},
    ],
}
TEMPLATES = {
    "entity": "{entities_list}",
    "event": "{event_id}",
    "temporal": "{event_1} AFTER {event_2}",
}
RULES = {"after": {}}


def judge(answers, calls):
    def query(path, prompt):
        calls.append(prompt)
        return next(answers)

    return query


def test_hierarchy_skips_temporal_when_an_event_is_missing():
    calls = []
    meta = evaluate_sample(
        judge(
            iter(['{"existence":{"person":1}}', '{"existence":1}', '{"existence":0}']),
            calls,
        ),
        "video",
        ENTRY,
        TEMPLATES,
        RULES,
    )
    assert len(calls) == 3 and "verdict" not in meta["temporal_relation_eval"]
    score = summarize({"0001": meta}, ["0001"])
    assert score["overall"]["S_evt"] == 0.5 and score["overall"]["S_abs"] == 0


def test_after_annotation_swap_and_absolute_success_denominator():
    calls = []
    good = evaluate_sample(
        judge(
            iter(
                [
                    '{"existence":{"person":1}}',
                    '{"existence":1}',
                    '{"existence":1}',
                    "Explanation: yes\nVerdict: TRUE",
                ]
            ),
            calls,
        ),
        "video",
        ENTRY,
        TEMPLATES,
        RULES,
    )
    assert calls[-1] == "sits AFTER picks"
    bad = {
        **good,
        "event_existence": {"E1": {"existence": 0}, "E2": {"existence": 1}},
        "temporal_relation_eval": {"note": "skipped"},
    }
    result = summarize({"0001": good, "0002": bad}, ["0001", "0002"])
    assert result["overall"]["S_abs"] == 0.5
    assert result["overall"]["temporal_acc_evaluated"] == 1
    assert result["coverage"]["complete"]


def test_invalid_judge_response_is_an_error_not_a_negative_label():
    with pytest.raises(ValueError):
        evaluate_sample(lambda *a: "ERROR: GPU OOM", "v", ENTRY, TEMPLATES, RULES)


def test_incomplete_coverage_is_explicit():
    result = summarize({"0001": {"error": "missing video"}}, ["0001", "0002"])
    assert not result["coverage"]["complete"]
    assert result["coverage"]["errors"] == ["0001"] and result["coverage"][
        "missing"
    ] == ["0002"]


def test_merged_data_reaches_evaluation_and_metrics_clis(tmp_path, monkeypatch):
    entry = select_entries(json.loads(TEMPBENCH.read_text()), sample_id="0051")[0]
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    (video_dir / "0051.mp4").write_bytes(b"fixture video; model responses are stubbed")
    responses = iter(
        [
            json.dumps({"existence": {e: 1 for e in entry["entities"]}}),
            '{"existence":1}',
            '{"existence":1}',
            "Verdict: TRUE",
        ]
    )
    prompts = []

    def query(video, prompt):
        assert Path(video).is_file()
        prompts.append(prompt)
        return next(responses)

    monkeypatch.setattr(evaluate, "QwenVideoJudge", lambda *a, **kw: query)
    metadata = tmp_path / "evaluation.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--video-dir",
            str(video_dir),
            "--output",
            str(metadata),
            "--sample-id",
            "0051",
        ],
    )
    evaluate.main()
    saved = json.loads(metadata.read_text())
    assert (
        set(saved) == {"0051"} and saved["0051"]["temporal_relation_eval"]["event_swap"]
    )
    assert len(prompts) == 4
    templates, rules = load_protocol()
    assert set(templates) == {"entity", "event", "temporal"}
    assert set(rules) == {"before", "after", "then", "until"}
    saved["0001"] = {**saved["0051"], "temporal_relation": "before"}
    metadata.write_text(json.dumps(saved))
    metrics = tmp_path / "metrics.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "logicdirector.evaluation.metrics",
            str(metadata),
            "--sample-id",
            "0051",
            "--output",
            str(metrics),
        ],
        cwd=TEMPBENCH.parents[2],
        check=True,
        text=True,
        capture_output=True,
    )
    result = json.loads(metrics.read_text())
    assert result["coverage"]["complete"] and result["coverage"]["expected"] == 1
    assert (
        result["overall"]["S_ent"]
        == result["overall"]["S_evt"]
        == result["overall"]["S_abs"]
        == 1
    )
