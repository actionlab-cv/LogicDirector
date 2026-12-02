"""TempBench: single-run entity, event and conditional temporal verification."""

import argparse
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from .protocol import (
    extract_json,
    strip_thinking,
    build_entity_prompt,
    build_event_prompt,
    build_temporal_relation_prompt,
    DEFAULT_PROTOCOL,
    load_protocol,
)
from ..specification import TEMPBENCH, add_selection_arguments, select_entries


def binary(value):
    if value not in (0, 1, False, True):
        raise ValueError(f"Expected binary judgment, got {value!r}")
    return int(value)


def evaluate_sample(query, video, entry, templates, rules):
    """Each query runs once. Failed or malformed queries propagate as errors."""
    sid = entry["id"]
    prompt = entry["prompt"]
    entities = entry["entities"]
    events = entry["events"]
    if not entities or len(events) != 2:
        raise ValueError("TempBench requires entities and exactly two annotated events")
    raw = query(
        str(video), build_entity_prompt(templates["entity"], sid, prompt, entities)
    )
    data = extract_json(raw)
    if not data or not isinstance(data.get("existence"), dict):
        raise ValueError("Invalid entity response")
    values = {k.lower(): v for k, v in data["existence"].items()}
    ent = {
        e: {
            "runs": [binary(values[e.lower()])],
            "sum": binary(values[e.lower()]),
            "pass": bool(binary(values[e.lower()])),
        }
        for e in entities
    }
    meta = {
        "sample_id": sid,
        "prompt": prompt,
        "temporal_relation": entry["temporal_relation"],
        "entity_existence": {"results": ent, "raw_runs": [{"run": 1, "response": raw}]},
        "event_existence": {},
    }
    for event in events:
        raw = query(
            str(video), build_event_prompt(templates["event"], sid, prompt, event)
        )
        data = extract_json(raw)
        if not data or "existence" not in data:
            raise ValueError("Invalid event response")
        meta["event_existence"][event["event_id"]] = {
            "existence": binary(data["existence"]),
            "evidence": str(data.get("evidence", "")),
            "raw_response": raw,
        }
    if not all(e["existence"] for e in meta["event_existence"].values()):
        meta["temporal_relation_eval"] = {"note": "N/A — event existence not satisfied"}
        return meta
    # Evaluation annotations retain chronological E1/E2; AFTER rule expects later/earlier.
    e1, e2 = events[::-1] if entry["temporal_relation"] == "after" else events
    raw = query(
        str(video),
        build_temporal_relation_prompt(
            templates["temporal"],
            e1["caption"],
            e2["caption"],
            rules[entry["temporal_relation"]],
        ),
    )
    match = re.search(r"verdict\s*:\s*(true|false)", strip_thinking(raw), re.I)
    if not match:
        raise ValueError("Invalid temporal response: no TRUE/FALSE verdict")
    meta["temporal_relation_eval"] = {
        "verdict": match[1].lower() == "true",
        "voting": "1/1",
        "event_swap": entry["temporal_relation"] == "after",
        "template_event_1": e1["caption"],
        "template_event_2": e2["caption"],
        "runs": [{"run": 1, "response": raw}],
    }
    return meta


class QwenVideoJudge:
    def __init__(
        self,
        model,
        device,
        max_new_tokens=4096,
        sample_fps=2.0,
        temperature=0.6,
        top_p=0.9,
        top_k=40,
        max_frames=128,
        total_pixels=20480 * 32 * 32,
        min_pixels=64 * 32 * 32,
    ):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText

        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model, torch_dtype=torch.bfloat16, device_map=device
        ).eval()
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.video_options = dict(
            fps=sample_fps,
            max_frames=max_frames,
            total_pixels=total_pixels,
            min_pixels=min_pixels,
        )

    def __call__(self, video, prompt):
        import torch
        from qwen_vl_utils import process_vision_info

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": video, **self.video_options},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        images, videos, kwargs = process_vision_info(
            [messages],
            return_video_kwargs=True,
            image_patch_size=16,
            return_video_metadata=True,
        )
        metadata = None
        if videos is not None:
            videos, metadata = map(list, zip(*videos))
        inputs = self.processor(
            text=[text],
            images=images,
            videos=videos,
            video_metadata=metadata,
            **kwargs,
            do_resize=False,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            options = dict(
                max_new_tokens=self.max_new_tokens, do_sample=self.temperature > 0
            )
            if self.temperature > 0:
                options.update(
                    temperature=self.temperature, top_p=self.top_p, top_k=self.top_k
                )
            outputs = self.model.generate(**inputs, **options)
        trimmed = [o[len(i) :] for i, o in zip(inputs.input_ids, outputs)]
        return self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )[0]


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--video-dir", required=True, help="One run directory containing ID.mp4"
    )
    p.add_argument("--annotations", default=str(TEMPBENCH))
    p.add_argument("--output", required=True, help="Metadata JSON; can be resumed")
    p.add_argument("--model", default="Qwen/Qwen3-VL-32B-Thinking")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--sample-fps", type=float, default=2.0)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--max-frames", type=int, default=128)
    p.add_argument("--total-pixels", type=int, default=20480 * 32 * 32)
    p.add_argument("--min-pixels", type=int, default=64 * 32 * 32)
    p.add_argument("--seed", type=int, default=42)
    add_selection_arguments(p)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    if a.resume and a.overwrite:
        p.error("Choose --resume or --overwrite")
    output = Path(a.output)
    if output.exists() and not (a.resume or a.overwrite):
        p.error("Output exists: choose --resume or a new path")
    entries = json.loads(Path(a.annotations).read_text())
    try:
        entries = select_entries(entries, a.relation, a.sample_id, a.limit)
    except ValueError as exc:
        p.error(str(exc))
    templates, rules = load_protocol(a.protocol)
    output.parent.mkdir(parents=True, exist_ok=True)
    run_path = output.with_suffix(".run.json")
    identity = {
        k: v for k, v in vars(a).items() if k not in {"resume", "overwrite", "output"}
    }
    identity["input_hashes"] = {
        str(Path(path).name): hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for path in (a.annotations, a.protocol)
    }
    fingerprint = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()
    if a.resume and output.exists():
        old = json.loads(run_path.read_text()) if run_path.exists() else {}
        if old.get("fingerprint") != fingerprint:
            p.error("Resume settings/data differ from this run; use a new output path")
    results = json.loads(output.read_text()) if a.resume and output.exists() else {}
    provenance = {
        **identity,
        "fingerprint": fingerprint,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(run_path, provenance)
    import torch

    torch.manual_seed(a.seed)
    judge = QwenVideoJudge(
        a.model,
        a.device,
        a.max_new_tokens,
        a.sample_fps,
        a.temperature,
        a.top_p,
        a.top_k,
        a.max_frames,
        a.total_pixels,
        a.min_pixels,
    )
    failures = 0
    for entry in entries:
        sid = entry["id"]
        if sid in results and "error" not in results[sid]:
            continue
        # Per-sample RNG makes resumed evaluation independent of preceding samples.
        torch.manual_seed(a.seed + int(sid))
        video = Path(a.video_dir) / f"{sid}.mp4"
        try:
            if not video.is_file():
                raise FileNotFoundError(video)
            results[sid] = evaluate_sample(judge, video, entry, templates, rules)
        except Exception as exc:
            failures += 1
            results[sid] = {
                "error": str(exc),
                "temporal_relation": entry["temporal_relation"],
            }
            print(f"{sid}: evaluation error: {exc}")
        atomic_json(output, results)
    if failures:
        raise SystemExit(
            f"{failures} samples failed; metadata saved and errors can be retried with --resume"
        )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
