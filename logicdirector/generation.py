"""Single entry point for guided and vanilla generation on both backbones."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import time
from .config import load_config
from .specification import (
    TEMPBENCH,
    add_selection_arguments,
    select_entries,
    load_entries,
    validate_specification,
)

ASSETS = Path(__file__).parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", choices=["cogvideox", "wan"], default="wan")
    p.add_argument(
        "--config",
        help="YAML config; defaults to the selected backbone's settings",
    )
    p.add_argument("--input", help="Dataset JSON or one sample JSON")
    p.add_argument(
        "--prompt", help="Use a packaged TempBench prompt or supply --spec / --parse"
    )
    p.add_argument("--spec", help="JSON propositions or complete sample for --prompt")
    p.add_argument(
        "--parse",
        action="store_true",
        help="Explicitly call the LLM parser for a new prompt",
    )
    p.add_argument("--parser-model", default="gpt-4.1-2025-04-14")
    p.add_argument(
        "--seed", type=int, help="Override per-entry seed; otherwise use recorded seeds"
    )
    add_selection_arguments(p)
    p.add_argument(
        "--output", help="Output directory, defaults to outputs/BACKBONE-MODE"
    )
    p.add_argument("--mode", choices=["guided", "vanilla"], default="guided")
    p.add_argument("--device", default="cuda")
    p.add_argument("--negative-prompt", default="")
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="FIELD=VALUE",
        help="Override any config field, e.g. logic.then_gap=4",
    )
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not (args.input or args.prompt or args.sample_id or args.relation or args.limit):
        p.error("Choose --input, --prompt, --sample-id, --relation or --limit")
    if args.input and (args.prompt or args.spec or args.parse):
        p.error("--input cannot be combined with --prompt, --spec or --parse")
    if (args.spec or args.parse) and not args.prompt:
        p.error("--spec and --parse require --prompt")
    if args.spec and args.parse:
        p.error("Choose --spec or --parse")
    cfg = load_config(
        args.config or ASSETS / "configs" / f"{args.backbone}.yaml", args.set
    )
    if cfg.backbone != args.backbone:
        p.error("Config backbone does not match --backbone")
    if args.prompt:
        if args.spec:
            props = json.loads(Path(args.spec).read_text())
            props = props.get("propositions", props)
        elif args.parse:
            from .parsing import parse_prompt

            props = parse_prompt(args.prompt, args.parser_model)
        elif args.mode == "vanilla":
            props = None
        else:
            matches = [e for e in load_entries(TEMPBENCH) if e["prompt"] == args.prompt]
            if not matches:
                p.error("New guided prompts require --spec or explicit --parse")
            props = matches[0]["propositions"]
        if props is not None:
            validate_specification(args.prompt, props)
        entries = [
            {"id": "demo", "prompt": args.prompt, "propositions": props, "seed": 42}
        ]
    else:
        entries = load_entries(args.input or TEMPBENCH)
    try:
        entries = select_entries(entries, args.relation, args.sample_id, args.limit)
    except ValueError as exc:
        p.error(str(exc))
    if args.seed is not None and not 0 <= args.seed < 2**63:
        p.error("Seed out of range")
    output = Path(args.output or f"outputs/{cfg.backbone}-{args.mode}")
    for e in entries:
        e["seed"] = args.seed if args.seed is not None else e.get("seed", 42)
    manifest = {
        "config": cfg.to_dict(),
        "mode": args.mode,
        "negative_prompt": args.negative_prompt,
        "samples": entries,
        "output": str(output),
    }
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return
    import torch
    from diffusers.utils import export_to_video

    adapter = importlib.import_module(f"logicdirector.pipelines.{cfg.backbone}")
    pipe = adapter.load_pipeline(cfg, args.device)
    if cfg.vae_slicing:
        pipe.vae.enable_slicing()
    if cfg.vae_tiling:
        pipe.vae.enable_tiling()
    output.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        video_path = output / f"{entry['id']}.mp4"
        metadata_path = video_path.with_suffix(".json")
        run_info = {
            "config": cfg.to_dict(),
            "mode": args.mode,
            "negative_prompt": args.negative_prompt,
            "sample": entry,
        }
        fingerprint = hashlib.sha256(
            json.dumps(run_info, sort_keys=True).encode()
        ).hexdigest()
        if video_path.exists() and not args.overwrite:
            old = (
                json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
            )
            if old.get("fingerprint") != fingerprint:
                raise ValueError(
                    f"{video_path} exists with different or missing provenance; use a new output directory or --overwrite"
                )
            print(f"Skipping completed {video_path}")
            continue
        seed = entry["seed"]
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        generator = torch.Generator(device=args.device).manual_seed(seed)
        started = time.perf_counter()
        video, updates = adapter.generate(
            pipe,
            entry["prompt"],
            entry["propositions"],
            cfg,
            generator,
            args.mode == "guided",
            args.negative_prompt,
        )
        export_to_video(video, str(video_path), fps=cfg.fps)
        run_info.update(
            fingerprint=fingerprint,
            accepted_updates=updates,
            wall_seconds=time.perf_counter() - started,
        )
        if entry["propositions"] is not None:
            relation = next(iter(entry["propositions"]["Temporal_Relation"]))
            run_info["resolved_logic_weights"] = cfg.logic.weights(relation)
        run_info["versions"] = {
            "torch": torch.__version__,
            "diffusers": __import__("diffusers").__version__,
        }
        metadata_path.write_text(json.dumps(run_info, indent=2) + "\n")
        print(f"Saved {video_path} ({updates} accepted proposals)")


if __name__ == "__main__":
    main()
