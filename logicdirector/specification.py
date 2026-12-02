"""Validate the public proposition schema before loading model weights."""

import json
import re
from pathlib import Path

RELATIONS = ("before", "after", "then", "until")
TEMPBENCH = Path(__file__).parent / "data/tempbench.json"


def add_selection_arguments(parser):
    parser.add_argument("--relation", choices=RELATIONS)
    parser.add_argument("--sample-id")
    parser.add_argument("--limit", type=int)


def select_entries(entries, relation=None, sample_id=None, limit=None):
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    if relation is not None:
        entries = [e for e in entries if e.get("temporal_relation") == relation]
    if sample_id is not None:
        entries = [e for e in entries if str(e["id"]) == sample_id]
    if limit is not None:
        entries = entries[:limit]
    if not entries:
        raise ValueError("No selected samples")
    return entries


def labels(propositions):
    return sorted(
        set(propositions["Existence"])
        | set(propositions["Implication"])
        | {e for es in propositions["Implication"].values() for e in es}
    )


def validate_specification(prompt, props):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be nonempty")
    if not isinstance(props, dict) or set(props) != {
        "Existence",
        "Implication",
        "Temporal_Relation",
    }:
        raise ValueError("Expected Existence, Implication and Temporal_Relation")
    entities = props["Existence"]
    actions = props["Implication"]
    relations = props["Temporal_Relation"]
    if (
        not isinstance(entities, list)
        or not entities
        or not all(isinstance(e, str) and e.strip() for e in entities)
    ):
        raise ValueError("Existence must contain entity labels")
    if not isinstance(actions, dict) or not actions:
        raise ValueError("Implication must contain actions")
    for a, es in actions.items():
        if (
            not isinstance(a, str)
            or not a.strip()
            or not isinstance(es, list)
            or not es
            or any(e not in entities for e in es)
        ):
            raise ValueError(f"Invalid action binding: {a!r}")
    if not isinstance(relations, dict) or len(relations) != 1:
        raise ValueError("Exactly one binary temporal relation is supported")
    for rel, pair in relations.items():
        if (
            rel not in RELATIONS
            or not isinstance(pair, list)
            or len(pair) != 2
            or any(a not in actions for a in pair)
            or pair[0] == pair[1]
        ):
            raise ValueError(f"Invalid temporal relation: {rel!r}")
    for label in labels(props):
        for word in label.split():
            if re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", prompt) is None:
                raise ValueError(
                    f"Label word {word!r} from {label!r} is absent from prompt"
                )
    return props


def load_entries(path):
    data = json.loads(Path(path).read_text())
    entries = data if isinstance(data, list) else [data]
    if not entries:
        raise ValueError("Input dataset is empty")
    seen = set()
    for i, e in enumerate(entries):
        validate_specification(e.get("prompt"), e.get("propositions"))
        sid = str(e.get("id", f"{i + 1:04d}"))
        if not re.fullmatch(r"[A-Za-z0-9_-]+", sid) or sid in seen:
            raise ValueError(f"Invalid or duplicate sample ID: {sid}")
        seen.add(sid)
        e["id"] = sid
        if "seed" in e and (
            not isinstance(e["seed"], int) or not 0 <= e["seed"] < 2**63
        ):
            raise ValueError("Invalid seed")
    return entries
