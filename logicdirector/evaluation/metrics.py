"""Paper metrics; S_rel=S_abs over all successfully evaluated videos."""

import argparse
import json
from pathlib import Path
from typing import Dict, Any, Optional
from ..specification import TEMPBENCH, add_selection_arguments, select_entries


def compute_entity_score(sample: Dict) -> Optional[float]:
    """Compute per-sample entity existence score: N_exist / N_total.

    Returns None if data is missing.
    """
    ent_data = sample.get("entity_existence", {})
    results = ent_data.get("results", {})
    if not results:
        return None

    n_total = len(results)
    if n_total == 0:
        return None

    n_exist = sum(1 for v in results.values() if v.get("pass", False))
    return n_exist / n_total


def compute_event_score(sample: Dict) -> Optional[float]:
    """Compute per-sample event existence score: (E1_exists + E2_exists) / 2.

    Returns value in {0, 0.5, 1.0}, or None if data is missing.
    """
    evt_data = sample.get("event_existence", {})
    if not evt_data:
        return None

    # Count how many events exist
    n_exist = sum(
        1
        for v in evt_data.values()
        if isinstance(v, dict) and v.get("existence", 0) == 1
    )
    n_total = len(evt_data)
    if n_total == 0:
        return None

    return n_exist / n_total


def compute_temporal_verdict(sample: Dict) -> Optional[bool]:
    """Get the temporal relation verdict for a sample.

    Returns True/False if verdict exists, None if N/A or missing.
    """
    tr = sample.get("temporal_relation_eval", {})
    if "verdict" in tr:
        return tr["verdict"]
    return None


def compute_metrics_for_model(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Compute all metrics for one model's metadata.

    Returns a dict with overall and per-relation metrics.
    """
    relations = ["before", "after", "then", "until"]

    # Accumulators
    overall = {
        "n": 0,
        "sum_ent": 0.0,
        "sum_evt": 0.0,
        "sum_abs": 0,  # S_abs: both events exist AND temporal TRUE
        "n_temporal_all": 0,  # total samples for overall temporal acc
        "n_temporal_correct": 0,  # temporal verdict TRUE (treating N/A as FALSE)
        "n_temporal_evaluated": 0,  # samples where temporal was actually run
        "n_temporal_true": 0,  # temporal verdict TRUE among evaluated
    }
    by_rel: Dict[str, Dict] = {}
    for rel in relations:
        by_rel[rel] = {
            "n": 0,
            "sum_ent": 0.0,
            "sum_evt": 0.0,
            "sum_abs": 0,
            "n_temporal_all": 0,
            "n_temporal_correct": 0,
            "n_temporal_evaluated": 0,
            "n_temporal_true": 0,
        }

    for sample_id, sample in metadata.items():
        # Skip error entries
        if "error" in sample and not isinstance(sample.get("error"), dict):
            if isinstance(sample.get("error"), str):
                continue

        # Temporal relation type
        rel = sample.get("temporal_relation", "").lower()

        # --- Entity Existence Score ---
        ent_score = compute_entity_score(sample)
        if ent_score is None:
            continue  # Skip samples without valid data

        # --- Event Existence Score ---
        evt_score = compute_event_score(sample)
        if evt_score is None:
            continue

        # --- Temporal Relation ---
        verdict = compute_temporal_verdict(sample)
        # S_abs: both events exist (S_evt == 1) AND temporal relation TRUE
        both_events = evt_score == 1.0
        abs_success = 1 if (both_events and verdict is True) else 0

        # Overall temporal accuracy: treat N/A (None) as False
        temporal_correct_unconditional = 1 if verdict is True else 0

        # --- Accumulate overall ---
        overall["n"] += 1
        overall["sum_ent"] += ent_score
        overall["sum_evt"] += evt_score
        overall["sum_abs"] += abs_success
        overall["n_temporal_all"] += 1
        overall["n_temporal_correct"] += temporal_correct_unconditional
        if verdict is not None:
            overall["n_temporal_evaluated"] += 1
            if verdict is True:
                overall["n_temporal_true"] += 1

        # --- Accumulate by relation ---
        if rel in by_rel:
            acc = by_rel[rel]
            acc["n"] += 1
            acc["sum_ent"] += ent_score
            acc["sum_evt"] += evt_score
            acc["sum_abs"] += abs_success
            acc["n_temporal_all"] += 1
            acc["n_temporal_correct"] += temporal_correct_unconditional
            if verdict is not None:
                acc["n_temporal_evaluated"] += 1
                if verdict is True:
                    acc["n_temporal_true"] += 1

    # --- Compute final scores ---
    def finalize(acc: Dict) -> Dict:
        n = acc["n"]
        if n == 0:
            return {
                "n": 0,
                "S_ent": 0.0,
                "S_evt": 0.0,
                "S_abs": 0.0,
                "temporal_acc_overall": 0.0,
                "temporal_acc_evaluated": 0.0,
                "n_temporal_evaluated": 0,
            }
        return {
            "n": n,
            "S_ent": acc["sum_ent"] / n,
            "S_evt": acc["sum_evt"] / n,
            "S_abs": acc["sum_abs"] / n,
            # Overall temporal acc: among ALL samples (N/A → False)
            "temporal_acc_overall": (acc["n_temporal_correct"] / n if n > 0 else 0.0),
            # Temporal acc among evaluated only (those where temporal was run)
            "temporal_acc_evaluated": (
                acc["n_temporal_true"] / acc["n_temporal_evaluated"]
                if acc["n_temporal_evaluated"] > 0
                else 0.0
            ),
            "n_temporal_evaluated": acc["n_temporal_evaluated"],
        }

    result = {
        "overall": finalize(overall),
        "by_relation": {rel: finalize(by_rel[rel]) for rel in relations},
    }
    return result


def summarize(metadata, expected_ids):
    expected = set(expected_ids)
    unexpected = set(metadata) - expected
    if unexpected:
        raise ValueError(f"Metadata has unexpected IDs: {sorted(unexpected)}")
    missing = sorted(expected - set(metadata))
    errors = sorted(k for k, v in metadata.items() if "error" in v)
    result = compute_metrics_for_model(metadata)
    result["coverage"] = {
        "expected": len(expected),
        "evaluated": result["overall"]["n"],
        "missing": missing,
        "errors": errors,
        "complete": not missing
        and not errors
        and result["overall"]["n"] == len(expected),
    }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("metadata")
    p.add_argument(
        "--annotations",
        default=str(TEMPBENCH),
    )
    p.add_argument("--output")
    p.add_argument("--allow-partial", action="store_true")
    add_selection_arguments(p)
    a = p.parse_args()
    metadata = json.loads(Path(a.metadata).read_text())
    entries = json.loads(Path(a.annotations).read_text())
    try:
        entries = select_entries(entries, a.relation, a.sample_id, a.limit)
    except ValueError as exc:
        p.error(str(exc))
    expected_ids = [e["id"] for e in entries]
    if a.relation or a.sample_id or a.limit is not None:
        metadata = {
            sid: value for sid, value in metadata.items() if sid in expected_ids
        }
    result = summarize(metadata, expected_ids)
    print(json.dumps(result, indent=2))
    if a.output:
        Path(a.output).write_text(json.dumps(result, indent=2) + "\n")
    if not result["coverage"]["complete"] and not a.allow_partial:
        raise SystemExit(
            "Evaluation is incomplete; use --allow-partial only for explicitly partial reports"
        )


if __name__ == "__main__":
    main()
