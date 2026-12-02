import json
import re
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_PROTOCOL = Path(__file__).with_suffix(".json")


def load_protocol(path=DEFAULT_PROTOCOL):
    data = json.loads(Path(path).read_text())
    templates, rules = data["templates"], data["rules"]
    if set(templates) != {"entity", "event", "temporal"} or not all(
        isinstance(value, str) and value for value in templates.values()
    ):
        raise ValueError("Protocol requires entity, event and temporal templates")
    return templates, rules


def strip_thinking(text: str) -> str:
    """Remove <think>…</think> blocks that Qwen3-VL-Thinking may produce.

    Handles three cases:
      1. <think>…</think>  — standard paired tags
      2. …</think>         — opening tag missing (common with Qwen3-VL)
      3. <think>…           — closing tag missing (treat rest as thinking)
    """
    # Case 1: paired tags
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Case 2: no opening <think> but has </think> — remove everything before it
    idx = text.find("</think>")
    if idx >= 0:
        text = text[idx + len("</think>") :]
    # Case 3: leftover <think> without closing
    idx = text.find("<think>")
    if idx >= 0:
        text = text[:idx]
    return text.strip()


def extract_json(text: str) -> Optional[dict]:
    """Try to extract a JSON object from *text*.

    Strategy:
      1. Strip thinking blocks.
      2. Try from the *last* '{' backwards — the model usually puts the
         final answer JSON at the very end of its response.
      3. Fall back to first '{' → last '}' if the above fails.
    """
    text = strip_thinking(text)

    # --- Strategy A: try every '{' from the end of the string backwards ---
    positions = [m.start() for m in re.finditer(r"\{", text)]
    for start in reversed(positions):
        # find the matching '}' from start going right
        for end in range(len(text) - 1, start, -1):
            if text[end] == "}":
                try:
                    return json.loads(text[start : end + 1])
                except json.JSONDecodeError:
                    break  # this '{' didn't work, try next one

    # --- Strategy B: first '{' to last '}' (original fallback) ---
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass
    return None


def build_entity_prompt(
    template: str, sample_id: str, prompt_text: str, entities: List[str]
) -> str:
    filled = template
    filled = filled.replace("{id}", sample_id)
    filled = filled.replace("{prompt}", prompt_text)
    filled = filled.replace("{entities_list}", json.dumps(entities))
    return filled


def build_event_prompt(
    template: str, sample_id: str, prompt_text: str, event: Dict
) -> str:
    filled = template
    filled = filled.replace("{id}", sample_id)
    filled = filled.replace("{prompt}", prompt_text)
    filled = filled.replace("{event_id}", event["event_id"])
    filled = filled.replace("{caption}", event["caption"])
    filled = filled.replace("{interpretation}", event.get("interpretation", ""))
    return filled


def build_temporal_relation_prompt(
    template: str, event_1_desc: str, event_2_desc: str, logic_rule: Dict
) -> str:
    """Fill the temporal template with event descriptions and a relation rule.

    NOTE: For "after" relations, the caller must swap E1/E2 before calling this,
    because events in the JSON are always in occurrence order (E1 first, E2 second),
    but the "after" logic rule expects Event 1 to be the one that happens *later*.
    """
    filled = template
    filled = filled.replace("{event_1}", event_1_desc)
    filled = filled.replace("{event_2}", event_2_desc)
    filled = filled.replace("{definition}", logic_rule.get("definition", ""))
    filled = filled.replace("{allowed_cases}", " ".join(logic_rule.get("allowed", [])))
    filled = filled.replace(
        "{fail_conditions}", " ".join(logic_rule.get("fail_conditions", []))
    )
    return filled
