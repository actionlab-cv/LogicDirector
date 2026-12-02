"""Optional LLM parsing; generation accepts pre-parsed specifications offline."""

import argparse
import json
from pathlib import Path
from .specification import validate_specification

SYSTEM_PROMPT = """Decompose the text-to-video prompt into one JSON object with keys Existence (list of visible entity labels), Implication (map action label to participating entity labels), Temporal_Relation (one of before/after/then/until mapped to two action labels). Copy label words verbatim from the prompt, preserving case and inflection. Resolve pronouns to entity labels. Both temporal labels must be keys in Implication; all bound entities must be in Existence. Use exactly two actions. Use semantic argument order: AFTER(p,q) means p occurs after q. For "A sits after picking up a phone", after maps to ["sits", "picking up"]. Do not rewrite the prompt. Return only JSON."""


def parse_prompt(prompt, model="gpt-4.1-2025-04-14", attempts=3):
    from openai import OpenAI

    client = OpenAI()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    for attempt in range(attempts):
        response = client.chat.completions.create(
            model=model, messages=messages, response_format={"type": "json_object"}
        )
        text = response.choices[0].message.content
        try:
            data = json.loads(text)
            props = data.get("propositions", data)
            return validate_specification(prompt, props)
        except (ValueError, TypeError) as exc:
            if attempt + 1 == attempts:
                raise ValueError(
                    f"Invalid parser output after {attempts} attempts: {exc}"
                ) from exc
            messages.extend(
                [
                    {"role": "assistant", "content": text or ""},
                    {"role": "user", "content": f"Correct the JSON: {exc}"},
                ]
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model", default="gpt-4.1-2025-04-14")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    props = parse_prompt(a.prompt, a.model)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(
        json.dumps(
            {"id": "demo", "prompt": a.prompt, "seed": a.seed, "propositions": props},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
