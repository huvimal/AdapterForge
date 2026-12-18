"""Scoring. Model output is never repaired: text that is not the expected JSON counts as empty.

python -m adapterforge.score reports/outputs/*.jsonl     repeats the published scores from the recorded answers
"""
from __future__ import annotations

import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path


def read_output(text: str) -> dict | None:
    """The answer as a dict, or None if it does not have exactly the promised shape."""
    try:
        value = json.loads(text.strip())
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or set(value) != {"intent", "slots"} or not isinstance(value["intent"], str) or not isinstance(value["slots"], dict):
        return None
    if not all(isinstance(v, list) and all(isinstance(x, str) for x in v) for v in value["slots"].values()):
        return None
    return value


def plain(text: str) -> str:
    """Ignore case, extra spaces and the two ways of storing an accented letter."""
    return unicodedata.normalize("NFC", " ".join(text.split())).casefold()


def pairs(slots: dict) -> Counter:
    return Counter((name, plain(value)) for name, values in slots.items() for value in values)


def score(rows: list[dict], outputs: list[str]) -> dict:
    """intent: share of right intents. slots_f1: micro F1 over (name, value). exact: intent and every slot right."""
    valid = intents = exact = hit = predicted = expected = invented = 0
    for row, text in zip(rows, outputs, strict=True):
        answer, gold = read_output(text), pairs(row["slots"])
        expected += gold.total()
        if answer is None:
            continue
        got = pairs(answer["slots"])
        valid += 1
        hit += (got & gold).total()
        predicted += got.total()
        # A value that is not in the request was made up by the model.
        invented += sum(n for (_, value), n in got.items() if value not in plain(row["text"]))
        intents += answer["intent"] == row["intent"]
        exact += answer["intent"] == row["intent"] and got == gold
    n = len(rows)
    return {"cases": n, "valid_json": valid / n, "intent": intents / n, "slots_f1": 2 * hit / (predicted + expected) if predicted + expected else 1.0,
            "exact": exact / n, "invented_values": invented}


def line(name: str, r: dict, seconds: float | None = None) -> str:
    time = f"{seconds:.2f} s" if seconds is not None else "–"
    return f"| {name} | {r['intent']:.1%} | {r['slots_f1']:.1%} | {r['exact']:.1%} | {r['valid_json']:.1%} | {r['invented_values']} | {time} |"


HEADER = "| System | Intent right | Slot F1 | Everything right | Valid JSON | Invented values | Time per request |\n|---|---:|---:|---:|---:|---:|---:|"


def main():
    print(HEADER)
    for name in sys.argv[1:]:
        rows = [json.loads(text) for text in Path(name).read_text(encoding="utf-8").splitlines()]
        print(line(Path(name).stem, score([{"text": r["text"], **json.loads(r["gold"])} for r in rows], [r["output"] for r in rows])))


if __name__ == "__main__":
    main()
