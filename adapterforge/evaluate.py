"""Score an adapter on the 300 test requests: python -m adapterforge.evaluate adapters/n2000"""
from __future__ import annotations

import json
import sys
import time

from .data import read, target
from .model import generate, load, prompt
from .score import HEADER, line, read_output, score


def main():
    folder, test = sys.argv[1], read("test")
    with open(f"{folder}/training.json", encoding="utf-8") as file:
        info = json.load(file)
    tokenizer, model = load(folder)
    started = time.perf_counter()
    outputs = generate(tokenizer, model, [prompt(r["text"]) for r in test])
    batched = (time.perf_counter() - started) / len(test)
    started = time.perf_counter()
    for row in test[:20]:
        generate(tokenizer, model, [prompt(row["text"])])
    single = (time.perf_counter() - started) / 20
    print(HEADER)
    print(line(f"Qwen2.5 0.5B, fine-tuned on {info['examples']:,} examples", score(test, outputs), single))
    print(f"\nTraining took {info['minutes']} minutes. In batches of 16, one request takes {batched:.2f} s.")
    for row, out in zip(test, outputs, strict=True):
        answer = read_output(out)
        wrong = answer is None or answer["intent"] != row["intent"] or answer["slots"] != row["slots"]
        print(json.dumps({"text": row["text"], "gold": target(row["intent"], row["slots"]), "output": out, "wrong": wrong}, ensure_ascii=False), file=sys.stderr)


if __name__ == "__main__":
    main()
