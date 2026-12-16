"""Vietnamese part of MASSIVE as request -> JSON pairs.

python -m adapterforge.data      downloads the archive (39 MB) and writes data/*.jsonl
"""
from __future__ import annotations

import io
import json
import random
import re
import tarfile
import unicodedata
import urllib.request
from pathlib import Path

URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
FOLDER = Path("data")
SLOT = re.compile(r"\[([^\[\]:]+) : ([^\[\]]+)\]")
TEST_SIZE, VALIDATION_SIZE, SEED = 300, 200, 815


def tidy(text: str) -> str:
    """One space between words, and one way of writing each accented letter.

    The source mixes composed and decomposed Vietnamese letters. They look the same but do not compare equal,
    and the Qwen tokenizer always produces the composed form.
    """
    return unicodedata.normalize("NFC", " ".join(text.split()))


def parse(annotated: str) -> dict[str, list[str]]:
    """'wake me at [time : nine am]' -> {'time': ['nine am']}"""
    slots: dict[str, list[str]] = {}
    for name, value in SLOT.findall(annotated):
        slots.setdefault(name.strip(), []).append(tidy(value))
    return slots


def target(intent: str, slots: dict) -> str:
    """The exact text the model learns to write."""
    return json.dumps({"intent": intent, "slots": slots}, ensure_ascii=False)


def convert(lines) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    for line in lines:
        row = json.loads(line)
        out[row["partition"]].append({"id": row["id"], "text": tidy(row["utt"]), "intent": row["intent"], "slots": parse(row["annot_utt"])})
    # A few requests appear in more than one part. Keep them only where they are measured.
    seen = {r["text"].casefold() for r in out["test"]}
    out["dev"] = [r for r in out["dev"] if r["text"].casefold() not in seen]
    seen |= {r["text"].casefold() for r in out["dev"]}
    out["train"] = [r for r in out["train"] if r["text"].casefold() not in seen]
    for name, size in (("dev", VALIDATION_SIZE), ("test", TEST_SIZE)):
        rows = sorted(out[name], key=lambda r: int(r["id"]))
        out[name] = random.Random(SEED).sample(rows, min(size, len(rows)))
    # A fixed shuffle, so that the first n rows are a fair training set of size n.
    random.Random(SEED).shuffle(out["train"])
    return out


def read(name: str) -> list[dict]:
    path = FOLDER / f"{name}.jsonl"
    if not path.exists():
        raise SystemExit("Run python -m adapterforge.data first.")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def labels() -> tuple[list[str], list[str]]:
    train = read("train")
    return sorted({r["intent"] for r in train}), sorted({s for r in train for s in r["slots"]})


def main():
    with urllib.request.urlopen(URL, timeout=300) as response:
        archive = tarfile.open(fileobj=io.BytesIO(response.read()), mode="r:gz")
    member = next(m for m in archive.getmembers() if m.name.endswith("/vi-VN.jsonl") and "/._" not in m.name)
    parts = convert(archive.extractfile(member).read().decode("utf-8").splitlines())
    FOLDER.mkdir(exist_ok=True)
    for name, rows in parts.items():
        (FOLDER / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(name, len(rows))


if __name__ == "__main__":
    main()
